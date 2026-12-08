"""Independently audit saved data, temporal labels, visibility and game splits."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

TILES = [f'{i}{s}' for s in 'mps' for i in range(1,10)] + list('ESWNPFC')


def base(t): return t.removesuffix('r')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    p.add_argument('--splits',type=Path,default=Path(__file__).parent/'game_splits.json')
    args=p.parse_args()
    games={g['game_id']:[json.loads(e) for e in g['events'].splitlines() if e.strip()]
           for g in (json.loads(l) for l in args.input.read_text(encoding='utf-8-sig').splitlines() if l.strip())}
    expected_splits=json.loads(args.splits.read_text())
    seen=set(); counts=Counter(); type_counts=Counter(); game_sets={s:set() for s in ('train','dev','test')}
    for split in game_sets:
        with gzip.open(args.data/f'{split}.jsonl.gz','rt',encoding='utf-8') as f:
            for line in f:
                s=json.loads(line); x=s['x']; actions=s['legal_actions']; y=s['y']
                assert s['sample_id'] not in seen
                seen.add(s['sample_id'])
                assert s['split']==split==expected_splits[s['game_id']]
                game_sets[split].add(s['game_id'])
                assert len(actions)>=2
                assert len({json.dumps(a,sort_keys=True) for a in actions})==len(actions)
                assert actions[s['y_index']]==y
                assert len(x['hand'])%3==(1 if s['decision_type'].startswith('response') else 2)
                if s['decision_type']=='self_draw':
                    assert x['drawn_tile']==x['trigger']['pai'] and x['drawn_tile'] in x['hand']
                else:
                    assert x['drawn_tile'] is None
                assert all('pai' not in e for e in x['public_history'] if e['type']=='tsumo')
                assert all(e['type'] not in ('start_kyoku','hora') for e in x['public_history'])
                # Independently reconstruct public copies from PUBLIC events.
                visible=Counter(base(t) for t in x['dora_indicators'])
                for e in x['public_history']:
                    if e['type']=='dahai': visible[base(e['pai'])]+=1
                    if e['type'] in ('chi','pon','daiminkan','ankan'):
                        visible.update(base(t) for t in e['consumed'])
                    if e['type']=='kakan': visible[base(e['pai'])]+=1
                assert [visible[t] for t in TILES]==x['public_counts_34']
                assert all(visible[t]+sum(base(h)==t for h in x['hand'])<=4 for t in TILES)
                for a in actions:
                    if a['type'] in ('discard','riichi_discard','kakan'):
                        assert a['tile'] in x['hand']
                    if 'consumed' in a:
                        assert not (Counter(a['consumed'])-Counter(x['hand']))
                # Check exact observed-label provenance, separately from generator.
                events=games[s['game_id']]; i=s['event_index']; j=s['label_event_index']
                assert j>i
                e=events[j]; actor=s['player_absolute']; typ=y['type']
                if typ=='pass':
                    assert e['type']=='tsumo'
                    assert all(z['type']=='reach_accepted' for z in events[i+1:j])
                    assert any(a['type']!='pass' for a in actions)
                elif typ in ('discard','riichi_discard'):
                    assert e['type']=='dahai' and e['actor']==actor and e['pai']==y['tile']
                    if typ=='riichi_discard':
                        assert events[j-1]['type']=='reach' and events[j-1]['actor']==actor
                elif typ in ('ron','tsumo'):
                    assert e['type']=='hora' and e['actor']==actor
                    assert (e['target']==actor)==(typ=='tsumo')
                elif typ=='abortive_draw': assert e['type']=='ryukyoku'
                else:
                    assert e['type']==typ and e['actor']==actor
                    if 'consumed' in y: assert Counter(e['consumed'])==Counter(y['consumed'])
                    if 'tile' in y: assert e['pai']==y['tile']
                counts[split]+=1; type_counts[typ]+=1
    assert not(game_sets['train']&game_sets['dev'] or game_sets['train']&game_sets['test'] or game_sets['dev']&game_sets['test'])
    observed=Counter(e['type'] for es in games.values() for e in es)
    # Require every non-discard player choice observed in this corpus to survive.
    coverage={}
    for typ in ('chi','pon','daiminkan','ankan','kakan'):
        coverage[typ]={'observed':observed[typ],'retained':type_counts[typ]}
        assert observed[typ]==type_counts[typ]
    assert observed['reach']==type_counts['riichi_discard']
    assert observed['hora']==type_counts['ron']+type_counts['tsumo']
    coverage['riichi']={'observed':observed['reach'],'retained':type_counts['riichi_discard']}
    coverage['win']={'observed':observed['hora'],'retained':type_counts['ron']+type_counts['tsumo']}
    result={'status':'passed','samples_checked':len(seen),'split_counts':dict(counts),
            'non_discard_observed_action_coverage':coverage,
            'checks':['unique IDs','disjoint original game splits','at least two unique actions',
                      'label membership','exact label provenance','pass resolution evidence',
                      'public-only history','independent visible-tile reconstruction',
                      'physical tile availability','hand sizes']}
    (args.data/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
