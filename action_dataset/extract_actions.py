"""Conservative state -> concrete legal action extraction from MJAI logs.
No future or concealed-opponent information enters x or legal_actions.
"""
import argparse
from collections import Counter, defaultdict
import copy
import csv
import gzip
import hashlib
import importlib.machinery
import importlib.util
from itertools import combinations, product
import json
from pathlib import Path
import random
import time


def load_engine():
    # Load only the installed compiled extension, avoiding optional Docker/HTTP
    # simulator dependencies imported by mjai.__init__. No binaries are bundled.
    package = importlib.util.find_spec('mjai')
    if package is None:
        raise ImportError('Install requirements.txt first')
    directory = Path(package.origin).parent
    binary = next(directory / ('mlibriichi' + suffix)
                  for suffix in importlib.machinery.EXTENSION_SUFFIXES
                  if (directory / ('mlibriichi' + suffix)).exists())
    spec = importlib.util.spec_from_file_location('mlibriichi', binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENGINE = load_engine()
TILES = [f'{i}{s}' for s in 'mps' for i in range(1, 10)] + list('ESWNPFC')
LABELS = TILES + ['5mr', '5pr', '5sr']
CALLS = {'chi', 'pon', 'daiminkan', 'ankan', 'kakan'}
NOTICES = {'dora', 'reach_accepted'}


def key(action):
    return json.dumps(action, sort_keys=True, separators=(',', ':'))


def tid(tile):
    return TILES.index(tile.removesuffix('r'))


def sort_tiles(tiles):
    return sorted(tiles, key=LABELS.index)


def hand_of(state):
    hand = [t for t, n in zip(TILES, state.tehai) for _ in range(n)]
    for suit, red in zip('mps', state.akas_in_hand):
        if red:
            hand.remove('5' + suit)
            hand.append('5' + suit + 'r')
    return sort_tiles(hand)


def riichi_candidates(masked_history, player):
    """Probe a separate state; never mutate the actual observation or replay."""
    probe = ENGINE.state.PlayerState(player)
    for event_json in masked_history:
        probe.update(event_json)
    probe.validate_reaction(json.dumps({'type':'reach','actor':player}))
    probe.update(json.dumps({'type':'reach','actor':player}))
    _, mask = probe.encode_obs(1, False)
    return {LABELS[i] for i, allowed in enumerate(mask[:37]) if allowed}


def hidden_event(event, player):
    event = copy.deepcopy(event)
    if event['type'] == 'start_kyoku':
        event['tehais'] = [h if i == player else ['?'] * len(h)
                           for i, h in enumerate(event['tehais'])]
    elif event['type'] == 'tsumo' and event['actor'] != player:
        event['pai'] = '?'
    elif event['type'] == 'hora':
        # Terminal revelations are never needed for subsequent decisions.
        event.pop('ura_markers', None)
    return event


def relative(event, player):
    event = copy.deepcopy(event)
    for field in ('actor', 'target'):
        if field in event:
            event[field] = (event[field] - player) % 4
    return event


class PublicView:
    def update(self, e):
        typ = e['type']
        if typ == 'start_kyoku':
            self.meta = {k: copy.deepcopy(v) for k, v in e.items() if k != 'tehais'}
            self.history = []
            self.melds = [[] for _ in range(4)]
            self.rivers = [[] for _ in range(4)]
            self.riichi = [False] * 4
            self.accepted = [False] * 4
            self.dora = [e['dora_marker']]
            self.remaining = 70
        elif typ in ('start_game', 'end_game', 'end_kyoku', 'hora', 'ryukyoku'):
            return
        else:
            p = copy.deepcopy(e)
            if typ == 'tsumo':
                p.pop('pai')
                self.remaining -= 1
            elif typ == 'dahai':
                self.rivers[e['actor']].append({'tile': e['pai'], 'tsumogiri': e['tsumogiri']})
            elif typ == 'reach':
                self.riichi[e['actor']] = True
            elif typ == 'reach_accepted':
                self.accepted[e['actor']] = True
            elif typ == 'dora':
                self.dora.append(e['dora_marker'])
            elif typ in CALLS:
                if typ == 'kakan':
                    meld = next(m for m in self.melds[e['actor']]
                                if m['type'] == 'pon' and tid(m['pai']) == tid(e['pai']))
                    meld.update({'type': 'kakan', 'added': e['pai']})
                else:
                    self.melds[e['actor']].append(copy.deepcopy(e))
            self.history.append(p)

    def features(self, state, player, trigger):
        order = [(player + i) % 4 for i in range(4)]
        hand = hand_of(state)
        own_counts = Counter(tid(t) for t in hand)
        public_counts = [n - own_counts[t] for t, n in enumerate(state.tiles_seen)]
        assert all(0 <= n <= 4 for n in public_counts)
        assert all(0 <= n <= 4 for n in state.tiles_seen)
        return {
            'hand': hand,
            'drawn_tile': state.last_self_tsumo() if trigger['type']=='tsumo' and trigger['actor']==player else None,
            'trigger': relative(trigger, player),
            'public_history': [relative(e, player) for e in self.history],
            'discards': [copy.deepcopy(self.rivers[p]) for p in order],
            'melds': [[relative(m, player) for m in self.melds[p]] for p in order],
            'scores': list(state.scores), 'riichi_declared': [self.riichi[p] for p in order],
            'riichi_accepted': [self.accepted[p] for p in order],
            'dealer_relative': (self.meta['oya'] - player) % 4,
            'is_dealer': state.is_oya, 'seat_wind': TILES[state.jikaze],
            'round_wind': TILES[state.bakaze], 'round_number': state.kyoku + 1,
            'honba': state.honba, 'kyotaku': state.kyotaku,
            'dora_indicators': self.dora.copy(), 'remaining_draws': self.remaining,
            'public_counts_34': public_counts, 'own_furiten': state.at_furiten,
        }


def enumerate_actions(state, player, trigger, riichi_discards=None):
    c = state.last_cans
    hand = hand_of(state)
    actions = []
    if c.can_discard:
        # Official encoder uses discard_candidates_aka, including kuikae and
        # post-riichi restrictions. validate_reaction alone is insufficient.
        _, mask = state.encode_obs(1, False)
        for i, allowed in enumerate(mask[:37]):
            if allowed:
                tile = LABELS[i]
                actions.append({'type': 'discard', 'tile': tile})
                if c.can_riichi:
                    assert riichi_discards is not None, 'Need engine-verified riichi discards'
                if c.can_riichi and tile in riichi_discards:
                    actions.append({'type': 'riichi_discard', 'tile': tile})
        if c.can_tsumo_agari:
            actions.append({'type': 'tsumo'})
        if c.can_ryukyoku:
            actions.append({'type': 'abortive_draw'})
        if c.can_ankan:
            for tile in state.ankan_candidates():
                consumed = [t for t in hand if tid(t) == tid(tile)]
                assert len(consumed) == 4
                actions.append({'type': 'ankan', 'consumed': sort_tiles(consumed)})
        if c.can_kakan:
            for tile in state.kakan_candidates():
                for actual in sorted(set(t for t in hand if tid(t) == tid(tile))):
                    actions.append({'type': 'kakan', 'tile': actual})
    elif c.can_pass:
        actions.append({'type': 'pass'})
        target = (c.target_actor - player) % 4
        tile = state.last_kawa_tile()
        common = {'target': target, 'tile': tile}
        if c.can_ron_agari:
            actions.append({'type': 'ron', **common})
        matching = [t for t in hand if tid(t) == tid(tile)]
        for typ, n, allowed in [('pon',2,c.can_pon), ('daiminkan',3,c.can_daiminkan)]:
            if allowed:
                for consumed in sorted(set(tuple(sort_tiles(ts)) for ts in combinations(matching, n))):
                    actions.append({'type':typ, **common, 'consumed':list(consumed)})
        for delta, allowed in [(0,c.can_chi_low),(-1,c.can_chi_mid),(-2,c.can_chi_high)]:
            if allowed:
                target_tid = tid(tile)
                needed = [i for i in range(target_tid + delta, target_tid + delta + 3) if i != target_tid]
                options = [sorted(set(t for t in hand if tid(t) == i)) for i in needed]
                for consumed in product(*options):
                    actions.append({'type':'chi', **common, 'consumed':sort_tiles(consumed)})
    unique = {key(a): a for a in actions}
    return [unique[k] for k in sorted(unique)]


def to_mjai(action, player, state):
    typ = action['type']
    if typ == 'discard':
        return {'type':'dahai','actor':player,'pai':action['tile'],
                'tsumogiri':action['tile'] == state.last_self_tsumo()}
    if typ == 'riichi_discard':
        return {'type':'reach','actor':player}
    if typ == 'pass':
        return {'type':'none'}
    if typ in ('ron','tsumo'):
        return {'type':'hora','actor':player,
                'target':player if typ=='tsumo' else (player+action['target'])%4}
    if typ == 'abortive_draw':
        return {'type':'ryukyoku'}
    if typ == 'ankan':
        return {'type':typ,'actor':player,'consumed':action['consumed']}
    if typ == 'kakan':
        base = action['tile'].removesuffix('r')
        consumed = [base]*3
        # For validation, consumed is informational; candidate tile identifies pon.
        return {'type':typ,'actor':player,'pai':action['tile'],'consumed':consumed}
    return {'type':typ,'actor':player,'target':(player+action['target'])%4,
            'pai':action['tile'],'consumed':action['consumed']}


def actual_action(e, player, trigger):
    typ = e['type']
    if typ == 'dahai': return {'type':'discard','tile':e['pai']}
    if typ == 'hora':
        if e['target'] == player: return {'type':'tsumo'}
        return {'type':'ron','target':(e['target']-player)%4,'tile':trigger['pai']}
    if typ == 'ryukyoku': return {'type':'abortive_draw'}
    if typ == 'ankan': return {'type':typ,'consumed':sort_tiles(e['consumed'])}
    if typ == 'kakan': return {'type':typ,'tile':e['pai']}
    if typ in ('chi','pon','daiminkan'):
        return {'type':typ,'target':(e['target']-player)%4,
                'tile':e['pai'],'consumed':sort_tiles(e['consumed'])}
    raise ValueError(e)


def resolve_label(events, index, player, response):
    """Lookahead is ONLY used for y and censoring, never to build x/actions."""
    j = index + 1
    dora_intervened = False
    while j < len(events) and events[j]['type'] in NOTICES:
        dora_intervened |= events[j]['type'] == 'dora'
        j += 1
    if dora_intervened:
        return None, j, 'dora_timing_window'
    if j == len(events): return None, j, 'truncated_window'
    e = events[j]
    if not response:
        if e['type'] == 'reach' and e['actor'] == player:
            k = j + 1
            if k < len(events) and events[k]['type'] == 'dahai' and events[k]['actor'] == player:
                return {'type':'riichi_discard','tile':events[k]['pai']}, k, 'observed'
            return None, j, 'unresolved_riichi_discard'
        if e['type'] == 'ryukyoku':
            return {'type':'abortive_draw'}, j, 'observed'
        if e.get('actor') == player and e['type'] in ('dahai','hora','ankan','kakan'):
            return actual_action(e, player, events[index]), j, 'observed'
        return None, j, 'unresolved_own_window'
    if e['type'] == 'hora':
        k = j
        # Keep all recorded winners in a multiple-ron window.
        while k < len(events) and events[k]['type'] == 'hora':
            if events[k]['actor'] == player:
                return actual_action(events[k], player, events[index]), k, 'observed'
            k += 1
        return None, j, 'censored_other_winner'
    if e['type'] in ('chi','pon','daiminkan'):
        if e['actor'] == player:
            return actual_action(e, player, events[index]), j, 'observed'
        return None, j, 'censored_other_call'
    if e['type'] == 'tsumo':
        return {'type':'pass'}, j, 'inferred_from_uncontested_continuation'
    return None, j, 'censored_terminal_or_unresolved'


def extract_game(game, split, audit, exclusions):
    events = [json.loads(line) for line in game['events'].splitlines() if line.strip()]
    states = [ENGINE.state.PlayerState(p) for p in range(4)]
    player_histories = [[] for _ in range(4)]
    view = PublicView()
    for i, e in enumerate(events):
        if e['type'] == 'start_kyoku':
            player_histories = [[] for _ in range(4)]
        for p, state in enumerate(states):
            event_json = json.dumps(hidden_event(e, p))
            state.update(event_json)
            player_histories[p].append(event_json)
        view.update(e)
        typ = e['type']
        if typ in ('tsumo','chi','pon'):
            players, response = [e['actor']], False
        elif typ in ('dahai','kakan','ankan'):
            players, response = [p for p in range(4) if p != e['actor']], True
        else:
            continue
        for p in players:
            state = states[p]
            riichi = riichi_candidates(player_histories[p], p) if state.last_cans.can_riichi else None
            actions = enumerate_actions(state, p, e, riichi)
            audit['response_windows' if response else 'own_windows'] += 1
            if len(actions) < 2:
                audit['excluded_forced_or_no_choice'] += 1
                continue
            # Freeze input BEFORE using future events to derive the label.
            x = view.features(state, p, e)
            for action in actions:
                state.validate_reaction(json.dumps(to_mjai(action, p, state)))
            audit['validated_candidate_actions'] += len(actions)
            label, label_event_index, evidence = resolve_label(events, i, p, response)
            if label is None:
                audit['excluded_' + evidence] += 1
                exclusions.append({'game_id':game['game_id'],'event_index':i,
                                   'player':p,'reason':evidence})
                continue
            action_keys = [key(a) for a in actions]
            if key(label) not in action_keys:
                audit['excluded_label_not_legal'] += 1
                exclusions.append({'game_id':game['game_id'],'event_index':i,'player':p,
                                   'reason':'label_not_legal','label':label,'legal_actions':actions})
                continue
            decision = ('response_to_kan' if typ in ('ankan','kakan') else 'response_to_discard') if response else ('after_call' if typ in ('chi','pon') else 'self_draw')
            audit['included'] += 1
            yield {'sample_id':f"{game['game_id']}:{i}:{p}", 'game_id':game['game_id'],
                   'event_index':i,'player_absolute':p,'split':split,'decision_type':decision,
                   'x':x,'legal_actions':actions,'y':label,'y_index':action_keys.index(key(label)),
                   'label_evidence':evidence,'label_event_index':label_event_index}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--splits', type=Path, default=Path(__file__).parent/'game_splits.json')
    parser.add_argument('--out', type=Path, default=Path(__file__).parent/'data')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    started = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.input.read_bytes()
    games = [json.loads(l) for l in raw.decode('utf-8-sig').splitlines() if l.strip()]
    splits = json.loads(args.splits.read_text())
    assert len({g['game_id'] for g in games}) == len(games)
    if args.limit: games = games[:args.limit]
    audit, exclusions = Counter(), []
    classes, situations, split_counts, candidate_types = defaultdict(Counter), Counter(), Counter(), Counter()
    split_games = defaultdict(set)
    handles = {s:gzip.open(args.out/f'{s}.jsonl.gz','wt',encoding='utf-8') for s in ('train','dev','test')}
    examples = {}
    try:
        for n, game in enumerate(games,1):
            split = splits[game['game_id']]
            split_games[split].add(game['game_id'])
            for sample in extract_game(game, split, audit, exclusions):
                handles[split].write(json.dumps(sample,ensure_ascii=False,separators=(',',':'))+'\n')
                split_counts[split] += 1
                classes[split][sample['y']['type']] += 1
                situations[sample['decision_type']] += 1
                candidate_types.update(set(a['type'] for a in sample['legal_actions']))
                examples.setdefault(sample['y']['type'],sample)
            if n%10==0 or n==len(games):
                print(f"{n}/{len(games)} games; {audit['included']} samples; {time.time()-started:.1f}s",flush=True)
    finally:
        for f in handles.values(): f.close()
    summary = {'input_sha256':hashlib.sha256(raw).hexdigest(),'source_games':len(games),
               'engine':'mjai==0.2.1 (mlibriichi)',
               'riichi_candidates':'native engine action mask after a hypothetical reach event',
               'samples':sum(split_counts.values()),'split_samples':dict(split_counts),
               'split_games':{s:len(g) for s,g in split_games.items()},
               'label_types':{s:dict(c) for s,c in classes.items()},
               'decision_types':dict(situations),'candidate_type_opportunities':dict(candidate_types),
               'audit':dict(audit),'elapsed_seconds':time.time()-started}
    (args.out/'statistics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (args.out/'exclusions.jsonl').open('w',encoding='utf-8') as f:
        for e in exclusions: f.write(json.dumps(e)+'\n')
    with (args.out/'examples.json').open('w',encoding='utf-8') as f:
        json.dump(examples,f,indent=2)
    with (args.out/'action_counts.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['action','train','dev','test','total'])
        for action in sorted(set().union(*(c.keys() for c in classes.values()))):
            counts=[classes[s][action] for s in ('train','dev','test')]
            w.writerow([action]+counts+[sum(counts)])
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__': main()
