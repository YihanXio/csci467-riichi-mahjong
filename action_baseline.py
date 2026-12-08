"""Fixed, label-blind rule policy over precomputed legal actions."""
from functools import lru_cache
from pathlib import Path
import sys

LOCAL_DEPS = Path(__file__).resolve().parent / '.baseline_deps'
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))
from mahjong.shanten import Shanten

TILES = [f'{i}{s}' for s in 'mps' for i in range(1,10)] + list('ESWNPFC')
TILES_37 = TILES + ['5mr','5pr','5sr']
ACTION_TYPES = ['discard','riichi_discard','pass','chi','pon','daiminkan',
                'ankan','kakan','ron','tsumo','abortive_draw']
CALCULATOR = Shanten()


def tile_id(tile): return TILES.index(tile.removesuffix('r'))


@lru_cache(maxsize=200000)
def shanten(counts, has_meld):
    return CALCULATOR.calculate_shanten(list(counts), use_chiitoitsu=not has_meld,
                                        use_kokushi=not has_meld)


@lru_cache(maxsize=50000)
def improving_types(counts, has_meld):
    s = shanten(counts, has_meld)
    good = []
    for t in range(34):
        if counts[t] == 4: continue
        drawn = list(counts); drawn[t] += 1
        if shanten(tuple(drawn), has_meld) < s: good.append(t)
    return tuple(good)


def select_action(x, legal_actions):
    """Only x and legal actions are accepted; no label/future fields available."""
    for i, action in enumerate(legal_actions):
        if action['type'] in ('ron','tsumo'):
            return i, {'reason':'take_legal_win'}
    candidates = [(i,a) for i,a in enumerate(legal_actions) if a['type']=='riichi_discard']
    reason = 'declare_riichi_then_tile_efficiency'
    if not candidates:
        candidates = [(i,a) for i,a in enumerate(legal_actions) if a['type']=='discard']
        reason = 'tile_efficiency_discard'
    if not candidates:
        for i, action in enumerate(legal_actions):
            if action['type']=='pass':
                return i, {'reason':'decline_calls_or_kan'}
        raise ValueError(f'Unsupported decision shape: {legal_actions}')

    counts = [0]*34
    for tile in x['hand']: counts[tile_id(tile)] += 1
    visible = x['public_counts_34']
    unseen = [4 - a - b for a,b in zip(counts,visible)]
    assert all(0 <= n <= 4 for n in unseen)
    has_meld = bool(x['melds'][0])
    scores = []
    for i, action in candidates:
        after = counts.copy(); after[tile_id(action['tile'])] -= 1
        assert after[tile_id(action['tile'])] >= 0
        scores.append((i,action,tuple(after),shanten(tuple(after),has_meld)))
    minimum = min(s for _,_,_,s in scores)
    scores = [(i,a,h,s) for i,a,h,s in scores if s==minimum]
    ranked = []
    for i,a,h,s in scores:
        ukeire = sum(unseen[t] for t in improving_types(h,has_meld))
        ranked.append((s,-ukeire,TILES_37.index(a['tile']),i))
    ranked.sort()
    s,negative_u,_,chosen = ranked[0]
    tied = [i for a,b,_,i in ranked if a==s and b==negative_u]
    return chosen, {'reason':reason,'shanten_after':s,'ukeire':-negative_u,
                    'equally_best_action_indices':tied}
