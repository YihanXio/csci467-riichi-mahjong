"""Label-blind features and a small MLP for ranking legal actions."""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

TILES=[f'{i}{s}' for s in 'mps' for i in range(1,10)]+list('ESWNPFC')
LABELS=TILES+['5mr','5pr','5sr']
TYPES=['discard','riichi_discard','pass','chi','pon','daiminkan','ankan','kakan','ron','tsumo','abortive_draw']
FEATURE_VERSION=1


def tid(t): return TILES.index(t.removesuffix('r'))


def tile_counts(tiles):
    a=np.zeros(34,dtype=np.float32)
    for t in tiles: a[tid(t)]+=1
    return a


def onehot(n,i):
    a=np.zeros(n,dtype=np.float32)
    if i is not None: a[i]=1
    return a


def dora_counts(indicators):
    d=np.zeros(34,dtype=np.float32)
    for t in indicators:
        i=tid(t)
        j=(i//9)*9+(i%9+1)%9 if i<27 else (27+(i-27+1)%4 if i<31 else 31+(i-31+1)%3)
        d[j]+=1
    return d


def encode(x,actions):
    """Use only current visible state and candidates, never sample labels/IDs."""
    hand=tile_counts(x['hand']); public=np.array(x['public_counts_34'],dtype=np.float32)
    dora=dora_counts(x['dora_indicators'])
    rivers=np.stack([tile_counts([d['tile'] for d in r]) for r in x['discards']])
    meld_counts=[]
    for player in x['melds']:
        tiles=[]
        for m in player:
            tiles+=m.get('consumed',[])
            if 'pai' in m: tiles.append(m['pai'])
            if 'added' in m: tiles.append(m['added'])
        meld_counts.append(tile_counts(tiles))
    recent=[]
    for river in x['discards']:
        for back in range(1,4):
            recent.append(onehot(34,tid(river[-back]['tile']) if len(river)>=back else None))
    score=np.array(x['scores'],dtype=np.float32)
    trigger=x['trigger']
    trigger_types=['tsumo','dahai','chi','pon','kakan','ankan']
    trigger_type=trigger_types.index(trigger['type']) if trigger['type'] in trigger_types else None
    action_flags=np.array([any(a['type']==t for a in actions) for t in TYPES],dtype=np.float32)
    blocks=[hand/4,public/4,dora/5,
            np.array([f'5{s}r' in x['hand'] for s in 'mps'],dtype=np.float32),
            rivers.reshape(-1)/4,np.stack(meld_counts).reshape(-1)/4,*recent,
            score/50000,(score-score[0])/50000,
            np.array(x['riichi_declared'],dtype=np.float32),np.array(x['riichi_accepted'],dtype=np.float32),
            onehot(4,x['dealer_relative']),onehot(4,tid(x['seat_wind'])-27),
            onehot(4,tid(x['round_wind'])-27),onehot(4,x['round_number']-1),
            onehot(6,trigger_type),onehot(4,trigger.get('actor')),
            onehot(37,LABELS.index(trigger['pai']) if 'pai' in trigger else None),
            onehot(37,LABELS.index(x['drawn_tile']) if x['drawn_tile'] else None),
            np.array([x['honba']/10,x['kyotaku']/10,x['remaining_draws']/70,
                      x['own_furiten'],len(x['melds'][0])/4,len(x['hand'])/14],dtype=np.float32),action_flags]
    state=np.concatenate(blocks).astype(np.float32)
    af=[]
    for a in actions:
        tile=a.get('tile') or (a.get('consumed') or [None])[0]
        t=tid(tile) if tile else None
        consumed=tile_counts(a.get('consumed',[]))
        after=hand.copy()
        if a['type'] in ('discard','riichi_discard'): after[t]-=1
        elif a['type'] in ('chi','pon','daiminkan','ankan'): after-=consumed
        elif a['type']=='kakan': after[t]-=1
        assert np.all(after>=0)
        local=[]
        for delta in range(-2,3):
            k=t+delta if t is not None else -1
            valid=t is not None and 0<=k<34 and ((t<27 and k<27 and t//9==k//9) or delta==0)
            local.extend([hand[k]/4,public[k]/4,dora[k]/5] if valid else [0,0,0])
        value_honor=t is not None and (t>=31 or t in [tid(x['seat_wind']),tid(x['round_wind'])])
        local.extend([t is not None and t>=27,t is not None and t<27 and t%9 in (0,8),
                      value_honor,tile==x['drawn_tile'] if tile else False,
                      tile.endswith('r') if tile else False])
        local.extend([rivers[p,t]/4 if t is not None else 0 for p in range(4)])
        local.extend([np.count_nonzero(after==k)/14 for k in (1,2,3,4)])
        local.extend([float(np.dot(after,dora))/10,len(x['melds'][0])/4])
        af.append(np.concatenate([onehot(len(TYPES),TYPES.index(a['type'])),
                   onehot(37,LABELS.index(tile) if tile else None),
                   onehot(4,a.get('target')),consumed/4,
                   np.array([f'5{s}r' in a.get('consumed',[]) for s in 'mps'],dtype=np.float32),
                   np.array(local,dtype=np.float32)]).astype(np.float32))
    return state,np.stack(af)


class ActionMLP(nn.Module):
    def __init__(self,state_dim,action_dim,hidden=128,dropout=.1):
        super().__init__()
        self.state_encoder=nn.Sequential(nn.Linear(state_dim,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,64),nn.ReLU())
        self.action_encoder=nn.Sequential(nn.Linear(action_dim,64),nn.ReLU())
        self.scorer=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Dropout(dropout),nn.Linear(64,1))

    def forward(self,state,actions,mask):
        s=self.state_encoder(state).unsqueeze(1).expand(-1,actions.shape[1],-1)
        a=self.action_encoder(actions)
        scores=self.scorer(torch.cat([s,a],dim=-1)).squeeze(-1)
        return scores.masked_fill(~mask,-1e9)


def predict_sample(model,sample):
    state,actions=encode(sample['x'],sample['legal_actions'])
    with torch.no_grad():
        scores=model(torch.from_numpy(state[None]),torch.from_numpy(actions[None]),
                     torch.ones((1,len(actions)),dtype=torch.bool))[0]
        probs=scores.softmax(0)
    index=int(probs.argmax())
    return index,probs.tolist()
