"""CPU training, development-set model selection, and paired baseline comparison."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from mlp_model import ActionMLP, encode, FEATURE_VERSION
from demo import calculate_metrics

ROOT=Path(__file__).resolve().parent


def prepare(split,cache):
    path=ROOT/'action_dataset/data'/f'{split}.jsonl.gz'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    target=cache/f'{split}_v{FEATURE_VERSION}.pt'
    if target.exists():
        saved=torch.load(target)
        if saved['sha256']==digest: return saved
    states=[]; action_arrays=[]; labels=[]; metadata=[]
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            s=json.loads(line); state,actions=encode(s['x'],s['legal_actions'])
            states.append(state); action_arrays.append(actions); labels.append(s['y_index'])
            metadata.append({k:s[k] for k in ['sample_id','game_id','decision_type','y','legal_actions']})
    maximum=max(len(a) for a in action_arrays)
    padded=np.zeros((len(states),maximum,action_arrays[0].shape[1]),dtype=np.float32)
    mask=np.zeros((len(states),maximum),dtype=bool)
    for i,a in enumerate(action_arrays): padded[i,:len(a)]=a; mask[i,:len(a)]=True
    saved={'state':torch.from_numpy(np.stack(states)),'actions':torch.from_numpy(padded),
           'mask':torch.from_numpy(mask),'y':torch.tensor(labels),'meta':metadata,'sha256':digest}
    torch.save(saved,target)
    print(f"Prepared {split}: {len(states)} samples, state={saved['state'].shape}, actions={padded.shape}",flush=True)
    return saved


def evaluate(model,data,batch_size=512):
    model.eval(); predictions=[]; loss=0.
    with torch.no_grad():
        for start in range(0,len(data['y']),batch_size):
            stop=start+batch_size
            scores=model(data['state'][start:stop],data['actions'][start:stop],data['mask'][start:stop])
            loss+=float(nn.functional.cross_entropy(scores,data['y'][start:stop],reduction='sum'))
            predictions.extend(scores.argmax(1).tolist())
    acc=float(np.mean(np.array(predictions)==data['y'].numpy()))
    return acc,loss/len(predictions),predictions


def prediction_rows(data,predictions):
    rows=[]
    for meta,i in zip(data['meta'],predictions):
        a=meta['legal_actions'][i]; y=meta['y']
        rows.append({'sample_id':meta['sample_id'],'game_id':meta['game_id'],
                     'decision_type':meta['decision_type'],'true_type':y['type'],'pred_type':a['type'],
                     'true_action':json.dumps(y,sort_keys=True),'pred_action':json.dumps(a,sort_keys=True),
                     'exact_correct':int(a==y),'prediction_is_legal':True,
                     'num_legal_actions':len(meta['legal_actions'])})
    return rows


def read_baseline(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))
    for r in rows:
        r['exact_correct']=int(r['exact_correct']); r['num_legal_actions']=int(r['num_legal_actions'])
        r['prediction_is_legal']=r['prediction_is_legal']=='True'
    return rows


def compare(baseline,mlp):
    b={r['sample_id']:r for r in baseline}; groups={}
    assert set(b)=={r['sample_id'] for r in mlp}
    wins=losses=0
    for r in mlp:
        old=b[r['sample_id']]
        assert json.loads(old['true_action'])==json.loads(r['true_action'])
        wins+=r['exact_correct']>old['exact_correct']; losses+=r['exact_correct']<old['exact_correct']
        g=groups.setdefault(r['game_id'],[0,0]); g[0]+=r['exact_correct']-old['exact_correct']; g[1]+=1
    rng=random.Random(42); clusters=list(groups.values()); deltas=[]
    for _ in range(2000):
        drawn=rng.choices(clusters,k=len(clusters)); deltas.append(sum(g[0] for g in drawn)/sum(g[1] for g in drawn))
    deltas.sort()
    return {'baseline':calculate_metrics(baseline),'mlp':calculate_metrics(mlp),
            'mlp_only_correct':wins,'baseline_only_correct':losses,
            'paired_accuracy_delta':(wins-losses)/len(mlp),
            'descriptive_95pct_game_bootstrap_delta':[deltas[49],deltas[1949]],
            'caution':'Development set used for model selection; interval is descriptive, not an unbiased final test.'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=25)
    parser.add_argument('--patience',type=int,default=5)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    out=ROOT/'mlp_results'; cache=ROOT/'.mlp_cache'; out.mkdir(exist_ok=True); cache.mkdir(exist_ok=True)
    train=prepare('train',cache); dev=prepare('dev',cache)
    assert not ({m['game_id'] for m in train['meta']} & {m['game_id'] for m in dev['meta']})
    configs=[{'name':'h128_lr1e-3','hidden':128,'lr':.001},
             {'name':'h256_lr5e-4','hidden':256,'lr':.0005}]
    history=[]; runs=[]; best_global=-1; started=time.time()
    for cfg in configs:
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        model=ActionMLP(train['state'].shape[1],train['actions'].shape[2],cfg['hidden'],.1)
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=1e-4)
        best=-1; stale=0; run_start=time.time(); run_best=None
        for epoch in range(1,args.epochs+1):
            model.train(); permutation=torch.randperm(len(train['y'])); total_loss=0.; correct=0
            for ids in permutation.split(256):
                optimizer.zero_grad(set_to_none=True)
                scores=model(train['state'][ids],train['actions'][ids],train['mask'][ids])
                loss=nn.functional.cross_entropy(scores,train['y'][ids]); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step(); total_loss+=float(loss)*len(ids)
                correct+=int((scores.argmax(1)==train['y'][ids]).sum())
            accuracy,dev_loss,_=evaluate(model,dev)
            row={'run':cfg['name'],'epoch':epoch,'online_train_loss':total_loss/len(train['y']),
                 'online_train_accuracy':correct/len(train['y']),'dev_loss':dev_loss,'dev_accuracy':accuracy,
                 'elapsed_seconds':time.time()-run_start}
            history.append(row)
            print(json.dumps(row),flush=True)
            if accuracy>best:
                best=accuracy; stale=0; run_best=dict(row)
                checkpoint={'state_dict':model.state_dict(),'state_dim':train['state'].shape[1],
                            'action_dim':train['actions'].shape[2],'hidden':cfg['hidden'],'dropout':.1,
                            'feature_version':FEATURE_VERSION,'config':cfg,'best_epoch':epoch,
                            'dev_accuracy':accuracy,'seed':42,'train_sha256':train['sha256'],'dev_sha256':dev['sha256']}
                torch.save(checkpoint,out/f"{cfg['name']}.pt")
                if accuracy>best_global:
                    best_global=accuracy; torch.save(checkpoint,out/'best_mlp.pt')
            else: stale+=1
            (out/'training_history.json').write_text(json.dumps(history,indent=2))
            if stale>=args.patience: break
        runs.append({'config':cfg,'best':run_best,'epochs_completed':epoch})
    checkpoint=torch.load(out/'best_mlp.pt')
    model=ActionMLP(checkpoint['state_dim'],checkpoint['action_dim'],checkpoint['hidden'],checkpoint['dropout'])
    model.load_state_dict(checkpoint['state_dict'])
    _,_,preds=evaluate(model,dev); rows=prediction_rows(dev,preds)
    base_path=ROOT/'demo_results/dev_all_seed42/predictions.csv'
    baseline=read_baseline(base_path)
    result=compare(baseline,rows)
    result.update({'selected_config':checkpoint['config'],'selected_epoch':checkpoint['best_epoch'],
                   'runs':runs,'train_samples':len(train['y']),'dev_samples':len(dev['y']),
                   'parameters':sum(p.numel() for p in model.parameters()),
                   'state_dim':checkpoint['state_dim'],'action_dim':checkpoint['action_dim'],
                   'feature_version':FEATURE_VERSION,'torch_version':torch.__version__,
                   'device':'cpu','threads':args.threads,'batch_size':256,'dropout':.1,
                   'weight_decay':1e-4,'max_epochs':args.epochs,'patience':args.patience,
                   'training_seconds':time.time()-started,'test_used':False})
    batch_path=ROOT/'demo_results/dev_200_seed42/predictions.csv'
    if batch_path.exists():
        base200=read_baseline(batch_path); ids={r['sample_id'] for r in base200}
        result['previous_demo_200']=compare(base200,[r for r in rows if r['sample_id'] in ids])
    (out/'comparison.json').write_text(json.dumps(result,indent=2))
    with (out/'dev_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('FINAL '+json.dumps({k:result[k] for k in ['selected_config','selected_epoch','paired_accuracy_delta','training_seconds']}),flush=True)


if __name__=='__main__': main()
