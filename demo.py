"""Run: python demo.py --split dev --limit 200 --show 8 --seed 42."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from action_baseline import ACTION_TYPES, select_action

ROOT = Path(__file__).resolve().parent
REASONS = {
    'take_legal_win':'有合法胡牌选项，直接胡牌',
    'declare_riichi_then_tile_efficiency':'优先立直；在合法立直弃牌中比较牌效率',
    'tile_efficiency_discard':'最低向听数，然后最多有效进张',
    'decline_calls_or_kan':'有鸣牌机会，但这个 baseline 选择跳过',
}
NAMES = {'discard':'弃牌','riichi_discard':'立直并弃牌','pass':'跳过',
         'chi':'吃','pon':'碰','daiminkan':'大明杠','ankan':'暗杠','kakan':'加杠',
         'ron':'荣和','tsumo':'自摸和牌','abortive_draw':'九种九牌流局'}


def describe(action):
    text = NAMES[action['type']]
    if 'tile' in action: text += ' '+action['tile']
    if 'consumed' in action: text += ' (消耗 '+','.join(action['consumed'])+')'
    if 'target' in action: text += f" [来源相对玩家 {action['target']}]"
    return text


def load_batch(path, limit, seed):
    # Uniform reservoir sample, selected without examining labels.
    rng=random.Random(seed); batch=[]; total=0
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for total,line in enumerate(f,1):
            if limit==0 or len(batch)<limit:
                batch.append(json.loads(line))
            else:
                j=rng.randrange(total)
                if j<limit: batch[j]=json.loads(line)
    if limit: rng.shuffle(batch)
    return batch,total


def calculate_metrics(rows):
    n=len(rows)
    if not n: raise ValueError('No samples to evaluate')
    confusion={t:{p:0 for p in ACTION_TYPES} for t in ACTION_TYPES}
    scenarios=defaultdict(lambda:[0,0])
    for row in rows:
        confusion[row['true_type']][row['pred_type']]+=1
        scenarios[row['decision_type']][0]+=row['exact_correct']
        scenarios[row['decision_type']][1]+=1
    per_class={}
    for t in ACTION_TYPES:
        tp=confusion[t][t]; support=sum(confusion[t].values())
        predicted=sum(confusion[y][t] for y in ACTION_TYPES)
        precision=tp/predicted if predicted else 0.
        recall=tp/support if support else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        per_class[t]={'support':support,'predicted':predicted,'precision':precision,
                      'recall':recall,'f1':f1}
    supported=[m for m in per_class.values() if m['support']]
    return {'samples':n,'games':len({r['game_id'] for r in rows}),
            'exact_action_accuracy':sum(r['exact_correct'] for r in rows)/n,
            'action_type_accuracy':sum(r['true_type']==r['pred_type'] for r in rows)/n,
            'macro_f1_supported_types':sum(m['f1'] for m in supported)/len(supported),
            'macro_f1_fixed_11_types':sum(m['f1'] for m in per_class.values())/len(ACTION_TYPES),
            'supported_type_count':len(supported),
            'balanced_accuracy_supported_types':sum(m['recall'] for m in supported)/len(supported),
            'legal_action_rate':sum(r['prediction_is_legal'] for r in rows)/n,
            'uniform_random_expected_exact_accuracy':sum(1/r['num_legal_actions'] for r in rows)/n,
            'per_action_type':per_class,'confusion_matrix':confusion,
            'by_decision_type':{k:{'samples':v[1],'exact_action_accuracy':v[0]/v[1]}
                                for k,v in scenarios.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['train','dev','test'],default='dev')
    parser.add_argument('--limit',type=int,default=200,help='0 means entire split')
    parser.add_argument('--show',type=int,default=8)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--out',type=Path,default=None)
    args=parser.parse_args()
    if args.limit<0 or args.show<0: parser.error('limit and show must be nonnegative')
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    path=ROOT/'action_dataset'/'data'/f'{args.split}.jsonl.gz'
    out=args.out or ROOT/'demo_results'/f'{args.split}_{args.limit or "all"}_seed{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    started=time.time()
    batch,total=load_batch(path,args.limit,args.seed)
    lines=[]
    def emit(text=''):
        print(text,flush=True); lines.append(text)
    emit(f'数据集：{args.split}，共 {total:,} 条；本批随机抽取 {len(batch):,} 条，seed={args.seed}。')
    emit('规则：胡牌 > 立直 > 牌效率弃牌；响应时不主动吃碰杠。')
    emit('牌表示：m=万，p=筒，s=索，r=赤五；E/S/W/N=东南西北，P/F/C=白发中。')
    rows=[]; detail_examples=[]
    for index,sample in enumerate(batch):
        chosen,details=select_action(sample['x'],sample['legal_actions'])
        prediction=sample['legal_actions'][chosen]; actual=sample['y']
        assert 0<=chosen<len(sample['legal_actions'])
        row={'sample_id':sample['sample_id'],'game_id':sample['game_id'],
             'decision_type':sample['decision_type'],
             'true_type':actual['type'],'pred_type':prediction['type'],
             'true_action':json.dumps(actual,sort_keys=True),
             'pred_action':json.dumps(prediction,sort_keys=True),
             'exact_correct':int(prediction==actual),'prediction_is_legal':True,
             'num_legal_actions':len(sample['legal_actions']),
             'reason':details['reason'],'shanten_after':details.get('shanten_after'),
             'ukeire':details.get('ukeire')}
        rows.append(row)
        if index<args.show:
            x=sample['x']
            emit(f'\n样本 {index+1}: {sample["sample_id"]} ({sample["decision_type"]})')
            emit('  手牌：'+' '.join(x['hand']))
            emit('  触发：'+json.dumps(x['trigger'],ensure_ascii=False))
            emit(f'  点数(自己/下家/对家/上家)：{x["scores"]}；立直：{x["riichi_declared"]}')
            emit('  宝牌指示牌：'+' '.join(x['dora_indicators']))
            emit(f'  局况：{x["round_wind"]}{x["round_number"]}局，本场={x["honba"]}，自风={x["seat_wind"]}，庄家相对位置={x["dealer_relative"]}')
            emit('  四家副露：'+json.dumps(x['melds'],ensure_ascii=False))
            emit('  四家最近6张弃牌：'+json.dumps([[d['tile'] for d in river[-6:]] for river in x['discards']],ensure_ascii=False))
            emit('  合法动作：'+' / '.join(describe(a) for a in sample['legal_actions']))
            emit('  baseline：'+describe(prediction))
            emit('  真实动作：'+describe(actual)+('  [正确]' if row['exact_correct'] else '  [不一致]'))
            emit('  理由：'+REASONS[details['reason']]+(f'；弃牌后向听={details["shanten_after"]}，有效进张={details["ukeire"]}' if 'ukeire' in details else ''))
            detail_examples.append({'sample':sample,'prediction':prediction,'baseline_details':details})
        if (index+1)%1000==0: print(f'已评估 {index+1:,}/{len(batch):,}',flush=True)
    metrics=calculate_metrics(rows)
    metrics.update({'split':args.split,'seed':args.seed,'requested_limit':args.limit,
                    'available_samples':total,'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                    'sampling':'uniform reservoir without replacement; no label-based selection',
                    'policy':'always win; otherwise riichi; otherwise tile-efficiency discard; otherwise pass',
                    'elapsed_seconds':time.time()-started})
    emit('\n=== 本批评估结果 ===')
    emit(f'具体动作准确率（类型与牌参数都对）：{metrics["exact_action_accuracy"]:.2%}')
    emit(f'仅动作类型准确率：{metrics["action_type_accuracy"]:.2%}')
    emit(f'动作类型 Macro-F1（本批出现的 {metrics["supported_type_count"]} 类）：{metrics["macro_f1_supported_types"]:.4f}')
    emit(f'动作类型 Macro-F1（固定 11 类，缺失类记 0）：{metrics["macro_f1_fixed_11_types"]:.4f}')
    emit(f'合法动作率：{metrics["legal_action_rate"]:.2%}')
    emit(f'随机选合法动作的期望准确率：{metrics["uniform_random_expected_exact_accuracy"]:.2%}')
    emit('\n动作类型       support  predicted  precision  recall    F1')
    for t,m in metrics['per_action_type'].items():
        emit(f'{t:16s} {m["support"]:5d} {m["predicted"]:9d} {m["precision"]:9.3f} {m["recall"]:7.3f} {m["f1"]:7.3f}')
    emit('\n各场景具体动作准确率：')
    for scene,m in metrics['by_decision_type'].items():
        emit(f'  {scene}: {m["exact_action_accuracy"]:.2%} ({m["samples"]} 条)')
    emit('\n注意：动作类型准确率不检查打哪张牌，通常显著高于真正的动作准确率。')
    emit('本策略不主动吃碰杠，也不选择九种九牌；相关类别召回率预期为 0。')
    emit('这不是胜率。本批来自少量游戏，稀有动作的指标不稳定。')
    emit(f'结果已保存：{out}')
    (out/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'demo.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'examples.json').write_text(json.dumps(detail_examples,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (out/'confusion_matrix.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['actual/predicted']+ACTION_TYPES)
        for t in ACTION_TYPES: w.writerow([t]+[metrics['confusion_matrix'][t][p] for p in ACTION_TYPES])


if __name__=='__main__': main()
