"""Read selected former bet action's actual regret coordinates and observed continuation reward delta."""
import argparse,collections,csv,gzip,json
from pathlib import Path
import numpy as np
from decode import OUT,PROBES,inputs,table_key,read_store,regret_strategy,sha

def original(seed,block):
    result=collections.defaultdict(lambda:[0,0])
    path=OUT.parents[1]/'v6-postflop-overlap-actions'/'trace'/block/f'seed-{seed}.jsonl.gz'
    with gzip.open(path,'rb') as f:
        for line in f:
            if b'"type":"cluster"' not in line:continue
            for x in json.loads(line)['events']:
                if x['street']!=1 or x['facing']!='free' or (x['old'],x['new'])!=('bet','check'): continue
                stat=result[x['key'],x['bucket'],x['old_index']]
                assert x['new_index']==0 and x['old_index'] not in (0,len(x['menu'])-1)
                stat[0]+=1;stat[1]+=x['new_cf_ticks']-x['old_cf_ticks']
    return result,path

def summarize(seed,block,observations,source,hands):
    ks=sorted(observations)
    key=table_key(np.array([k[0] for k in ks],dtype=np.uint64),np.array([k[1] for k in ks],dtype=np.uint64))
    selected=np.array([k[2] for k in ks]);idx=np.arange(len(ks))
    v=np.array([observations[k][0] for k in ks]);d=np.array([observations[k][1] for k in ks])
    c7,c98,c100,ex7,ex100=inputs(seed)
    regs=[];pdata=[]
    for ck in (c7,c98,c100):
        n,_,_,r,valid=read_store(ck/'blueprint.bin',key)
        assert ((selected>0)&(selected<n-1)).all()
        regs.append(r[idx,selected]);pdata.append(regret_strategy(r,valid)[idx,selected])
    r7,r98,r100=regs;p7,p98,p100=pdata
    take=lambda m:{'count':int(v[m].sum()),'fraction':float(v[m].sum()/v.sum()),'contribution_bb100':float(d[m].sum()/(2*hands))}
    masks={'all':v>0,'prunable_7':r7<=-300_000_000,'prunable_98':r98<=-300_000_000,
           'prunable_100':r100<=-300_000_000,'prunable_at_any_of_three_saved_points':(np.min(regs,axis=0)<=-300_000_000),
           'above_threshold_at_all_three_saved_points':(np.min(regs,axis=0)>-300_000_000),
           'not_prunable_100':r100>-300_000_000,'negative_above_pruning_threshold_100':(r100<0)&(r100>-300_000_000),
           'positive_7':r7>0,'zero_7':r7==0,'negative_7':r7<0,
           'positive_100':r100>0,'zero_100':r100==0,'negative_100':r100<0,
           'positive_to_nonpositive':(r7>0)&(r100<=0),'floor_100':r100==-310_000_000,
           'policy_for_selected_bet_fell':p7>p100+.000001}
    raw_by_stage={name:float(np.average(a,weights=v)) for name,a in zip(['p7','p98','p100'],pdata)}
    return dict(seed=seed,source=str(source),source_sha256=sha(source),hands=hands,selected_pairs=len(ks),regret_matched_prob_selected_bet=raw_by_stage,results={k:take(m) for k,m in masks.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['original','corrected']);p.add_argument('block');p.add_argument('seed',type=int);p.add_argument('--slots',type=Path);args=p.parse_args()
    n=(32768 if args.block=='holdout' else 65536)*24
    if args.mode=='original': obs,source=original(args.seed,args.block)
    else:
        source=args.slots
        with source.open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f,delimiter='\t'))
        obs={(int(r['key']),int(r['bucket']),int(r['old_index'])):(int(r['count']),int(r['delta_ticks'])) for r in rows}
        assert len(obs)==len(rows)
    output=summarize(args.seed,args.block,obs,source,n)
    folder=OUT/args.block;folder.mkdir(exist_ok=True)
    (folder/f'{args.mode}-bet-slots-{args.seed}.json').write_text(json.dumps(output,indent=2),encoding='utf8')
    print(args.mode,args.block,args.seed, {k:tuple(round(v[j],4) for j in ['fraction','contribution_bb100']) for k,v in output['results'].items() if k in ['all','prunable_100','not_prunable_100','positive_to_nonpositive','above_threshold_at_all_three_saved_points']})

