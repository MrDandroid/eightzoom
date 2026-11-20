"""Query the unchanged production model on the unopened structured decision grid."""
import argparse, collections, json, os, subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
RANKS='AKQJT98765432'
SEATS={4:'UTG+1',7:'CO',0:'BTN'}

def classes():
    for i,a in enumerate(RANKS):
        yield a+a,[a+'h',a+'s'],6
        for b in RANKS[i+1:]:
            yield a+b+'s',[a+'h',b+'h'],4
            yield a+b+'o',[a+'h',b+'s'],12

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--probe',default=os.environ.get('PROBE'),required=not os.environ.get('PROBE'))
    ap.add_argument('--model',default=os.environ.get('MODEL'),required=not os.environ.get('MODEL'))
    ap.add_argument('--out',type=Path,default=HERE); args=ap.parse_args()
    rows=[]; metadata={}
    for depth in (50,100,200,300):
        for p,pos in SEATS.items():
            for cname,hole,weight in classes():
                id_=f'{depth}_{p}_{cname}'
                rows.append(dict(id=id_,hero=p,hole=hole,board=[],stacks_bb=[depth]*8,actions=['fold']*((p-4)%8)))
                metadata[id_]=dict(depth=depth,seat=p,position=pos,hand=cname,combinations=weight)
    proc=subprocess.run([args.probe,args.model],input=''.join(json.dumps(row)+'\n' for row in rows),
                         text=True,capture_output=True,check=True)
    answers={}
    for ln in proc.stdout.splitlines():
        ans=json.loads(ln); id_=ans['id']
        if 'error' in ans: raise ValueError(ans)
        assert id_ not in answers and id_ in metadata
        assert ans['pot_bb']==3.5 and ans['cost_bb']==2,(id_,ans)
        action=ans['action']; action=f"raise{float(ans['raise_to_bb']):g}" if action=='raise' else action
        answers[id_]=dict(**metadata[id_],act=action,probe=ans)
    assert len(answers)==len(rows)==2028
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'opening_grid.jsonl').open('w') as f:
        for r in answers.values():f.write(json.dumps(r,separators=(',',':'))+'\n')
    summaries=[]
    for depth in (50,100,200,300):
        for seat,pos in SEATS.items():
            sub=[r for r in answers.values() if r['seat']==seat and r['depth']==depth]
            c=collections.Counter();sources=collections.Counter()
            for r in sub:c[r['act']]+=r['combinations'];sources[r['probe']['source']]+=r['combinations']
            assert sum(c.values())==1326
            summaries.append(dict(depth=depth,seat=seat,position=pos,combos=c,sources=sources))
    flips={}
    for depth in (50,100,200,300):
        groups=collections.defaultdict(list)
        for hand,hole,w in classes():
            ep=answers[f'{depth}_4_{hand}']['act']; co=answers[f'{depth}_7_{hand}']['act']; btn=answers[f'{depth}_0_{hand}']['act']
            if ep!='fold' and btn=='fold': groups['ep_enters_btn_folds'].append(hand)
            if ep=='fold' and btn!='fold': groups['ep_folds_btn_enters'].append(hand)
            if co!='fold' and btn=='fold': groups['co_enters_btn_folds'].append(hand)
        flips[str(depth)]=groups
    depth_changes={}
    for seat in SEATS:
        depth_changes[seat]=[hand for hand,hole,w in classes() if len({answers[f'{d}_{seat}_{hand}']['act'] for d in (50,100,200,300)})>1]
    summary=dict(pot_bb=3.5,cost_bb=2,totals=summaries,reversals=flips,depth_changes=depth_changes)
    (args.out/'opening_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
