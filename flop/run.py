"""Run from any cwd. PROBE and MODEL override release defaults."""
import csv, json, os, subprocess, tempfile, hashlib, statistics, collections
from pathlib import Path
import sys
SRC=Path(__file__).resolve().parent
HERE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else SRC
config=json.loads((HERE/'protocol.json').read_text())
def argpath(k,d):return str(Path(os.getenv(k,d)).resolve())
probe=argpath('PROBE',SRC.parent/'zoom8probe'); model=argpath('MODEL',SRC.parent/'zoom8-mix-trained.nrm')
def deal(fam,bet,status):
    name,h,board=fam
    third=7 if status=='pending' else 5
    # 4 UTG+1, 5 LJ, 6 HJ, 7 CO, 0 BTN, 1 SB, 2 BB, 3 UTG. SB squeezes over two limps.
    actions=['call' if seat in (6,third) else 'fold' for seat in (4,5,6,7,0)]+[5,'fold','fold','call','call',bet]
    if status!='pending':actions.append('call' if status=='called' else 'fold')
    return dict(id=f'{name}-{bet}-{status}',hero=6,hole=h.split(),board=board.split(),stacks_bb=config['stacks_bb'],actions=actions)
meta=[(fam,b,s) for fam in config['families'] for b in config['bets_bb'] for s in config['third_status']]
nodes=[deal(*m) for m in meta]
requests=''.join(json.dumps(x)+'\n' for x in nodes)
(HERE/'flop-probe-input.jsonl').write_text(requests)
out=subprocess.check_output([probe,model],input=requests,text=True)
(HERE/'flop-probe-output.jsonl').write_text(out)
resp=[json.loads(x) for x in out.splitlines()];assert len(resp)==len(nodes)
def card(c):return '23456789TJQKA'.index(c[0])*4+'cdhs'.index(c[1])
inputs=[];recommend={};source={}
for q,r,(fam,b,status) in zip(nodes,resp,meta):
    if q['id']!=r['id'] or r.get('error'):raise ValueError(r)
    assert (r['cost_bb'],r['live'],r['pot_bb'])==(b,2 if status=='folded' else 3,18+b*(1+(status=='called')))
    moves=[0,b]+[float(x)/200 for x in r['details']['menu'] if type(x)==int];rec=r['raise_to_bb'] if r['action']=='raise' else (0 if r['action']=='fold' else b)
    assert rec in moves
    recommend[q['id']]=rec;source[q['id']]=r['source']
    for seed in config['seeds']:
        row=[q['id'],config['third_status'].index(status),b,seed,config['samples_per_seed'],*[card(c) for c in q['hole']+q['board']],len(moves),*moves]
        inputs.append(' '.join(map(str,row)))
with tempfile.TemporaryDirectory() as tmp:
    exe=str(Path(tmp)/'oracle')
    subprocess.run(['g++','-O3','-std=c++17',str(SRC/'oracle.cpp'),'-o',exe],check=True)
    cp=subprocess.run([exe],input='\n'.join(inputs)+'\n',capture_output=True,text=True,check=True)
rawpath=HERE/'flop-pairs.csv';rawpath.write_text('id,seed,tight,turn_pressure,action_bb,reference_bb,delta_bb,se_bb,ess\n'+cp.stdout)
G=collections.defaultdict(list)
for r in csv.DictReader(rawpath.open()):
    G[(r['id'],float(r['action_bb']),float(r['reference_bb']))].append((float(r['delta_bb']),float(r['se_bb']),float(r['ess']),int(r['tight']),int(r['turn_pressure'])))
def sign(rows):
    assert len(rows)==8
    lo=min(d-4.5*s for d,s,_,_,_ in rows); hi=max(d+4.5*s for d,s,_,_,_ in rows)
    # A sign reversal must hold under both seeds within each opposing model.
    models=collections.defaultdict(list)
    for d,s,_,t,p in rows:models[t,p].append((d,s))
    opposite=(any(min(x-4.5*y for x,y in vals)>1 for vals in models.values()) and
              any(max(x+4.5*y for x,y in vals)<-1 for vals in models.values()))
    return 'positive' if lo>1 else 'negative' if hi< -1 else 'model-reversal' if opposite else 'unresolved'
summary=[]; penalties=[]
for q,(_,b,status) in zip(nodes,meta):
    id=q['id'];rec=recommend[id]; alternatives=[]
    def comp(a,r):
        if a>r: return G[id,a,r]
        return [(-d,s,e,t,p) for d,s,e,t,p in G[id,r,a]]
    moves=sorted(set(x for i,a,ref in G for x in (a,ref) if i==id))
    for a in moves:
        if rec==a:continue
        z=comp(a,rec)
        if sign(z)=='positive':
            alternatives.append(a)
            penalties.append([id,rec,a,min(d for d,*_ in z),max(d for d,*_ in z)])
    c=comp(b,0);rs={a:comp(a,b) for a in moves if a>b}
    summary.append([id,rec,source[id],sign(c),round(min(d for d,*_ in c),2),round(max(d for d,*_ in c),2),
                '; '.join(f'{a:g} {sign(v)} [{min(d for d,*_ in v):.2f},{max(d for d,*_ in v):.2f}]' for a,v in rs.items()),
                ';'.join(map(str,alternatives))])
def save(path,head,rows):
    with path.open('w') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)
save(HERE/'flop-summary.csv',['id','recommended_total_flop_bb','coverage','call_minus_fold','min_call_delta','max_call_delta','raise_minus_call_bb','robust_estimated_better_choices'],summary)
save(HERE/'flop-flags.csv',['id','recommended_bb','alternative_bb','minimum_paired_estimate_bb','maximum_paired_estimate_bb'],penalties)
allids={v[0] for v in penalties}
print('nodes',len(summary),'flagged',len(allids),'source',collections.Counter(source.values()),'call/fold',collections.Counter(v[3] for v in summary))
print('minimum effective posterior draws:',min(e for vals in G.values() for _,_,e,_,_ in vals))
for row in summary:
 if row[0] in allids:print(*row,sep=' | ')
