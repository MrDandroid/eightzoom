"""Reconstruct frozen selectors with integer tick sums and scan raw reconciled outcomes."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DT = np.dtype([('k','<u8'),('b','<u4'),('r','u1'),('base','u1'),('on','u1'),('pad','u1'),('v','<i4'),('c','<i4'),('t','<i4')])
SEEDS=[11,22,33]
FIELDS=['rank_price','categorical_budget','aggressive','cross_seed']

def data(phase):
    path = ROOT/phase/'data.bin'
    meta = json.loads((path.parent/'run.json').read_bytes())
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==meta['data_sha256']
    x=np.memmap(path,dtype=DT,mode='r').reshape(meta['shape'])
    assert x.shape[1:]==(3,5,8) and len(x)==131072
    return x

def feature_fit():
    dev=data('development')
    params={}
    with np.load(ROOT/'fit/rules.npz') as official:
        for i,seed in enumerate(SEEDS):
            totals=defaultdict(lambda:[-1,0,0,0])
            y=dev[:,i]
            d,f,s=np.nonzero(y['on'])
            r=y[d,f,s]
            for deck,field,k,b,raiser,val in zip(d.tolist(),f.tolist(),r['k'].tolist(),r['b'].tolist(),r['r'].tolist(),(r['t']-r['c']).tolist()):
                ph=(k,b)
                for parent in (9,raiser):
                    item=totals[(ph,parent)]
                    if deck!=item[0]:item[0]=deck;item[1]+=1
                    w=2 if field<3 else 1
                    item[2]+=w;item[3]+=w*val
            policies={}
            for idx,rec in enumerate(official[f's{seed}_keys']):
                ph=(int(rec[0]),int(rec[1]))
                _,pn,pw,pv=totals[(ph,9)]
                a=-1 if pn<24 else int(pv>0)
                children=[totals.get((ph,n)) for n in range(9)]
                split=sum(x is not None for x in children)>=2
                bs=[]
                for x in children:
                    b=a
                    if a>=0 and x is not None and x[1]>=12 and split:
                        _,cn,cw,cv=x
                        b=int(cn*cv*pw+16*pv*cw>0)
                    bs.append(b)
                policies[ph]=(a,tuple(bs))
            order=[(int(k),int(b)) for k,b in official[f's{seed}_keys']]
            assert set(order)==set(ph for ph,r in totals if r==9)
            pa=np.array([policies[k][0] for k in order])
            pb=np.array([policies[k][1] for k in order])
            assert np.array_equal(pa,official[f's{seed}_a'])
            assert np.array_equal(pb,official[f's{seed}_b'])
            params[seed]=policies
    return params

def ci(series):
    mean=series.mean()
    se=series.std(ddof=1)/np.sqrt(len(series))
    return np.asarray([mean,mean-1.959963984540054*se,mean+1.959963984540054*se])

def assess():
    params=feature_fit()
    print('All three complete selector tables match independent integer arithmetic.',flush=True)
    if 'dev' in sys.argv:return
    h=data('final')
    reference=json.loads((ROOT/'results/results.json').read_bytes())['summary']
    gains=np.zeros((len(h),3,4),dtype=np.float64)
    hist=np.zeros((2,480001),dtype=np.int64)
    changes=0
    for start in range(0,len(h),512):
        block=h[start:start+512]
        for i,seed in enumerate(SEEDS):
            y=block[:,i]
            d,f,s=np.nonzero(y['on'])
            r=y[d,f,s]
            assert np.all((r['r']<=8)&(r['base']<3))
            act=r['base'].copy(); ctx=act.copy()
            lookup=params[seed].get
            for j,(key,bucket,raiser) in enumerate(zip(r['k'].tolist(),r['b'].tolist(),r['r'].tolist())):
                p=lookup((key,bucket))
                if p and p[0]>=0:act[j]=p[0];ctx[j]=p[1][raiser]
            changes+=np.count_nonzero(ctx!=act)
            terminal=[]
            for j,choices in enumerate([act,ctx]):
                pay=y['v'].copy()
                pay[d,f,s]=np.choose(choices,[r['c'],r['t'],r['v']])
                terminal.append(pay)
                for field in range(5):
                    val,counts=np.unique(pay[:,field].ravel(),return_counts=True)
                    hist[j,val+60000]+=(2 if field<3 else 1)*counts
            delta=(terminal[1]-terminal[0]).mean(axis=2)*0.5
            g=gains[start:start+len(y),i]
            g[:,:3]=delta[:,:3];g[:,3]=delta[:,3:].mean(axis=1)
    for k,seed in enumerate(['all','11','22','33']):
        sd=gains.mean(axis=1) if seed=='all' else gains[:,k-1,:]
        for j,field in enumerate(['all']+FIELDS):
            avg=ci(sd.mean(axis=1) if j==0 else sd[:,j-1])
            assert np.allclose(avg,reference[seed][field]['B_minus_A_BB100'],rtol=1e-11,atol=1e-11)
    assert changes==reference['all']['all']['A_B_different_raw_hands']
    es=[]
    for bucket in hist:
        rem=bucket.sum()/10
        acc=0
        for j in np.flatnonzero(bucket):
            n=min(bucket[j],rem)
            acc+=n*(j-60000)
            rem-=n
            if rem==0:break
        es.append(acc/(bucket.sum()/10)/200)
    assert np.allclose(es,reference['all']['all']['CVaR10_BB_per_hand_A_B_V6'][:2],atol=1e-10)
    print(json.dumps({'all_20_cells_mean_ci_verified':True,'pooled_95':ci(gains.mean((1,2))).tolist(),'different_raw_hands':int(changes),'worst_decile_a_b':es}))

if __name__=='__main__':assess()
