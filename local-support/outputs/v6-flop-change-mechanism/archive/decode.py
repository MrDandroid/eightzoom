"""Trace the exact frozen query keys to native regrets, snapshots and exports. Read-only."""
import argparse,csv,hashlib,json,struct
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
PROBES=OUT.parent/'probes'
ARCHIVES=OUT.parents[1]/'v6-overlap-attribution-100m'/'historical'
DT=np.dtype([('key','<u8'),('offset','<u8'),('n','u1'),('pre','u1')])

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def table_key(h,b):
    k=h^(np.uint64(0x9e3779b97f4a7c15)*(b+np.uint64(1)))
    k=(k^(k>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    k=(k^(k>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return (k^(k>>np.uint64(31)))|np.uint64(1)

def read_store(p,keys):
    with p.open('rb') as f: magic,n,k=struct.unpack('<8sQQ',f.read(24))
    assert magic==b'PLBP4\x00\x00\x00' and p.stat().st_size==24+18*n+4*k
    idx=np.memmap(p,dtype=DT,mode='r',offset=24,shape=(n,))
    slots=np.memmap(p,dtype='<i4',mode='r',offset=24+18*n,shape=(k,))
    order=np.argsort(idx['key'])
    pick=idx[order[np.searchsorted(idx['key'][order],keys)]]
    assert np.array_equal(keys,pick['key']) and (pick['pre']==0).all()
    n=pick['n'].astype(int)
    ofs=pick['offset'].astype('int64')
    valid=np.arange(n.max())[None,:]<n[:,None]
    ids=np.where(valid,ofs[:,None]+np.arange(n.max())[None,:],0)
    return n,ofs,ids,np.where(valid,slots[ids],0),valid

def checkpoint(folder,keys):
    meta=json.loads((folder/'complete.json').read_bytes())
    p=folder/'blueprint.bin'; q=folder/'snapshots.sum'
    assert sha(p)==meta['checkpoint_sha256'] and sha(q)==meta['snapshot_sha256']
    n,o,ids,r,mask=read_store(p,keys)
    with q.open('rb') as f:
        magic,count=struct.unpack('<8sQ',f.read(16));assert magic==b'PLSA1\x00\x00\x00'
        bounds=np.array(struct.unpack('<'+'Q'*(count+1),f.read(8*(count+1))))
    assert (ids[mask]<bounds[0]).all() and q.stat().st_size==24+8*count+2*int(bounds[-1])
    snap=np.memmap(q,dtype='<u2',mode='r',offset=24+8*count,shape=(int(bounds[-1]),))
    return n,o,mask,r,np.where(mask,snap[ids],0).astype('int32'),count,meta

def normalized(a,mask):
    z=a.sum(axis=1,keepdims=True)
    return np.divide(a,np.maximum(z,1),dtype=float)*np.greater(z,0)+mask/mask.sum(axis=1,keepdims=True)*np.equal(z,0)

def regret_strategy(r,mask):
    v=np.maximum(r,0).astype('float32')
    # sequential f32 addition as in the store (menus here have at most six actions).
    total=np.cumsum(v,axis=1,dtype='float32')[:,-1:]
    return np.where(total>0,v/np.maximum(total,1),mask.astype('float32')/mask.sum(axis=1,keepdims=True).astype('float32'))

def inputs(seed):
    receipt=json.loads((ARCHIVES/f'seed-{seed}-run.json').read_bytes())
    early,late=map(Path,receipt['models']); a=early.parents[2];b=late.parents[2]
    for p,h in zip((early,late),receipt['hashes']):assert sha(p)==h
    return (a/('checkpoints' if seed==11 else 'audit-checkpoints')/'checkpoint-7000000',b/'checkpoints'/'checkpoint-98952000',b/'checkpoints'/'checkpoint-100000000',early,late)

def analyze(seed,tsv):
    with tsv.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    def col(k,dt=float):return np.array([r[k] for r in rows],dtype=dt)
    k=table_key(col('key',np.uint64),col('bucket',np.uint64))
    assert len(set(k.tolist()))==len(k)
    c7,c98,c100,ex7,ex100=inputs(seed)
    n,o,mask,r7,s1,a,m7=checkpoint(c7,k)
    n1,o1,_,r98,s54a,b,m98=checkpoint(c98,k)
    n2,o2,_,r100,s54,c,m100=checkpoint(c100,k)
    assert np.array_equal(n,n1) and np.array_equal(n,n2) and np.array_equal(o,o1) and np.array_equal(o,o2)
    assert (a,b,c)==(1,54,54) and np.array_equal(s54a,s54)
    p7=regret_strategy(r7,mask);p98=regret_strategy(r98,mask);p100=regret_strategy(r100,mask)
    quant_last=np.floor((p98*np.float32(255)).astype(float)+.5).astype('int32')
    mids=s54-s1-quant_last
    q52=normalized(mids,mask);q53=normalized(s54-s1,mask)
    # Every covered snapshot has sum approx 255 with at most 0.5 rounding error per action.
    for mass,period in ((s1,1),(mids,52),(s54,54)):
        assert ((mass>=0)&(mass<=255*period)).all()
        assert (np.abs(mass.sum(axis=1)-255*period)<=period*.5*n).all()
    assert (s54<65535).all()
    avgs=[]
    for exp,quant in [(ex7,s1),(ex100,s54)]:
        _,oe,_,ex,exmask=read_store(exp,k); assert np.array_equal(oe,o) and np.array_equal(mask,exmask)
        t=quant.astype('float32')
        expected=np.floor(((t/t.sum(axis=1,keepdims=True))*np.float32(1e6)).astype(float)+.5).astype('int32')
        assert np.array_equal(ex,expected)
        avgs.append(normalized(ex,mask))
    early,late=avgs
    # Empty row exports are excluded by the probe protocol; equal positive weights may still be uniform.
    assert np.max(np.abs(col('pcheck7')-early[:,0]))<1e-5 and np.max(np.abs(col('pcheck100')-late[:,0]))<1e-5
    uni=mask/n[:,None]
    spread=lambda x: np.max(np.abs(x-uni),axis=1)
    vc,b2c,c2b=col('visits',int),col('bet_check',int),col('check_bet',int)
    check_largest=lambda r:(np.argmax(np.where(mask,r,-np.inf),axis=1)==0)&(r[:,0]>0)
    features={
      'export_check_7':early[:,0], 'export_check_100':late[:,0],
      'added_53_snap_check':q53[:,0], 'middle_52_snap_check':q52[:,0],
      'current_check_7':p7[:,0], 'current_check_98_952':p98[:,0], 'current_check_100':p100[:,0],
      'current_check_rise':p100[:,0]-p7[:,0]>1e-6,
      'export_check_rise_1pp':late[:,0]>early[:,0]+.01,
      'export_check_fall_1pp':late[:,0]<early[:,0]-.01,
      'early_single_snapshot_weight_in_late':s1.sum(axis=1)/s54.sum(axis=1),
      'export_early_uniform_exact':spread(early)<1e-6,'export_early_uniform_within_1pp':spread(early)<=.010001,
      'export_late_uniform_exact':spread(late)<1e-6,'export_late_uniform_within_1pp':spread(late)<=.010001,
      'export_early_near_pure_any':early.max(axis=1)>=.95-1e-6,
      'export_early_near_pure_ordinary_bet':np.max(np.where(mask&(np.arange(mask.shape[1])[None,:]>0)&(np.arange(mask.shape[1])[None,:]<n[:,None]-1),early,0),axis=1)>=.95-1e-6,
      'export_late_near_pure_any':late.max(axis=1)>=.95-1e-6,
      'raw7_uniform':spread(p7)<1e-6,'raw100_uniform':spread(p100)<1e-6,
      'raw7_all_zero':np.all(r7==0,axis=1),'raw100_all_zero':np.all(r100==0,axis=1),
      'raw7_all_nonpositive':r7.max(axis=1)<=0,'raw100_all_nonpositive':r100.max(axis=1)<=0,
      'raw7_check_positive':r7[:,0]>0,'raw100_check_positive':r100[:,0]>0,
      'raw7_check_largest_positive':check_largest(r7),'raw100_check_largest_positive':check_largest(r100),
      'raw7_check_minus_best_bet_ticks':r7[:,0].astype(float)-np.max(np.where(mask[:,1:],r7[:,1:],-np.inf),axis=1),
      'raw100_check_minus_best_bet_ticks':r100[:,0].astype(float)-np.max(np.where(mask[:,1:],r100[:,1:],-np.inf),axis=1),
      'raw7_any_prunable_bet':((r7[:,1:]<=-300_000_000)&mask[:,1:]).any(axis=1),
      'raw100_any_prunable_bet':((r100[:,1:]<=-300_000_000)&mask[:,1:]).any(axis=1),
      'raw7_any_floor':(r7<=-310_000_000).any(axis=1),'raw100_any_floor':(r100<=-310_000_000).any(axis=1),
      'raw7_any_pos_saturated':(r7>=2**31-1).any(axis=1),'raw100_any_pos_saturated':(r100>=2**31-1).any(axis=1)
    }
    metrics={}
    for name,w in [('all',vc),('ordinary_bet_to_check',b2c),('check_to_ordinary_bet',c2b)]:
        metrics[name]={'total_visits':int(w.sum()),'distinct_keys':int((w>0).sum()),**{j:float(np.average(y,weights=w)) for j,y in features.items()}}
    sources=[{'iteration':x['iteration'],'last_snapshot':x['last_snapshot_iteration'],'snapshots':x['snapshot_count'],'regret_sha':x['checkpoint_sha256'],'snapshot_sha':x['snapshot_sha256'],'native_collisions':x['collisions'],'arena_full':x['full']} for x in (m7,m98,m100)]
    return dict(seed=seed,probe_sha256=sha(tsv),sources=sources,metrics=metrics)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('block');p.add_argument('seeds',nargs='*',type=int,default=[11,22,33]);args=p.parse_args()
    for seed in args.seeds:
        data=analyze(seed,PROBES/args.block/f'seed-{seed}.tsv')
        folder=OUT/args.block;folder.mkdir(exist_ok=True)
        (folder/f'seed-{seed}.json').write_text(json.dumps(data,indent=2),encoding='utf8')
        print(args.block,seed,{k:[round(v[j],4) for j in ('export_check_7','export_check_100','current_check_7','current_check_100','export_early_uniform_exact')] for k,v in data['metrics'].items()},flush=True)

