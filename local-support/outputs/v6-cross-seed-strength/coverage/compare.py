"""Read-only coverage sensitivity and frozen full-policy endpoint byte parity."""
from pathlib import Path
import hashlib,json,subprocess,shutil,time
import numpy as np
import psutil
root=Path(__file__).resolve().parent
previous=root.parent/'current-runner'/'final'
n=65536
def run():
    native=root/'v6_overlap_league.exe'
    shutil.copyfile('E:/eightzoom/build/zoom8-rank-diagnostic/release/v6_overlap_league.exe',native)
    with (root/'stderr.txt').open('w') as err, subprocess.Popen([str(native),str(previous/'input.json'),str(n),'4227764464186434212',str(root),'16'],stderr=err) as p:
        try:
            while p.poll() is None:
                if psutil.virtual_memory().available<4*2**30 or shutil.disk_usage(root).free<50*2**30: raise RuntimeError('resource floor')
                time.sleep(.5)
            assert p.returncode==0
        finally:
            if p.poll() is None:p.kill();p.wait()
def interval(a):
    x=a.mean(); d=a.std(ddof=1)*1.959963984540054/np.sqrt(n)
    return dict(bb100=x,ci95=[x-d,x+d])
def score():
    a=np.memmap(root/'data.bin',dtype='<i4',mode='r',shape=(n,3,8,8,3,2))
    old=np.memmap(previous/'data.bin',dtype='<i4',mode='r',shape=(131072,3,8,8,2,2))
    for off in range(0,n,256):
        assert np.array_equal(a[off:off+256,:,:,:,:2,:],old[off:off+256])
    # decks x hero seeds x opponent panel x policy
    p=a[...,0].mean(axis=3)*.5
    panels=np.stack([p[:,:,0:2].mean(axis=2),p[:,:,2:4].mean(axis=2),p[:,:,4:8].mean(axis=2)],axis=2)
    def pack(v):
        def report(z):
            e,l,m=z.T
            assert np.max(np.abs((l-e)-((l-m)+(m-e))))<1e-10
            return {'LL_minus_EE':interval(l-e),'LL_minus_hybrid':interval(l-m),'hybrid_minus_EE':interval(m-e),'levels':{'EE':interval(e),'LL':interval(l),'hybrid':interval(m)}}
        return {k:report(v[:,j]) for j,k in enumerate(['early','late','mixed'])}|{'pooled':report(v.mean(axis=1))}
    meta=json.loads((root/'run.json').read_bytes())
    result=dict(seed=meta['deck_seed'],clusters=n,comparison='LL minus early on joint positive else late, plus latter minus EE. Sequential policy decomposition ordered this way. Crossing branches may affect attribution.',unchanged_reference_hero_net_and_rake_pairs=n*3*8*8*2,seeds={s:pack(panels[:,j]) for j,s in enumerate([11,22,33])},all=pack(panels.mean(axis=1)),hybrid_choices=meta['hybrid_selections_street_noncommon_common'],native_sha256=hashlib.sha256((root/'v6_overlap_league.exe').read_bytes()).hexdigest())
    (root/'result.json').write_text(json.dumps(result,indent=2),'utf8')
    for k,v in result['all'].items(): print(k,[(key,round(v[key]['bb100'],2),[round(x,2) for x in v[key]['ci95']]) for key in ['LL_minus_EE','LL_minus_hybrid','hybrid_minus_EE']])
    for s,v in result['seeds'].items():print(s,v['pooled']['LL_minus_hybrid'],v['pooled']['hybrid_minus_EE'])
if __name__=='__main__':
    import sys
    if '--score' not in sys.argv:run()
    score()

