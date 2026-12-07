"""Every opponent decision, including alternative continuations, must agree with the independently fixed input formula."""
from pathlib import Path
import os, tempfile, importlib.util, concurrent.futures, json, subprocess, shutil, csv
root=Path(__file__).resolve().parent
crate=root/'verify';(crate/'src').mkdir(exist_ok=True,parents=True)
for f in ('Cargo.toml','Cargo.lock'):
    (crate/f).write_text((root/f).read_text(encoding='utf8').replace('name = "key_probe"','name = "price_parity_probe"'),encoding='utf8')
shutil.copyfile(root/'src/price.rs',crate/'src/price.rs')
s=(root/'src/main.rs').read_text(encoding='utf8')
call='let ix=price::probe_opponent(ctx.field,st,menu,u,SCHEME.get().unwrap());'
assert s.count(call)==1
s=s.replace(call,call+'''
        let primary=opponent_index(ctx.field,st,menu,u);
        assert_eq!(ix,primary,"production and independent corrected opponents disagree");
        CHECKS.fetch_add(1,Relaxed);''')
s=s.replace('static SCHEME:', 'static CHECKS:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);\nstatic SCHEME:')
s=s.replace('"keys":sums.len()', '"keys":sums.len(),"opponent_decisions_verified":CHECKS.load(Relaxed)')
(crate/'src/main.rs').write_text(s,encoding='utf8')
target=Path('E:/eightzoom/worktrees/universal-zoom8/learning/zoom8_mccfr/target')
subprocess.run(['cargo','build','--release','--locked','--offline','--target-dir',str(target)],cwd=crate,check=True)
shutil.copyfile(target/'release/price_parity_probe.exe',crate/'price_parity_probe.exe')
prev=root.parents[1]/"v6-postflop-overlap-actions"
sp=importlib.util.spec_from_file_location("old",prev/"run_diagnostics.py")
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old);old=old.old
params=old.read(prev/'protocol.json')['frozen']['holdout']
ref,_=old.frozen.frozen_code()
os.environ['PROBE_SCHEME']='actual'
def run(seed):
    cfg,mods,_=old.frozen.verify_seed(old.PREV/'training',seed,ref)
    with tempfile.TemporaryDirectory(dir=crate) as tmp:
        dst=Path(tmp)/'rows'
        old.guarded([crate/'price_parity_probe.exe',cfg,old.BUNDLE/'buckets',params['n'],params['deck'],dst,*mods],old.BUNDLE)
        refrows={ (int(r['key']),int(r['bucket'])):r for r in csv.DictReader((root/'holdout'/f'seed-{seed}.tsv').open(encoding='utf8'),delimiter='\t') }
        summary={}
        for l in dst.open('rb'):
            if b'"type":"probe"' in l:
                r=json.loads(l);p=refrows.pop((r['key'],r['bucket']))
                assert int(p['visits'])==r['visits'] and int(p['bet_check'])==r['sampled'][1][0] and int(p['bet_check_delta_ticks'])==r['delta'][1][0]
            if b'"type":"summary"' in l:summary=json.loads(l)
        assert not refrows and summary['hands']==params['n']*24 and summary['opponent_decisions_verified']>0
        return dict(seed=seed,**summary)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    rows=list(pool.map(run,[11,22,33]))
old.write(crate/'production-parity.json',dict(data=rows,executable_sha256=old.filehash(crate/'price_parity_probe.exe'),synthetic_sha256=old.filehash(Path('E:/eightzoom/worktrees/universal-zoom8/learning/zoom8_mccfr/src/synthetic.rs'))))
print(rows)
