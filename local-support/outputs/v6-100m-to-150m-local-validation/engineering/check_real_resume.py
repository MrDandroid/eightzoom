"""Two short updates on disposable copies. Does not enter or advance a production job."""
from pathlib import Path
import datetime,json,os,subprocess,sys,tempfile,time,shutil
import psutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from preflight import BIN,sha,load,require,atomic,controls,INPUT_FILES

def exec_native(args, logfile, marker):
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    env.update(ZOOM8_THREADS="20",ZOOM8_STORE_GB=str(marker["runtime_store_budget_gb"]),ZOOM8_INDEX_GUARD_PCT=str(marker["runtime_index_guard_pct"]))
    with logfile.open("wb") as dest, subprocess.Popen([str(BIN),*map(str,args)],cwd=ROOT,env=env,stdout=dest,stderr=subprocess.STDOUT) as child:
        try:
            while child.poll() is None:
                controls();time.sleep(.35)
            require(child.returncode==0,f"{logfile.name} exit code {child.returncode}")
        finally:
            if child.poll() is None: child.kill();child.wait()

base=ROOT/"engineering"/"real-reopen"
base.mkdir(exist_ok=True)
main=load(ROOT/"preflight.json")
require(main["ready"] and sha(BIN)==main["trainer_sha256"],"preflight or trainer changed")
summary={}
for s,r in main["seeds"].items():
    parent=Path(r["parent_checkpoint"]); original=load(parent/"complete.json");prev=original;steps=[]
    logdir=base/s;logdir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base,prefix=f"disposable-{s}-") as tmp:
        child=Path(tmp)/"scratch-run"
        exec_native(["prepare-extension",parent,child,150000000],logdir/"prepare.log",original)
        for t in (100000256,100000512):
            exec_native(["train-extension",child,t,900],logdir/f"to-{t}.log",original)
            ck=child/f"checkpoint-{t}";m=load(ck/"complete.json")
            require(m["seed"]==int(s) and m["iteration"]==t and m["stage_iterations"]==256 and m["runtime_threads"]==20,"resume origin/iteration/thread mismatch")
            require(m["snapshot_count"]==54 and m["last_snapshot_iteration"]==98952000 and m["snapshot_sha256"]==original["snapshot_sha256"],"off-boundary snapshot changed")
            require(all(sha(ck/n)==m[k] for k,n in INPUT_FILES.items()),"scratch checkpoint failed hashes")
            require(m["checkpoint_sha256"]!=prev["checkpoint_sha256"] and m["stage_nodes"]>0 and all(x>0 for x in m["regret_update_calls_by_street"]),"no actual state update")
            require(not m["full"] and m["collisions"]==0 and m.get("extension_sha256") is not None,"invalid extension or capacity")
            steps.append({k:m[k] for k in ("iteration","stage_iterations","stage_nodes","runtime_threads","snapshot_count","checkpoint_sha256","snapshot_sha256","extension_sha256")});prev=m
    require(sha(parent/"blueprint.bin")==original["checkpoint_sha256"] and {d.name for d in Path(r["child_checkpoint"]).parent.glob("checkpoint-*") if d.is_dir()}=={"checkpoint-100000000"},"official job or parent altered before manual start")
    summary[s]=steps
result={"completed":True,"purpose":"ephemeral real checkpoint restore, update+save, restart and update+save; all disposable copies are deleted; official runs remain at 100M","trainer_sha256":sha(BIN),"seeds":summary,"verified_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}
atomic(base/"verified.json",result)
main["short_reopen_test"]={"path":str(base/"verified.json"),"sha256":sha(base/"verified.json"),"completed":True}
atomic(ROOT/"preflight.json",main)
print("Real parent load, update, save and second-process restart passed:", list(summary))

