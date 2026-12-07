import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import psutil

here = Path(__file__).resolve().parent
parent = here.parent.parent/"v6-150m-to-300m-local-validation"
ev = parent/"evaluation"
history = here.parent.parent/"v6-300m-public-history-call-fold"
sys.path.insert(0,str(ev))
from scoring import score
sys.path.insert(0,str(history/"qa"))
from check_namespaces import mix

def read(path):
    return json.loads(path.read_bytes())

def save(name,x):
    with (here/name).open("x",encoding="utf8") as f:
        json.dump(x,f,indent=2)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

n,deck_seed=131072,7139150273906614120
plan=read(parent/"protocol.json")
base=read(next((ev/"qa_equal").glob("attempt-*/input.json")))
model=parent/"exports/11/300000000/policy.bin"
receipt=read(model.parent/"validated.json")
native=ev/"v6_extension_evaluate.exe"
assert receipt["seed"] == 11 and receipt["iteration"] == 300000000 and receipt["snapshot_count"] == 169
assert sha(native)==base["exe_sha256"]
assert sha(model)==receipt["policy_sha256"]
assert sha(ev/"scoring.py")=="be87c3a45ead2fdd84e9f9d2330a78b2f2b9708a675a79a4d83b972220162d7e"
assert sha(parent/"protocol.json")==receipt["protocol_sha256"]==base["protocol_sha256"]
for p in base["models"]:
    assert p["sha256"]==plan["parent_model_sha256"][str(p["seed"])] and sha(Path(p["path"]))==p["sha256"]
base["mode"]="seed11_independent_once_n131072"
base["models"][1] = dict(seed=11,stage=300000000,path=str(model),sha256=receipt["policy_sha256"])
streams=read(history/"qa/namespace-report.json")["checked"]
for p in (ev/"qa_equal",ev/"qa_historical"):
    r=read(p/"qa.json");streams[p.name]=[r["deck"],r["clusters"]]
key=mix(np.uint64(deck_seed)^mix(np.arange(n,dtype=np.uint64)))
assert len(np.unique(key))==n
for seed,total in streams.values():
    assert not len(np.intersect1d(key,mix(np.uint64(seed)^mix(np.arange(total,dtype=np.uint64)))))
save("readout-plan.json",dict(clusters=n,deck_seed=deck_seed,seeds=[11],threads=2,priority="below_normal",
   models=base["models"],tests="whole net B-A; both-supported B-H; worst-decile B-A; paired deck-cluster 95% intervals",
   seperately_reserved_streams_checked=streams,used_for_formal_gate=False))
save("input.json",base)
def guard():
    assert psutil.virtual_memory().available>=4*2**30 and shutil.disk_usage(here).free>=50*2**30
guard()
start=time.monotonic()
with (here/"native.log").open("xb") as f, subprocess.Popen([str(native),str(here/"input.json"),str(n),str(deck_seed),str(here),"2"],stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW) as child:
    try:
        while child.poll() is None:
            guard()
            time.sleep(1)
        assert child.returncode==0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
r=read(here/"run.json")
assert r["input"]==base and r["illegal_moves"]==r["settlement_errors"]==0
assert r["hands"]==144*n and r["after_rake"] and r["bb_ticks"]==200
assert r["data_sha256"]==sha(here/"data.bin")
all_groups=score(here/"data.bin",n)
for s in ("22","33"):
    assert all(all_groups[s]["net_bb100"][k]["point"]==0 for k in ("B-A","B-H"))
g=all_groups["11"]
res=dict(clusters=n,hands_seed11=48*n,hands_per_policy=g["hands_per_arm"],net=g["net_bb100"],
         tail=g["tail_bb_hand"],seconds=time.monotonic()-start,model_sha256=receipt["policy_sha256"],
         illegal_moves=r["illegal_moves"],settlement_errors=r["settlement_errors"],data_sha256=r["data_sha256"])
save("seed11-result.json",res)
print(json.dumps(res,indent=2))
