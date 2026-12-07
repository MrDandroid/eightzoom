"""Frozen descriptive seed-11 comparison. Does not update any policy."""
import ctypes
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np

ROOT = Path(__file__).resolve().parent
DECK, N = 6987059812618502331, 131072
THREADS = 5
STAGES = (150_000_000, 300_000_000)
EXE = ROOT / "driver/v6_seed11_pure_sources.exe"
RULES = ROOT / "no-overrides.tsv"
SE = 1.959963984540054
METHOD = "All completed hands after rake. A=150M B=300M. Per source, average seat rotations and equal weight within the two foreign layouts per deck. Paired 95% normal intervals by independent deck for mean B-A (BB/100) and expected shortfall10 B-A (BB/hand) with paired cluster influence. All counts and no exclusions; descriptive only."

def load(path):
    return json.loads(path.read_bytes())

def write_once(path, obj):
    if path.exists():
        assert load(path) == obj, path
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(obj, f, indent=2)

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def freeze():
    sys.path.insert(0,str(ROOT.parents[1]/"v6-300m-public-history-call-fold/qa"))
    from check_namespaces import mix
    prior = load(ROOT.parent/"protocol.json")
    reserved = {**prior["prior_streams_excluded"], **{f"single11_{k}":v for k,v in prior["new_streams"].items()}}
    def keys(seed, count):
        return mix(np.uint64(seed) ^ mix(np.arange(count,dtype=np.uint64)))
    new_keys=np.sort(keys(DECK,N))
    assert len(np.unique(new_keys))==N
    for seed,count in reserved.values():
        assert not len(np.intersect1d(new_keys,keys(seed,count))), (seed,count)
    base=load(ROOT.parent/"history-input.json")
    original=load(ROOT.parents[1]/"v6-seed11-150m-300m-development-readout/input.json")
    assert base["models"][0]==original["models"][1]
    for i,stage in enumerate(STAGES):
        manifest={**base,"models":[original["models"][i], *base["models"][1:]],"hero_stage":stage}
        assert [(m["seed"],m["stage"]) for m in manifest["models"]]==[(11,stage),(22,STAGES[0]),(33,STAGES[0])]
        write_once(ROOT/f"input-{stage}.json",manifest)
    rules=b"seed\tkey\tbucket\thistory\taction\n"
    if not RULES.exists():
        with RULES.open("xb") as f:f.write(rules)
    assert RULES.read_bytes()==rules
    stamp=ROOT/"plan.json"
    record={"deck_seed":DECK,"clusters":N,"namespaces_checked":reserved,"intersection_actual_deal_seeds":0,
            "sha256_deal_seeds_le_sorted":hashlib.sha256(new_keys.astype("<u8").tobytes()).hexdigest(),
            "rule":METHOD,"threads":THREADS,"exe_sha256":sha(EXE),"runner_sha256":sha(Path(__file__)),
            "manifest_sha256":[sha(ROOT/f"input-{s}.json") for s in STAGES],"rules_sha256":sha(RULES)}
    record["time_utc"]=load(stamp)["time_utc"] if stamp.exists() else datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_once(stamp,record)

class Memory(ctypes.Structure):
    _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[(key,ctypes.c_uint64) for key in
        ("physical","available","page","free_page","virtual","free_virtual","extra")]

def guard():
    m=Memory(); m.length=ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)), "RAM reading failed"
    free=shutil.disk_usage(ROOT).free
    if m.available<4*2**30 or free<50*2**30:
        raise RuntimeError(f"Resource floor: RAM={m.available}, disk={free}")
    return m.available,free

def simulate(stage):
    directory=ROOT/str(stage); directory.mkdir(exist_ok=True)
    if not (directory/"run.json").exists():
        assert not any(directory.iterdir()), f"Partial output needs review: {directory}"
        t=time.monotonic()
        min_ram,min_disk=guard()
        cmd=[EXE,"replay",ROOT/f"input-{stage}.json",str(N),str(DECK),directory,str(THREADS),RULES]
        with (ROOT/f"stage-{stage}.log").open("xb") as log, subprocess.Popen(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) as p:
            try:
                while p.poll() is None:
                    ram,disk=guard();min_ram=min(ram,min_ram);min_disk=min(disk,min_disk)
                    time.sleep(.25)
            finally:
                if p.poll() is None:p.kill();p.wait()
            assert p.returncode==0, p.returncode
        write_once(ROOT/f"resource-{stage}.json",{"wall_seconds":time.monotonic()-t,"min_sampled_available_ram":min_ram,"min_disk":min_disk})
    meta=load(directory/"run.json")
    assert meta["clusters"]==N and meta["deck_seed"]==DECK and meta["hands"]==40*N
    assert meta["matchup_shape"]==[N,1,5,8] and meta["model_stages"]==[stage,STAGES[0],STAGES[0]]
    assert meta["checked_terminal_outcomes"]==N*40*3 and meta["settlement_errors"]==meta["illegal_actions"]==0
    assert meta["inputs"]==load(ROOT/f"input-{stage}.json") and meta["rules_sha256"]==sha(RULES)
    assert meta["data_sha256"]==sha(directory/"data.bin") and meta["histories_sha256"]==sha(directory/"histories.bin")
    data=np.memmap(directory/"data.bin",dtype="<i4",mode="r",shape=(N,5,8,14))
    for i in (0,3,6):
        assert np.array_equal(data[...,i],data[...,i+1]) and np.array_equal(data[...,i],data[...,i+2])
    assert not data[...,9:].any()
    return data

def paired(x):
    point=float(np.mean(x)); half=SE*float(np.std(x,ddof=1))/np.sqrt(N)
    return {"point":point,"ci95":[point-half,point+half]}

def summarize(data,fields):
    # Aggregate the distinct marginal quantiles first, then compare paired influence per deck.
    per_deck=[]; influence=[]; tails=[]
    for d in data:
        pay=d[:,fields,:,:][:,:,:,0].reshape(N,-1)
        q=float(np.partition(pay.ravel(),(pay.size+9)//10-1)[(pay.size+9)//10-1])
        per_deck.append(pay.mean(axis=1)*.5)
        u=(q+10*np.minimum(pay-q,0).mean(axis=1))/200
        influence.append(u);tails.append(float(u.mean()))
    return {"hands_per_version":N*8*len(fields),"BB100_A":float(per_deck[0].mean()),"BB100_B":float(per_deck[1].mean()),
            "delta_BB100":paired(per_deck[1]-per_deck[0]),"tail_BB_A":tails[0],"tail_BB_B":tails[1],
            "delta_tail_BB_hand":paired(influence[1]-influence[0])}

if __name__=="__main__":
    freeze()
    guard()
    results=[simulate(s) for s in STAGES]
    groups={"rank_price":[0],"budget":[1],"aggressive":[2],"foreign_combined":[3,4],"foreign_layout_0":[3],"foreign_layout_1":[4]}
    scored={}
    for name,fields in groups.items():
        guard()
        scored[name]=summarize(results,fields)
    write_once(ROOT/"results.json",{"deck_seed":DECK,"clusters":N,"seeds":[11],"by_source":scored,
                "identical_triplicate_rows_each":40*N,"native_arms_per_round":3,"files_sha256":[sha(ROOT/str(s)/"data.bin") for s in STAGES]})
    print(json.dumps(scored,indent=2))
