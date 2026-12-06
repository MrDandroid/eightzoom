"""Isolated seed-11 Windows acceptance run for archived V7 average strategies."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from native_archive_trial import alloc, available

HERE = Path(__file__).resolve().parent
OUT = Path(r"E:\eightzoom\outputs")
LAB = Path(os.environ.get("EIGHTZOOM_AVERAGE_TRIAL", str(OUT / "v7-average-archive-seed11-audit-v1")))
if LAB.parent != OUT or not LAB.name.startswith("v7-average-archive-") or LAB.resolve() != LAB:
    raise ValueError("Use a new isolated lab under outputs")
LIVE = OUT / "v7-disk-live-seed11"
NATIVE = LIVE / "bin" / "zoom8_mccfr.exe"
TRIAL = Path(os.environ.get("EIGHTZOOM_AVERAGE_EXE", r"E:\eightzoom\build\v7-average-archive-final\release\zoom8_mccfr.exe"))
OLD = OUT / "v7-five-start-depths-pilot-v1" / "A11"
A11 = OLD / "train"
BUCKETS = json.loads((LIVE / "run" / "config.json").read_bytes())["buckets"]
MODEL = LAB / "native-run"
PLAN = 115_200
GIB = 2**30

def load(p):
    return json.loads(p.read_bytes())

def put(p, value):
    with p.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def sums(cp):
    return {p.name:sha(p) for p in cp.iterdir() if p.is_file()}

def size(p):
    return sum(alloc(f) for f in p.rglob("*") if f.is_file())

def launch(label, args):
    if not (LAB / "protocol.json").is_file():
        raise ValueError("missing isolated pilot protocol")
    log = LAB / (label + ".log")
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    env.update(ZOOM8_THREADS="20", RAYON_NUM_THREADS="20", ZOOM8_BUCKETS=BUCKETS,
               ZOOM8_STOP_FILE=str(LAB / "trial.stop"), RUST_BACKTRACE="1", PYTHONDONTWRITEBYTECODE="1")
    args = list(map(str,args))
    start = time.perf_counter()
    ram, free = available()
    if ram < 4*GIB or free < 50*GIB:
        raise RuntimeError("resource floor before start")
    with log.open("xb") as f:
        p=subprocess.Popen(args,cwd=LAB,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        while p.poll() is None:
            a,b=available()
            ram,free=min(ram,a),min(free,b)
            if ram < 4*GIB or free < 50*GIB:
                (LAB/"trial.stop").touch()
                p.kill()
                break
            time.sleep(.2)
        code=p.wait()
    put(LAB/(label+"-process.json"),dict(args=args,exit_code=code,wall_s=time.perf_counter()-start,
                                         min_available_ram=ram,min_volume_free=free))
    if code or (LAB/"trial.stop").exists():
        raise RuntimeError(f"{label} failed; see {log}")
    print(label, "completed", flush=True)

def cp(run,n):
    return run/f"checkpoint-{n}"

def snapshot_copy(src,dst):
    dst.mkdir(parents=True)
    for p in src.iterdir():
        if not p.is_file():
            raise ValueError("unexpected checkpoint directory")
        (dst/p.name).hardlink_to(p)

def labels(i):
    return LAB/f"archive-{i}"

def init():
    LAB.mkdir()
    put(LAB/"protocol.json",dict(seed=11,threads=20,official_checkpoint=2571670,
        formal_first_average=6944000,short_native_schedule_horizon=PLAN,native_exe=sha(NATIVE),
        source_a11="continuous paired V7 with three held-out initial depths; its original sampler differs",
        boundaries=[7999,8000,10001,19999,20000,20001,20257],ram_min_gib=4,disk_min_gib=50,
        same_state="same quiescent store; per-key regrets, strategy weights, sums and ancillary metadata",
        next_update="from 19,999: native one iteration for new snapshot then one for preflop recording; both sides 20 threads. Subsequent concurrent 256-step runs are liveness, not bitwise replay.",
        criteria="zero key/value/strategy differences; real nonempty averages updated after recovery; bounded native continuation; measure base and all ancestors and disclose native staging, peak and GUI compatibility"))
    put(LAB/"sources-before.json",{"a11-114000":sums(cp(A11,114000)),"a11-115200":sums(cp(A11,115200)),
        "formal-marker":sha(cp(LIVE/"run",2571670)/"complete.json"), "original_averaged_policy":sha(OLD/"average.bin")})
    launch("configure", [NATIVE,"init-mixed-v7",LAB/"short-profile.json",BUCKETS,11,PLAN,20,9.5])
    launch("base-7999",[NATIVE,"train",LAB/"short-profile.json",LAB/"base-run",7999,1200])
    from importlib.util import spec_from_file_location, module_from_spec
    spec=spec_from_file_location("disk_prepare",HERE.parent/"fixed_iterations"/"prepare_disk_resume.py")
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    module.prepare(cp(LAB/"base-run",7999),MODEL,PLAN)
    snapshot_copy(cp(MODEL,7999),cp(LAB/"preserved",7999))

def copy_config(src,dst):
    dst.mkdir(parents=True,exist_ok=True)
    for name in ("config.json","disk-origin.json"):
        if (src/name).is_file():
            if (dst/name).exists():
                if sha(src/name)!=sha(dst/name):
                    raise ValueError("different native run configuration")
            else:
                shutil.copyfile(src/name,dst/name)

def paired_archives():
    base=cp(LAB/"preserved",7999)
    (MODEL/"average-archive-test.owner").write_text("v7-average-archive-pilot\n",encoding="ascii")
    prior=[]
    for end in (8000,10001,19999):
        d=labels(end)
        launch(f"twin-{end}",[TRIAL,"average-archive-twin",MODEL,end,base,d,*prior])
        snapshot_copy(cp(MODEL,end),cp(LAB/"preserved",end))
        prior.append(d)
        target=cp(LAB/"restored",end)
        copy_config(MODEL,target.parent)
        launch(f"restore-{end}",[TRIAL,"average-archive-restore",base,target,*prior])
        launch(f"compare-{end}",[TRIAL,"average-archive-compare",cp(MODEL,end),target])

def trajectory():
    from average_native_resume import prove_trajectory
    r=LAB/"continued-from-full"
    for arm,parent in ((r,LAB/"preserved"),(LAB/"continued-from-delta",LAB/"restored")):
        copy_config(MODEL,arm)
        if not cp(arm,19999).exists():
            snapshot_copy(cp(parent,19999),cp(arm,19999))
        elif sums(cp(arm,19999))!=sums(cp(parent,19999)):
            raise ValueError("different starting point")
        checked("window-verify-"+arm.name,[NATIVE,"verify-v7-disk-run",arm,20000])
    prove_trajectory(NATIVE,TRIAL,r,LAB/"continued-from-delta",LAB,checked)

def checked(label,args):
    receipt=LAB/(label+"-process.json")
    if receipt.exists():
        previous=load(receipt)
        if previous["exit_code"]!=0 or previous["args"]!=list(map(str,args)) or not (LAB/(label+".log")).is_file():
            raise ValueError("different previous command")
        return
    launch(label,args)

def old_source():
    base,full=cp(A11,114000),cp(A11,115200)
    d=LAB/"archive-original-115200"
    r=cp(LAB/"original-restored",115200)
    copy_config(A11,r.parent)
    launch("source-seal",[TRIAL,"average-archive-seal",base,full,d])
    launch("source-restore",[TRIAL,"average-archive-restore",base,r,d])
    launch("source-compare",[TRIAL,"average-archive-compare",full,r])
    launch("source-release-export",[OLD.parent/"bin"/"zoom8_mccfr.exe","export-average",r,LAB/"source-restored-average.bin"])
    launch("source-policy-files",[TRIAL,"average-archive-policy-files",OLD/"average.bin",LAB/"source-restored-average.bin"])

def measure():
    before=load(LAB/"sources-before.json")
    assert before["formal-marker"]==sha(cp(LIVE/"run",2571670)/"complete.json")
    assert before["a11-114000"]==sums(cp(A11,114000)) and before["a11-115200"]==sums(cp(A11,115200))
    assert before["original_averaged_policy"]==sha(OLD/"average.bin")
    rows=[]
    for tag,base,ends,deltas,ref in [
        ("current-native-short-horizon",cp(LAB/"preserved",7999),[8000,10001,19999],[labels(n) for n in [8000,10001,19999]],LAB/"preserved"),
        ("original-A11",cp(A11,114000),[115200],[LAB/"archive-original-115200"],A11)]:
        archive_bytes=size(base)
        full_bytes=size(base)
        for end,delta in zip(ends,deltas):
            m=load(delta/"archive.json")
            archived=size(delta)
            full=size(cp(ref,end))
            full_bytes+=full;archive_bytes+=archived
            rows.append(dict(source=tag,iteration=end,base_allocated=size(base),full_allocated=full,delta_allocated=archived,
                        snap_delta_allocated=alloc(delta/"snapshot-payload.delta") if (delta/"snapshot-payload.delta").exists() else 0,
                        snapshot_kind=m["snapshot_kind"],full_snapshot_allocated=alloc(cp(ref,end)/"snapshots.sum"),
                        count=load(cp(ref,end)/"complete.json")["snapshot_count"],base_plus_all_deltas=archive_bytes,
                        base_plus_all_full=full_bytes))
    def last_json(label):
        return json.loads((LAB/(label+".log")).read_text(encoding="utf8").strip().splitlines()[-1])
    metrics={p.stem.removesuffix("-process"):load(p) for p in LAB.glob("*-process.json")}
    put(LAB/"results.json",{"rows":rows,"torch_or_gpu":False,"production_training_started":False,
        "original_markers_unchanged":True,"source_policy":last_json("source-policy-files"),
        "source_model":last_json("source-compare"),"short_model":last_json("compare-19999"),
        "trajectory":load(LAB/"trajectory-proof.json"),"tested_binary_sha256":sha(TRIAL),"processes":metrics,
        "allocated_unit":"Windows FileStandardInfo AllocationSize bytes, each base counted only once.",
        "deployed_window":"verify-v7-disk-run and train-v7-disk used on restored native image; archive-only startup, crash-safe rotation and no-full-image write not enabled in released UI."})

if __name__=="__main__":
    {"init":init,"pairs":paired_archives,"trajectory":trajectory,"source":old_source,"measure":measure}[sys.argv[1]]()
