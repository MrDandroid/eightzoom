"""Small seed-719 release proof for moving and resuming a mixed checkpoint."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def available_ram():
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length",ctypes.c_ulong),("load",ctypes.c_ulong),
                        *[(x,ctypes.c_ulonglong) for x in
                          ["total","available","page_total","page_free","vtotal","vfree","extended"]]]
        data = Memory()
        data.length = ctypes.sizeof(data)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            raise OSError("GlobalMemoryStatusEx failed")
        return data.available
    fields = dict(line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(fields["MemAvailable"].split()[0])*1024


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def run(exe, buckets, dest,variant):
    dest.mkdir(parents=True,exist_ok=False)
    logs = {}
    config = dest/"config.json"
    marker = dest/"pause-before-next-batch"
    env = {k:v for k,v in os.environ.items() if not k.startswith("ZOOM8_")}
    env["ZOOM8_BUCKETS"] = str(buckets)
    env["RAYON_NUM_THREADS"] = "1"
    started = time.monotonic()

    def invoke(label,args,stop_at=None):
        assert available_ram()>=4*2**30 and shutil.disk_usage(dest).free>=50*2**30
        local_env=dict(env)
        if stop_at is not None:
            local_env["ZOOM8_STOP_FILE"]=str(marker)
        path = dest/f"{label}.log"
        with path.open("x",encoding="utf8") as log, subprocess.Popen(
                [str(exe),*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,encoding="utf8",env=local_env) as child:
            last=None
            for line in child.stdout:
                log.write(line)
                if available_ram()<4*2**30 or shutil.disk_usage(dest).free<50*2**30:
                    child.kill()
                    raise RuntimeError("resource floor reached during fixture")
                if line.startswith("{"):
                    last=json.loads(line)
                    if stop_at is not None and last.get("iteration",0)>=stop_at and not marker.exists():
                        marker.touch(exist_ok=False)
            if child.wait()!=0:
                raise ValueError(f"{label} failed, inspect {path}")
        logs[label]=sha(path)
        return last

    cap=invoke("capabilities",["capabilities"])
    assert cap["mixed_depth_format"]=="zoom8-mixed-depth-v1"
    horizon=256
    seed={1:719,2:720,3:721,4:722}[variant]
    profile={1:"zoom8-mixed-depth-v1",2:"zoom8-mixed-depth-v2",3:"zoom8-fixed-200bb-compact-v2",
             4:"zoom8-mixed-depth-v3"}[variant]
    if variant in (2,4):
        assert profile in cap["mixed_depth_formats"]
    if variant==3:
        assert profile in cap["fixed_depth_formats"]
    cmd={1:"init-mixed",2:"init-mixed-v2",3:"init-fixed200-v2",4:"init-mixed-v3"}[variant]
    invoke("init",[cmd,config,buckets,seed,horizon,1,0.08])
    if variant==3:
        assert read(config)["game"]["stacks"]==[40000]*8
    full=dest/"continuous"
    partial=dest/"stopped"
    moved=dest/"copied-and-resumed"
    a=invoke("continuous",["train",config,full,horizon,180])
    assert (a["finished_at"],a["reason"])==(horizon,"target")
    b=invoke("interrupt",["train",config,partial,horizon,180],stop_at=64)
    boundary=b["finished_at"]
    assert 64<=boundary<horizon and b["reason"]=="stop_file",b
    moved.mkdir()
    shutil.copy2(partial/"config.json",moved/"config.json")
    p=f"checkpoint-{boundary}"
    shutil.copytree(partial/p,moved/p)
    orphan=moved/f"checkpoint-{horizon}"
    orphan.mkdir()
    (orphan/"blueprint.bin").write_bytes(b"fixture: simulated interrupted checkpoint; no marker")
    c=invoke("resume",["train",config,moved,horizon,180])
    assert (c["finished_at"],c["reason"])==(horizon,"target")
    assert any(moved.glob(f"abandoned-{horizon}-*"))
    check=f"checkpoint-{horizon}"
    full_marker=read(full/check/"complete.json")
    moved_marker=read(moved/check/"complete.json")
    assert full_marker["last_layout_ticks"]==moved_marker["last_layout_ticks"]
    assert full_marker["next_layout_ticks"]==moved_marker["next_layout_ticks"]
    if variant==3:
        for run_dir in (full,moved,partial):
            for proof in run_dir.glob("checkpoint-*/complete.json"):
                m=read(proof)
                assert m["last_layout_ticks"]==m["next_layout_ticks"]==[40000]*8
                assert m["mixed_depth"]["sampler"]=="fixed-200bb-eight-seats-v1"
    for f in ["blueprint.bin","snapshots.sum"]:
        assert sha(full/check/f)==sha(moved/check/f), f
    for name,src in [("full",full),("resumed",moved)]:
        invoke(name+"-export",["export-average",src,dest/(name+".bin")])
    meta=read(dest/"resumed.bin.export.json")
    assert meta["mixed_depth"]["rake_cap_bb"]==10 and meta["seed"]==seed and meta["rules"]==profile
    assert sha(dest/"full.bin")==sha(dest/"resumed.bin")==meta["policy_sha256"]
    assert meta["mode"]=="average_or_uniform"
    assert full_marker["config_sha256"]==moved_marker["config_sha256"]==sha(moved/"config.json")
    counts={"preflop":meta["counts_by_street"]["preflop"],"postflop":meta["postflop_unknown_street"]}
    for part in counts.values():
        assert part["average_nonempty"]>0
        assert part["current_positive_fallback"]==0
    receipt=dict(seed=seed,profile=profile,threads=1,iterations=horizon,stopped_at=boundary,reason=b["reason"],
                 interrupted_generation_ignored=True,raw_sha256=sha(full/check/"blueprint.bin"),
                 average_sums_sha256=sha(full/check/"snapshots.sum"),policy_sha256=meta["policy_sha256"],
                 config_sha256=meta["config_sha256"],buckets=meta["bucket_hashes"],native_sha256=sha(exe),
                 snapshot_count=full_marker["snapshot_count"], export=counts,
                 last_layout_ticks=full_marker["last_layout_ticks"],next_layout_ticks=full_marker["next_layout_ticks"],
                 matched_continuous_and_resumed=["raw","sums","policy"],seconds=time.monotonic()-started,
                 collisions=full_marker["collisions"],logs=logs)
    with (dest/"receipt.json").open("x") as f:
        json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["exe","buckets","new_output"]:
        parser.add_argument(name,type=Path)
    parser.add_argument("--variant",type=int,choices=[1,2,3,4],default=1)
    args=parser.parse_args()
    run(args.exe.resolve(),args.buckets.resolve(),args.new_output.resolve(),args.variant)
