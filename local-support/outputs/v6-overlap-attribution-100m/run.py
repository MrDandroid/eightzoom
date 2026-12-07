"""Read-only evaluation of frozen models. No train entry point is called."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import psutil

OUT=Path(__file__).resolve().parent
BUNDLE=Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
PREV=OUT.parent/"v6-seeds-22-33-100m"
sys.path.insert(0,str(PREV/"evaluation"))
import evaluate_seeds as frozen

def filehash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def write(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")

def guarded(argv,cwd):
    if psutil.virtual_memory().available < 5*2**30 or shutil.disk_usage(OUT).free < 53*2**30:
        raise RuntimeError("insufficient resources")
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    with subprocess.Popen(list(map(str,argv)),env=env,cwd=cwd, stdout=subprocess.DEVNULL,
                          creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            while True:
                try:
                    rc=proc.wait(timeout=.8)
                    if rc: raise RuntimeError(f"{argv[0]} exit code {rc}")
                    break
                except subprocess.TimeoutExpired:
                    if psutil.virtual_memory().available < 4*2**30 or shutil.disk_usage(OUT).free < 50*2**30:
                        raise RuntimeError("resource floor reached")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

def recent_export(root, seed, config):
    it=98952000
    ck=root/"checkpoints"/f"checkpoint-{it}"
    marker=read(ck/"complete.json")
    assert marker["seed"]==seed and marker["iteration"]==it and marker["config_sha256"]==filehash(config)
    output=OUT/"recent-models"/str(seed)/"policy.bin"
    output.parent.mkdir(parents=True,exist_ok=True)
    if not output.exists():
        guarded([BUNDLE/"bin/zoom8_mccfr.exe","export-average",ck,output],BUNDLE)
    meta=read(Path(str(output)+".export.json"))
    assert meta["mode"]=="average_or_uniform" and meta["iteration"]==it and meta["seed"]==seed
    for name,key in (("snapshots.sum","snapshot_sha256"),("preflop-fill.bin","preflop_fill_sha256"),("blueprint.bin","checkpoint_sha256")):
        assert filehash(ck/name)==marker[key]==meta[key]
    assert filehash(output)==meta["policy_sha256"] and marker["config_sha256"]==meta["config_sha256"]
    return output

def run(seed,block,plan,refplan):
    config, exports, identities=frozen.verify_seed(PREV/"training",seed,refplan)
    setup=read(config)
    assert setup["seed"]==seed and setup["planned_iterations"]==100000000
    new=exports[1]
    early=recent_export(config.parent,seed,config) if block=="recent" else exports[0]
    folder=OUT/block
    folder.mkdir(exist_ok=True)
    group=plan["prior"] if block=="qa" else plan["fresh"]
    exe=OUT/"driver/overlap_eval.exe"
    assert filehash(exe)==plan["driver"]
    dest=folder/f"seed-{seed}.jsonl.gz"
    if dest.exists():
        raise RuntimeError(f"already evaluated: {dest}")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        ledger=Path(temp)/"data.jsonl"
        start=time.monotonic()
        argv=[exe,config,BUNDLE/"buckets",group["clusters"],group["deck_seed"],ledger,early,new]
        guarded(argv,BUNDLE)
        elapsed=time.monotonic()-start
        rawsha=filehash(ledger)
        archive=Path(temp)/"data.gz"
        with ledger.open("rb") as inp,archive.open("wb") as dst,gzip.GzipFile(filename="",fileobj=dst,mode="wb",compresslevel=1,mtime=0) as zipped:
            shutil.copyfileobj(inp,zipped,2**20)
        os.replace(archive,dest)
        write(folder/f"seed-{seed}-run.json",dict(seed=seed,block=block,
            clusters=group["clusters"],deck_seed=group["deck_seed"],seconds=round(elapsed,2),
            models=list(map(str,[early,new])),hashes=list(map(filehash,[early,new])),diagnostic_exe=filehash(exe),
            raw_sha256=rawsha,compressed_sha256=filehash(dest),bytes=dest.stat().st_size))
        print(block,seed,"complete",round(elapsed,2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("block",choices=["qa","historical","recent"])
    a=p.parse_args()
    plan=read(OUT/"protocol.json")
    assert filehash(OUT/"protocol.json")=="1b8f3c9a61eb34f99e5f45bf4ff3967001752ed67fe26f2e2487836ebdf4ac7e"
    other,_=frozen.frozen_code()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda seed:run(seed,a.block,plan,other),plan["seeds"]))
    group=plan["prior"] if a.block=="qa" else plan["fresh"]
    folder=OUT/a.block
    cmd=[sys.executable,'-X','utf8',OUT/"scoring.py"]
    for seed in plan["seeds"]:
        cmd.extend([f"--seed{seed}",folder/f"seed-{seed}.jsonl.gz"])
    cmd.extend(["--deck-seed",str(group["deck_seed"]),"--clusters",str(group["clusters"]),"--output",folder/"score.json"])
    if a.block=="qa": cmd.append("--archive-prefix")
    if a.block=="recent": cmd.extend(["--early-iteration","98952000"])
    subprocess.run(list(map(str,cmd)),check=True)
