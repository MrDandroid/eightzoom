"""Validate real production parents, independent zero-step exports, and new child identities; never train."""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
PROTOCOL_HASH = "de95415bb94f7e22cd89643a33e4a7d1d7c2c874b85cc3a06c92af26def7b0e4"
ORIGIN = ROOT.parent / "v6-100m-to-150m-local-validation"
INPUT = ORIGIN / "evaluation/final/attempt-488df0457376/input.json"
BIN = ROOT / "bin/zoom8_mccfr.exe"
INPUT_FILES = {"checkpoint_sha256": "blueprint.bin", "snapshot_sha256": "snapshots.sum", "preflop_fill_sha256": "preflop-fill.bin"}
rowtype = np.dtype([("key", "<u8"), ("slot", "<u8"), ("actions", "u1"), ("pre", "u1")])

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load(path):
    return json.loads(Path(path).read_bytes())

def require(test, text):
    if not test:
        raise ValueError(text)

def atomic(path, data):
    staged = path.with_suffix(".writing")
    staged.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), "utf8")
    staged.replace(path)

def controls():
    require(psutil.virtual_memory().available >= 4 * 2**30 and shutil.disk_usage(ROOT).free >= 50 * 2**30, "local resource floor")

def native(args, log):
    controls()
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as dest:
        subprocess.run([str(BIN), *map(str, args)], cwd=ROOT, env=env, check=True, stdout=dest, stderr=subprocess.STDOUT)

def compare_tables(got, ref):
    def read(file):
        with file.open("rb") as f:
            magic,n,k=struct.unpack("<8sQQ", f.read(24))
        require(magic == b"PLBP4\0\0\0" and file.stat().st_size==24+n*18+4*k, "table dimensions")
        return (n,k),np.memmap(file,mode="r",dtype=rowtype,offset=24,shape=(n,)),np.memmap(file,mode="r",dtype="<i4",offset=24+n*18,shape=(k,))
    (n,k),ix,p=read(got)
    dims,source,q=read(ref)
    require(dims==(n,k) and np.array_equal(p,q), "independently emitted probability arena differs")
    perm=np.argsort(ix["key"]); orig_perm=np.argsort(source["key"])
    sorted_rows=ix[perm]
    require(np.all(sorted_rows["key"][1:]>sorted_rows["key"][:-1]) and np.array_equal(sorted_rows,source[orig_perm]), "index identity/slot/action mismatch")
    return {"unique_rows_checked":n,"int32_values_checked":k,"all_key_slot_shape_and_arena_equal":True,"index_rows_in_different_file_position":int(np.count_nonzero(ix["key"]!=source["key"]))}

def main(parents_only=False):
    require(sha(ROOT/"protocol.json")==PROTOCOL_HASH, "frozen protocol SHA")
    plan=load(ROOT/"protocol.json")
    rows=[r for r in load(INPUT)["models"] if r["stage"]==150_000_000]
    require([r["seed"] for r in rows]==plan["seed_order"], "official seeds or stage")
    receipts={}
    for r in rows:
        controls()
        s=r["seed"]; tag=str(s)
        parent=ORIGIN/"jobs"/f"seed-{s}"/"checkpoint-150000000"; ref=Path(r["path"])
        published=load(Path(str(ref)+".export.json"))
        marker=load(parent/"complete.json"); cfg=parent.parent/"config.json"
        require(sha(ref)==plan["parent_model_sha256"][tag]==published["policy_sha256"], "official average hash")
        require(marker["config_sha256"]==sha(cfg)==published["config_sha256"],"original config hash")
        conf=load(cfg)
        require((conf["seed"],conf["planned_iterations"],conf["threads"],conf["snapshot_every"],conf["schedule"]["avg_after"])==(s,100_000_000,20,1_736_000,6_944_000),"original training interval")
        require((marker["iteration"],marker["seed"],marker["snapshot_count"],marker["last_snapshot_iteration"])==(150_000_000,s,83,149_296_000),"original snapshot count")
        previous_manifest=parent.parent/"extension.json"
        manifest=load(previous_manifest)
        require(manifest=={"format":"zoom8-v6-horizon-extension-v1","seed":s,"from_iteration":100_000_000,
                "target_iteration":150_000_000,"config_sha256":sha(cfg),"parent_marker_sha256":sha(Path(load(ORIGIN/"preflight.json")["seeds"][tag]["parent_checkpoint"])/"complete.json")},"150M lineage")
        require(sha(previous_manifest)==marker["extension_sha256"]==published["extension_sha256"],"parent manifest hash")
        require(marker["full"] is False and marker["collisions"]==0,"parent trainer health")
        for key,name in INPUT_FILES.items():
            require(sha(parent/name)==marker[key]==published[key],f"{tag}: original {name} hash")
        with (parent/"snapshots.sum").open("rb") as f:
            fmt,ct=struct.unpack("<8sQ",f.read(16))
        require(fmt==b"PLSA1\0\0\0" and ct==83,"compact raw snapshot count")
        receipts[tag]={"parent_checkpoint":str(parent),"model_sha256":sha(ref),"config_sha256":sha(cfg),"original_snapshots":ct,
                       **{key:marker[key] for key in INPUT_FILES}}
        if parents_only:
            continue
        run=ROOT/"jobs"/f"seed-{s}"; child=run/"checkpoint-150000000"; checkpoint_marker_hash=sha(parent/"complete.json")
        run.parent.mkdir(exist_ok=True)
        logs=ROOT/"engineering"/"zero-checks"/tag
        if not run.exists():
            native(["prepare-extension",parent,run,300_000_000],logs/"prepare.log")
        require((run/"extension.json").is_file() and sha(run/"config.json")==marker["config_sha256"], "child config identity")
        expected_manifest = {"format":"zoom8-v6-chained-horizon-v2","seed":s,
            "from_iteration":150_000_000,"target_iteration":300_000_000,"config_sha256":sha(cfg),
            "parent_marker_sha256":checkpoint_marker_hash,"parent_extension_sha256":sha(previous_manifest)}
        require(load(run/"extension.json")==expected_manifest and sha(run/"parent-extension.json")==sha(previous_manifest),"chained extension provenance")
        require(sha(child/"complete.json")==checkpoint_marker_hash and all(sha(child/name)==marker[key] for key,name in INPUT_FILES.items()),"child must be complete parent copy")
        out=ROOT/"exports"/tag/"150000000"/"policy.bin"; out.parent.mkdir(parents=True,exist_ok=True)
        ordinary=logs/"independent-export.bin"
        if not ordinary.exists():
            native(["export-average",child,ordinary],logs/"ordinary.log")
        exact=compare_tables(ordinary,ref)
        if not out.exists():
            native(["verify-extension-zero",run,ref,out],logs/"verify-zero.log")
        require(sha(out)==sha(ref) and sha(parent/"complete.json")==checkpoint_marker_hash, "final zero-step SHA or parent marker mismatch")
        require(all(sha(parent/name)==marker[key] for key,name in INPUT_FILES.items()),"parent mutated")
        md=load(Path(str(out)+".export.json"))
        require(md["policy_sha256"]==sha(out) and md["seed"]==s and md["iteration"]==150_000_000, "zero-step sidecar")
        receipts[tag].update(matched_frozen_export=True,parent_extension_sha256=sha(previous_manifest),child_manifest_sha256=sha(run/"extension.json"), child_checkpoint=str(child),zero_step_export=str(out),independent_export=str(ordinary),
                             ordinary_export_sha256=sha(ordinary),original_index_order_export_sha256=sha(out),independent_check=exact)
    report={"ready":not parents_only,"protocol_sha256":PROTOCOL_HASH,"seeds":receipts,"recorded_utc":datetime.now(timezone.utc).isoformat()}
    if not parents_only:
        report["trainer_sha256"]=sha(BIN)
    target=ROOT/("engineering/parent-inputs.json" if parents_only else "preflight.json")
    target.parent.mkdir(parents=True,exist_ok=True)
    atomic(target,report)
    print(json.dumps({"ready":report["ready"],"verified_seeds":list(receipts),"receipt":str(target)},ensure_ascii=True))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--parents-only",action="store_true")
    main(parser.parse_args().parents_only)

