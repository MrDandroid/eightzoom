"""Standalone one-thread QA fixture only. No production seed or production run is opened."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "v6-100m-to-150m-local-validation/engineering/native-extension-fixture/single"
BIN = ROOT / "bin/zoom8_mccfr.exe"

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def evidence(path):
    with (path/"blueprint.bin").open("rb") as stream:
        magic, n, k = struct.unpack("<8sQQ", stream.read(24))
        assert magic == b"PLBP4\x00\x00\x00"
        entries = sorted(struct.iter_unpack("<QQBB",stream.read(18*n)))
        arena = stream.read()
        assert len(arena) == k*4
    return entries, arena, sha(path/"snapshots.sum"), sha(path/"preflop-fill.bin")

def main():
    target = ROOT / "engineering/chain-qa"
    target.mkdir(exist_ok=True)
    config = json.loads((BASE/"config.json").read_bytes())
    assert (config["seed"], config["threads"], config["planned_iterations"]) == (6719,1,1000)
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    env["ZOOM8_BUCKETS"]=config["buckets"]
    def run(k, *args, failure=None):
        p = subprocess.run([BIN, *map(str,args)], cwd=target, env=env, capture_output=True, timeout=90)
        data = p.stdout+p.stderr
        (target/(k+".log")).write_bytes(data)
        if failure is None:
            assert p.returncode==0,(k,data)
        else:
            assert p.returncode and failure.encode() in data,(k,data)
    with tempfile.TemporaryDirectory(dir=target) as t:
        a, b = Path(t)/"uninterrupted", Path(t)/"split"
        ck=BASE/"checkpoint-1500"
        run("reject_intermediate", "prepare-extension",BASE/"checkpoint-1400",a,2400,failure="assertion")
        for j, dest in enumerate([a,b]):
            run(f"prepare{j}", "prepare-extension",ck,dest,2400)
            assert sha(dest/"parent-extension.json") == sha(BASE/"extension.json")
        run("reject_overrun", "train-extension",a,2401,60,failure="requested target exceeds")
        parent = b/"checkpoint-1500/complete.json"
        correct = parent.read_bytes()
        parent.write_bytes(correct+b" ")
        run("reject_swapped_head","train-extension",b,1600,60,failure="initial checkpoint differs from parent")
        parent.write_bytes(correct)
        previous=b/"parent-extension.json"
        correct=previous.read_bytes()
        previous.write_bytes(correct+b" ")
        run("reject_modified_archive","train-extension",b,1600,60,failure="assertion")
        previous.write_bytes(correct)
        run("advance_a","train-extension",a,2400,60)
        run("advance_b_first","train-extension",b,1800,60)
        run("advance_b_second","train-extension",b,2400,60)
        for d in [a,b]:
            m=json.loads((d/"checkpoint-2400/complete.json").read_bytes())
            assert m["iteration"]==2400 and m["last_snapshot_iteration"]==2400
            assert m["extension_sha256"]==sha(d/"extension.json")
            assert not m["full"] and m["collisions"]==0
        assert evidence(a/"checkpoint-2400")==evidence(b/"checkpoint-2400")
    report={"fixture_seed":6719, "parent_iteration":1500,"target":2400,"reopen":1800,
         "forged_head_or_archive_and_overrun_and_nonfinal_parent_rejected":True,
         "full_and_reopened_raw_regrets_snapshot_sums_fill_identical":True,
         "trainer_sha256":sha(BIN)}
    (target/"result.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))

if __name__ == "__main__":
    main()
