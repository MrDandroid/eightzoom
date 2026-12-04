"""Trace chronological switches on the archived deals with disk/RAM guard and input hashes."""
import sys
from pathlib import Path
from build import HERE, GENERATED, build

sys.path.insert(0,str(HERE.parent/"zoom8-mixed-holdout-v1"))
from protocol import read, sha, publish, check
from run import execute

BASE=GENERATED/HERE.name
OLD=GENERATED/"zoom8-fixed200-100m-validation-v1"
PROTOCOL=HERE/"protocol.json"
SEAL="e1f23b205dca4ad348ae3909bb94246342f9c8ab41e009a145fb80aec545bf6b"


def run():
    frozen=read(PROTOCOL)
    check(sha(PROTOCOL)==SEAL,"unexpected attribution protocol")
    evaluated=read(OLD/"judge-complete.json")
    check(evaluated["accepted"] and evaluated["protocol_sha256"]==frozen["source_protocol_sha256"],
          "archived run identity")
    exe=build()
    receipts={}
    for orientation,name in (("late_prefix","raw"),("early_prefix","raw-reverse")):
        out=BASE/name
        out.mkdir(parents=True,exist_ok=True)
        hashes={}
        for seed in frozen["training_seeds"]:
            specs=[]
            for stage in frozen["iterations"]:
                arm=f"compact-{stage}-{seed}"
                path=OLD/"specs"/(arm+".json")
                check(sha(path)==evaluated["arm_specs"][arm],"changed archived model specification")
                spec=read(path)
                check(all(sha(Path(spec["buckets"])/k)==v for k,v in spec["bucket_hashes"].items()),
                      "bucket hash mismatch")
                specs.append(path)
            label=f"seed-{seed}"
            receipt=execute(exe,[*specs,PROTOCOL,orientation],out/(label+".jsonl"))
            hashes[label]=receipt["raw_sha256"]
            print(orientation,seed,round(receipt["elapsed_seconds"],3),flush=True)
        receipts[name]=hashes
    publish(BASE/"judge-complete.json",dict(accepted=True,protocol_sha256=SEAL,exe_sha256=sha(exe),
        codes={p:sha(HERE/p) for p in ("hybrid.rs","run.py","build.py")},
        raw_sha256=receipts["raw"],reverse_raw_sha256=receipts["raw-reverse"]))


if __name__=="__main__":
    run()
