"""Run the frozen three-seed direct match with the previous evaluator's resource guards."""
import sys
from build import GEN, HERE, build

sys.path.insert(0,str(HERE.parent/"zoom8-mixed-holdout-v1"))
from protocol import check, publish, read, sha
from run import execute

FORMAL=HERE/"protocol.json"
SEAL="d7cb9c1b8bf0706b7168c8877e23fa78d5771cd23a45ab82c6ec995b12b49fbc"
BASE=GEN/HERE.name
OLD=GEN/"zoom8-fixed200-100m-validation-v1"


def run():
    prior=HERE.parent/OLD.name/"protocol.json"
    check(sha(FORMAL)==SEAL,"new protocol digest mismatch")
    f=read(FORMAL)
    check(sha(prior)==f["source_protocol_sha256"],"source profile changed")
    pinned=read(prior)["models"]
    binding=read(OLD/"judge-complete.json")
    check(binding["accepted"] and binding["protocol_sha256"]==sha(prior),"previous evaluation binding")
    exe=build()
    raw=BASE/"raw"
    raw.mkdir(exist_ok=True,parents=True)
    receipts={}
    for seed in f["training_seeds"]:
        specs=[]
        for stage in f["iterations"]:
            arm=f"compact-{stage}-{seed}"
            source=OLD/"specs"/(arm+".json")
            check(sha(source)==binding["arm_specs"][arm],"changed checkpoint specification")
            spec=read(source)
            check(pinned[arm]==sha(spec["model"])==spec["model_sha256"],"frozen model digest mismatch")
            from pathlib import Path
            check(all(sha(Path(spec["buckets"])/name)==h for name,h in spec["bucket_hashes"].items()),
                  "frozen card abstractions changed")
            specs.append(source)
        label=f"seed-{seed}"
        receipts[label]=execute(exe,[*specs,FORMAL],raw/(label+".jsonl"))
        print(label,receipts[label]["elapsed_seconds"],receipts[label]["raw_sha256"],flush=True)
    publish(BASE/"judge-complete.json",dict(accepted=True,protocol_sha256=SEAL,exe_sha256=sha(exe),
        raw_sha256={name:v["raw_sha256"] for name,v in receipts.items()},
        codes={name:sha(HERE/name) for name in ["build.py","match.rs","run.py"]},
        complete_hands=len(receipts)*32*f["evaluation"]["clusters"]))


if __name__=="__main__":
    run()
