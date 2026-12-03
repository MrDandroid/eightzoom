"""Evaluate frozen checkpoints against rank/price only, under the existing resource guards."""
import argparse
from pathlib import Path
import sys
import time

from protocol import HERE, OUTPUT, external, publish, read, sha

SEALED = "d1a12cf759313f021c887e32993858c9e356ba8e2173d0b40814b8b7e78dd1c9"
EXE = OUTPUT.parent/(HERE.name+"-build")/"target/release/rank_loss.exe"
execute = external(HERE.parent/"zoom8-single-raise-budget-v1/run.py","arm_guard").execute


def finish(base):
    freeze = HERE/"freeze.json"
    if sha(freeze) != SEALED or read(base/"simulation.json")["freeze_sha256"] != SEALED:
        raise ValueError("wrong frozen run")
    raw = base/"raw"
    start = time.monotonic()
    cost1 = execute([sys.executable,HERE/"verify.py",freeze,raw,base/"verified.json"],base,"verify")
    cost2 = execute([sys.executable,HERE/"score.py",freeze,raw,base/"verified.json",base/"result.json"],base,"score")
    publish(base/"run.json",dict(freeze_sha256=SEALED,simulation_sha256=sha(base/"simulation.json"),
            verified_sha256=sha(base/"verified.json"),result_sha256=sha(base/"result.json"),
            total_seconds=read(base/"simulation.json")["seconds"]+time.monotonic()-start,
            verification=cost1,scoring=cost2))
    print("Verified and scored",base,flush=True)


def run(base):
    if base == OUTPUT.parent or not base.is_relative_to(OUTPUT.parent):
        raise ValueError("use a new directory under experiments/generated")
    freeze = HERE/"freeze.json"
    if sha(freeze) != SEALED:
        raise ValueError("frozen inputs changed")
    f = read(freeze)
    binary=sha(EXE)
    start=time.monotonic()
    base.mkdir(parents=True,exist_ok=False)
    raw=base/"raw"
    raw.mkdir()
    costs={}
    for m in f["models"]:
        if sha(m["manifest"]) != m["sha256"]:
            raise ValueError("checkpoint identity changed")
        key=f"seed-{m['seed']}-{m['stage']}"
        print("Started",key,flush=True)
        cmd=[EXE,m["manifest"],f["buckets"],f["replay_clusters"],f["replay_deck_seed"],raw/key,
             f["fresh_clusters"],f["fresh_deck_seed"]]
        costs[key]=execute(cmd,base,key)
        if not (raw/key/"integrity.json").is_file():
            raise ValueError("missing final model verification")
        print("Completed",key,flush=True)
    publish(base/"simulation.json",dict(freeze_sha256=SEALED,native_sha256=binary,costs=costs,
                                        seconds=time.monotonic()-start))
    finish(base)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    run(parser.parse_args().out.resolve())
