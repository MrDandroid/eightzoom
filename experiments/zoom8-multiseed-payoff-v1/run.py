"""Execute six read-only model evaluations sequentially and validate the old parity prefix."""
import argparse
from pathlib import Path
import sys
import time

from protocol import HERE, OUTPUT, external, publish, read, sha

SEALED = "fffcac8e4fe4863139c9463936bd363689bdf8c62fca7130528321a5b77612d8"
EXE = OUTPUT.parent/(HERE.name+"-build")/"target/release/multiseed_eval.exe"
# Same host RAM/disk checks and Windows peak RSS sampling used in the previous experiment.
execute = external(HERE.parent/"zoom8-single-raise-budget-v1/run.py","single_raise_guard").execute


def parity(path, reference, n):
    import json
    def prefix(file):
        out = {}
        with Path(file).open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                if row["type"] == "cluster" and row["cluster"] < n:
                    key = (row["arm"],row["field"],row["cluster"])
                    if key in out:
                        raise ValueError("duplicate historic rotation")
                    out[key] = (row["returns_ticks"],row["rake_ticks"])
        return out
    native = prefix(path)
    if not native or native != prefix(reference):
        raise ValueError(f"historic per-hand return/rake mismatch: {path}")


def run(base):
    if not base.is_relative_to(OUTPUT.parent) or base == OUTPUT.parent:
        raise ValueError("use a new subdirectory under experiments/generated")
    freeze = HERE/"freeze.json"
    if sha(freeze) != SEALED:
        raise ValueError("frozen protocol changed")
    f = read(freeze)
    raw = base/"raw"
    base.mkdir(exist_ok=False, parents=True)
    raw.mkdir()
    t = time.monotonic()
    resources = {}
    if sha(f["control_exe"]) != f["control_sha256"] or read(f["control_config"]) != f["config"]:
        raise ValueError("control inputs changed")
    cmd = [f["control_exe"], f["control_config"], f["buckets"]]
    for label,n,deck in [("controls-parity",f["golden_clusters"],f["golden_deck_seed"]),
                         ("controls", f["clusters"], f["deck_seed"])]:
        output = raw/(label+".jsonl")
        resources[label] = execute([*cmd,n,deck,output],base,label)
        if label == "controls-parity":
            parity(output, f["golden_controls_file"], n)
    binary_sha = sha(EXE)
    for m in f["models"]:
        name = f"seed-{m['seed']}-{m['stage']}"
        if sha(m["manifest"]) != m["sha256"]:
            raise ValueError("model manifest changed")
        print("Started", name, flush=True)
        resources[name] = execute([EXE,m["manifest"],f["buckets"],f["clusters"],f["deck_seed"],raw/name],base,name)
        parity(raw/name/"parity.jsonl", m["golden_file"], f["golden_clusters"])
        print("Finished",name,"with parity", flush=True)
    publish(base/"simulation.json", dict(freeze_sha256=SEALED, native_sha256=binary_sha, costs=resources,
                                        seconds=time.monotonic()-t, control_sha256=f["control_sha256"]))
    r_verify = execute([sys.executable, HERE/"verify.py",freeze,raw,base/"verified.json"],base,"verify")
    r_score = execute([sys.executable, HERE/"score.py",freeze,raw,base/"verified.json",base/"result.json"],base,"score")
    publish(base/"run.json", dict(wall_seconds=time.monotonic()-t, freeze_sha256=SEALED,
                simulation_sha256=sha(base/"simulation.json"),verified_sha256=sha(base/"verified.json"),
                result_sha256=sha(base/"result.json"),verification=r_verify,scoring=r_score))
    print("Verified and scored",base, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    run(parser.parse_args().out.resolve())
