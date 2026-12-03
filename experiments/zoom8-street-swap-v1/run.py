"""Run the preregistered diagnostic or its conditional one-candidate confirmation."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from protocol import GENERATED, HERE, OUTPUT, PREVIOUS, ROOT, publish, read, sha

SEALED = "44d876e3e71df9dde7e10eff0216486850c97ff893d9cd392f9ad78817897e33"
EXE = GENERATED/"zoom8-street-swap-v1-build/target/release/street_swap.exe"
GIB = 2**30


def run_guarded(command, directory, label):
    start = time.monotonic()
    lowest = psutil.virtual_memory().available
    peak = 0

    def check_resources():
        if min(lowest, psutil.virtual_memory().available) < 4*GIB or shutil.disk_usage(directory).free < 50*GIB:
            raise RuntimeError("system RAM or disk safety floor")

    check_resources()
    with (directory/(label+".log")).open("xb") as log, subprocess.Popen(
            [str(x) for x in command], stdout=log, stderr=subprocess.STDOUT) as proc:
        watcher = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                lowest = min(lowest,psutil.virtual_memory().available)
                check_resources()
                try:
                    peak = max(peak, watcher.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"{label} exited {proc.returncode}; see {log.name}")
    return dict(wall_seconds=time.monotonic()-start, min_available_bytes=lowest, peak_rss_bytes=peak,
                exe_sha256=sha(command[0]), command=[str(x) for x in command])


def execute(phase, base):
    f = read(HERE/"freeze.json")
    if sha(HERE/"freeze.json") != SEALED or not base.is_relative_to(GENERATED) or base==GENERATED:
        raise ValueError("unexpected protocol or scratch root")
    base.mkdir(parents=True,exist_ok=True)
    for row in f["models"].values():
        if sha(row["manifest"]) != row["sha256"]:
            raise ValueError("changed parent model")
    confirmation = phase == "confirmation"
    winner = None
    if confirmation:
        diagnostic = read(base/"diagnostic/result.json")
        winner = diagnostic["selected_for_confirmation"]
        if winner not in ("late_pre","late_post"):
            raise ValueError("no hybrid qualifies for the new-deal confirmation")
    folder = base/phase
    folder.mkdir(exist_ok=False)
    raw = folder/"raw"
    schedule = f["confirmation"] if confirmation else f
    count, deck = schedule["clusters"], schedule["deck_seed"]
    cmd = [EXE, f["models"]["early"]["manifest"], f["models"]["late"]["manifest"], f["buckets"],
           count, deck, raw]
    if confirmation:
        cmd.append(winner)
    meta = run_guarded(cmd, folder, "simulation")
    labels = ["early","late",winner] if confirmation else ["early","late_pre","late_post","late"]
    meta["output_sha256"] = {label:sha(raw/(label+".jsonl")) for label in labels}
    publish(folder/"simulation.json",meta)

    controls = Path(f["previous_data"]["controls"]["file"])
    if confirmation:
        prior = read(PREVIOUS/"freeze.json")
        ctrl = Path(prior["control_exe"])
        config = ctrl.parent.parent/"eval-config.json"
        if sha(ctrl)!=prior["executable_hashes"][str(ctrl)] or read(config)!=f["config"]:
            raise ValueError("unrecognized control or game")
        controls=raw/"controls.jsonl"
        cmd = [ctrl,config,f["buckets"],count,deck,controls]
        receipt=run_guarded(cmd,folder,"control")
        receipt["raw_sha256"]=sha(controls)
        publish(folder/"control.json",receipt)
    elif sha(controls)!=f["previous_data"]["controls"]["sha256"]:
        raise ValueError("previous controls changed")

    mode = ["--confirmation",winner] if confirmation else []
    scoring_args = [*mode]
    if confirmation:
        scoring_args += ["--controls",str(controls),"--diagnostic-result",str(base/"diagnostic/result.json")]
    for script, output, options in (("verify.py","verified.json",mode),
                                    ("score.py","result.json",scoring_args)):
        subprocess.run([sys.executable,str(HERE/script),str(HERE/"freeze.json"),str(raw),
                        str(folder/output),*options],check=True)
    print("Completed",phase,"in",folder,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["diagnostic","confirmation"])
    parser.add_argument("--out",type=Path,default=Path(os.environ.get("EIGHTZOOM_SWAP_OUTPUT",OUTPUT)))
    args=parser.parse_args()
    execute(args.phase,args.out.resolve())
