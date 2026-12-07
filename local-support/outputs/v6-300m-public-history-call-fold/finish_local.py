"""One-shot completion of the user's existing training and conditional offline experiment."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from decision import CAMPAIGN, CONDITIONAL_PROTOCOL, ROOT, evaluate, load, sha, write_models

GIB = 2**30
DRIVER = ROOT / "driver/v6_history_probe.exe"
SCORER = ROOT / "analysis/score.py"
INPUT = ROOT / "input.json"
PROTOCOL = ROOT / "protocol.json"
THREADS = 16

def new_json(path, content):
    with path.open("x", encoding="utf8") as stream:
        json.dump(content, stream, indent=2)

def guard():
    if psutil.virtual_memory().available < 4 * GIB or shutil.disk_usage(ROOT).free < 50 * GIB:
        raise RuntimeError("resource protection threshold reached")

def checked(label, cmd):
    logdir = ROOT / "logs"
    logdir.mkdir(exist_ok=True)
    start=time.monotonic()
    log=logdir / (label+"-"+str(time.time_ns())+".log")
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONUTF8="1")
    guard()
    with log.open("xb") as stream, subprocess.Popen([str(x) for x in cmd],stdout=stream,stderr=subprocess.STDOUT,
           env=env,cwd=ROOT,creationflags=subprocess.CREATE_NO_WINDOW) as child:
        try:
            while child.poll() is None:
                guard()
                time.sleep(.8)
        finally:
            if child.poll() is None:
                for p in psutil.Process(child.pid).children(recursive=True):
                    try:p.kill()
                    except psutil.NoSuchProcess:pass
                child.kill()
                child.wait()
        if child.returncode:
            raise RuntimeError(f"{label} failed: {log}")
    print(label, round(time.monotonic()-start,2),"s",flush=True)

def simulate(stage, mode, block):
    out=ROOT / stage
    if (out/"run.json").is_file():
        r=load(out/"run.json")
        verify_run(out, r, mode, block)
        return
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise RuntimeError(f"partial {stage} needs integrity review")
    cmd=[DRIVER,mode,INPUT,block["clusters"],block["deck_seed"],out,THREADS]
    if mode=="replay": cmd.append(ROOT/"fit/rules.tsv")
    checked(stage,cmd)
    verify_run(out, load(out/"run.json"), mode, block)

def verify_run(out, receipt, mode, block):
    assert receipt["mode"]==mode and receipt["inputs"]==load(INPUT)
    assert receipt["deck_seed"]==block["deck_seed"] and receipt["clusters"]==block["clusters"]
    assert receipt["data_sha256"]==sha(out/"data.bin")
    assert receipt["histories_sha256"]==sha(out/"histories.bin")
    assert receipt["illegal_actions"]==0 and receipt["settlement_errors"]==0
    if mode=="replay":
        assert receipt["rules_sha256"]==sha(ROOT/"fit/rules.tsv")

def lock_fit():
    files=[PROTOCOL,INPUT,DRIVER,SCORER,ROOT/"development/data.bin",ROOT/"development/histories.bin",
           ROOT/"development/run.json"]
    files.extend(p for p in (ROOT/"fit").rglob("*") if p.is_file())
    assert (ROOT/"fit/rules.tsv") in files
    result={f.relative_to(ROOT).as_posix():sha(f) for f in files}
    lock=ROOT/"holdout-lock.json"
    if lock.exists():
        assert result==load(lock)
    else:
        assert not any((ROOT/f).exists() for f in ["holdout","replay","results"])
        new_json(lock,result)

def perform():
    gate=evaluate()
    if gate["state"]=="waiting_for_frozen_final":
        raise RuntimeError("Cannot run; training and final validation not complete")
    checked("baseline-verification",[sys.executable, ROOT/"qa/check_baseline.py","--published"])
    if not (ROOT/"original-decision.json").exists():
        new_json(ROOT/"original-decision.json",gate)
    else:
        assert gate==load(ROOT/"original-decision.json")
    if gate["state"]=="clear_gain_skip_history":
        print("Final published, clear learning gain. History diagnostic skipped.",flush=True)
        return
    write_models(INPUT)
    plan=load(PROTOCOL)
    assert sha(PROTOCOL)==CONDITIONAL_PROTOCOL
    if not DRIVER.exists() or not SCORER.exists():
        raise RuntimeError("Diagnostic implementation not yet built")
    simulate("fixture","nodes",plan["fixture"])
    simulate("development","nodes",plan["development"])
    if not (ROOT/"fit/fit.json").exists():
        checked("fit",[sys.executable,SCORER,"fit","--nodes",ROOT/"development/data.bin","--out",ROOT/"fit"])
    lock_fit()
    simulate("holdout","nodes",plan["holdout"])
    simulate("replay","replay",plan["holdout"])
    lock_fit()
    if not (ROOT/"results/results.json").exists():
        checked("score",[sys.executable,SCORER,"score","--nodes",ROOT/"holdout/data.bin","--replay",ROOT/"replay/data.bin",
                         "--fit",ROOT/"fit","--out",ROOT/"results"])
    assert (ROOT/"results/results.json").is_file()
    checked("history-independent-verification",[sys.executable,ROOT/"qa/check_history_replay.py",
            ROOT/"replay/data.bin",ROOT/"results/results.json"])

def wait_for_campaign():
    last=None
    status_path=CAMPAIGN/"window/runtime/status.json"
    while evaluate()["state"]=="waiting_for_frozen_final":
        try:
            data=load(status_path)
        except (PermissionError,FileNotFoundError,json.JSONDecodeError):
            time.sleep(1)
            continue
        state=data.get("state")
        snap=(data.get("seed"),data.get("completed_seeds"),data.get("phase"),state)
        if snap!=last:
            print(time.strftime("%F %T"),snap, data.get("message"),flush=True)
            last=snap
        if state in ("error","stopped"):
            raise RuntimeError("Original job stopped: "+str(data.get("message")))
        if state=="complete" and not (CAMPAIGN/"evaluation/final/verdict.json").exists():
            raise RuntimeError("Complete UI without final report")
        pid=data.get("pid")
        if state in ("training","saving") and pid and not psutil.pid_exists(pid):
            raise RuntimeError("Original controller is no longer running")
        time.sleep(12)
    print("original formal result available",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("wait","run","complete","status"))
    options=parser.parse_args()
    if options.mode=="wait":wait_for_campaign()
    elif options.mode=="run":perform()
    elif options.mode=="complete":
        wait_for_campaign()
        perform()
    else:print(json.dumps(evaluate()))
