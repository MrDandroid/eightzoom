"""Execute read-only policies and pure-native crosschecks on one fixed development set."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import psutil

from build import EXE
from protocol import BASE,HERE,SEEDS,check,prepare,publish,read,sha

ORIGINAL=HERE.parent/"generated/zoom8-mixed-judge-build-v2/release/mixed_holdout_judge.exe"


def run_one(exe,args,target):
    receipt=target.with_suffix(".receipt.json")
    ident=dict(executable_sha256=sha(exe),arguments=[str(x) for x in args])
    if target.exists():
        old=read(receipt)
        check(all(old[k]==v for k,v in ident.items()) and old["raw_sha256"]==sha(target),"old output not verified")
        return
    new=target.with_name(f"{target.name}.{os.getpid()}.{time.time_ns()}.partial")
    started=time.monotonic()
    peak=0
    with subprocess.Popen([exe,*map(str,args),new]) as process:
        monitor=psutil.Process(process.pid)
        try:
            while process.poll() is None:
                check(psutil.virtual_memory().available>=(4<<30) and shutil.disk_usage(target.parent).free>=(50<<30),
                      "resource reserve reached")
                try:
                    peak=max(peak,monitor.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
                try:
                    process.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    pass
            check(process.returncode==0,"native diagnostics aborted")
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait()
            raise
    publish(receipt,dict(**ident,raw_sha256=sha(new),elapsed_seconds=time.monotonic()-started,peak_observed_rss_bytes=peak))
    new.rename(target)


def run(out,score):
    f=prepare(out)
    path=out/"freeze.json"
    check(sha(ORIGINAL)==f["native_judge_sha256"],"pure Windows native judge differs")
    raw=out/"raw"
    official=raw/"official"
    official.mkdir(exist_ok=True,parents=True)
    publish(out/"execution.json",dict(freeze_sha256=sha(path),diagnosis_exe_sha256=sha(EXE),
            pure_judge_sha256=sha(ORIGINAL),driver_sha256=sha(HERE/"driver.rs"),runner_sha256=sha(HERE/"runner.py")))
    for s in SEEDS:
        for k in ("early","late"):
            a=f"{k}-{s}"
            print("Native comparator",a,flush=True)
            run_one(ORIGINAL,["eval",path,"dev",f["dev_deals"],a],official/(a+".jsonl"))
        print("45 development policies, seed",s,flush=True)
        run_one(EXE,[path,s],raw/f"seed-{s}.jsonl")
    if score:
        subprocess.run([sys.executable,HERE/"score.py",path,raw,out/"result.json"],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE)
    p.add_argument("--with-score",action="store_true")
    a=p.parse_args()
    run(a.out.resolve(),a.with_score)
