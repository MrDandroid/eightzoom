"""Reopen a copied instantaneous-policy bank from a new directory and replay engineering deals."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import time


def check(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def relative_file(root,name):
    win=PureWindowsPath(name)
    check(bool(name) and str(win)!="." and not win.root and not win.drive and ".." not in win.parts,"bank path escapes root")
    root=root.resolve()
    path=(root/name).resolve()
    check(path.is_relative_to(root) and path.is_file(),"missing or external component")
    return path


def prefix(a,b):
    check(all(a[x]==b[x] for x in ("seed","planned_iterations","config_sha256")) and len(a["components"])==16
          and len(b["components"])==64 and a["components"]==b["components"][:16],"different training lineage or bank prefix")


def verify_bank(path):
    root=path.parent
    m=read(path)
    check((m["format"],m["profile"],m["selection"])==
          ("zoom8-instantaneous-bank-v1","zoom8-mixed-depth-v2","uniform-per-seat-per-hand"),"unexpected bank semantics")
    cfg=relative_file(root,m["config"])
    check(sha(cfg)==m["config_sha256"],"setup hash")
    cfg=read(cfg)
    check(cfg["game"]==m["game"] and cfg["sizing"]==m["sizing"] and cfg["seed"]==m["seed"]
          and cfg["planned_iterations"]==m["planned_iterations"] and cfg["bucket_hashes"]==m["bucket_hashes"],
          "checkpoint configuration mismatch")
    stride=m["planned_iterations"]//64
    check(m["planned_iterations"]==64*stride and cfg["snapshot_every"]==stride
          and len(m["components"])*stride==m["iteration"],"unstable checkpoint cadence")
    total=0
    for index,c in enumerate(m["components"],1):
        file=relative_file(root,c["path"])
        marker=relative_file(root,c["marker"])
        st=read(marker)
        check(sha(file)==c["sha256"]==st["checkpoint_sha256"] and sha(marker)==c["marker_sha256"],
              "copied checkpoint or marker digest differs")
        check(st["seed"]==m["seed"] and st["config_sha256"]==m["config_sha256"] and
              st["rules"]==m["profile"] and st["iteration"]==c["iteration"]==index*stride
              and st["snapshot_count"]==index and st["last_snapshot_iteration"]==index*stride and
              st["collisions"]==0 and not st["full"],"incomplete or misplaced checkpoint")
        with file.open("rb") as f:
            magic, rows, slots=struct.unpack("<8sQQ",f.read(24))
        check(magic==b"PLBP4\0\0\0" and rows==st["infosets"]==c["rows"] and slots==st["slots"]==c["slots"]
              and file.stat().st_size==24+18*rows+4*slots,"malformed component arena")
        total+=file.stat().st_size
    return total


def monitored_run(args,cwd,env):
    import psutil
    start=time.perf_counter()
    peak=0
    floor=psutil.virtual_memory().available
    with subprocess.Popen(args,cwd=cwd,env=env,stdout=subprocess.DEVNULL) as process:
        proc=psutil.Process(process.pid)
        while process.poll() is None:
            try:
                peak=max(peak,proc.memory_info().rss)
            except psutil.NoSuchProcess:
                pass
            floor=min(floor,psutil.virtual_memory().available)
            if floor<=4*1024**3 or shutil.disk_usage(cwd).free<=50*1024**3:
                process.kill()
                raise RuntimeError("resource protection threshold in relocated engineering run")
            time.sleep(.02)
        check(process.returncode==0,"native relocated evaluation failed")
    return dict(seconds=time.perf_counter()-start,peak_rss_observed=peak,min_available_observed=floor)


def run(directory,native,output):
    if output.exists():
        raise FileExistsError(output)
    f=read(directory/"freeze.json")
    check(f["seeds"]==[719] and f["dev_deals"]==16,"use only the isolated engineering fixture")
    with TemporaryDirectory(dir=output.parent,prefix="moved real bank ") as tmp:
        moved=Path(tmp)
        rules=dict(f)
        job=moved/"seed 719"
        early=Path(f["models"]["bank-early-719"]["file"])
        late=Path(f["models"]["bank-late-719"]["file"])
        check(late.parent.resolve()==early.parent.resolve(),"different engineering origins")
        shutil.copytree(early.parent,job)
        src_buckets=Path(f["buckets"])
        buckets=moved/"tables"
        buckets.mkdir()
        for name,digest in f["bucket_hashes"].items():
            src=relative_file(src_buckets,name)
            shutil.copyfile(src,buckets/name)
            check(sha(buckets/name)==digest,"moved bucket digest")
        rules["buckets"]=str(buckets)
        exe=moved/"mixed_bank_judge.exe"
        shutil.copyfile(native,exe)
        models={}
        for arm,data in f["models"].items():
            dest=job/Path(data["file"]).name
            check(sha(dest)==data["sha256"],"moved model hash")
            models[arm]=dict(data,file=str(dest))
        rules["models"]=models
        stage_files=[Path(models[f"bank-{s}-719"]["file"]) for s in ("early","late")]
        prefix(*(read(p) for p in stage_files))
        sizes=[verify_bank(path) for path in stage_files]
        shutil.copyfile(directory/"dev.json",moved/"dev.json")
        freeze=moved/"freeze.json"
        freeze.write_text(json.dumps(rules),encoding="utf-8")
        by_arm={}
        env={k:v for k,v in os.environ.items() if not k.startswith("ZOOM8_") and k!="PYTHONPATH"}
        env["PATH"]=os.pathsep.join(v for v in env.get("PATH","").split(os.pathsep)
                                   if Path(v).drive.lower()!=directory.resolve().drive.lower())
        for stage in ("early","late"):
            arm=f"bank-{stage}-719"
            old=directory/"dev"/(arm+".jsonl")
            receipt=read(Path(str(old)+".receipt.json"))
            check(sha(exe)==receipt["exe_sha256"],"different than original native engine")
            out=moved/(arm+".jsonl")
            use=monitored_run([exe,"eval",freeze,"dev","16",arm,out],moved,env)
            check(sha(out)==sha(old)==receipt["raw_sha256"],"native relocated strategy output diverged")
            by_arm[arm]=dict(**use,raw_sha256=sha(out),verified_complete_hands=1536)
        result=dict(accepted=True,engineering_seed=719,early_and_late_component_counts=[16,64],
                    early_prefix_exact=True,all_component_marker_and_arena_hashes_verified=True,
                    early_and_late_raw_component_bytes=sizes,native_sha256=sha(exe),
                    copied_seed_job_bytes=sum(p.stat().st_size for p in job.rglob("*") if p.is_file()),
                    copied_bucket_bytes=sum(p.stat().st_size for p in buckets.iterdir()),
                    by_arm=by_arm,training_started=False)
    with output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engineering",type=Path)
    parser.add_argument("native",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.engineering.resolve(),args.native.resolve(),args.receipt.resolve())))
