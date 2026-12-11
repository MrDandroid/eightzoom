"""Frozen, real-workload server gate. Run with Python 3.6+, a test binary, and a new output path."""
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

RUN = "seed11-fresh-30b-9a9a5d8-20261210"
TEST = "online_growth_qa::fresh_speed_gate::server_run"
PARITY = "online_growth_qa::parallel_updates_splits_and_exports_match_fixed_reference"
ORDER = ("fixed", "online", "online", "fixed")
FLOORS = {"normal": 0.95, "growth": 0.90}
CONFIG_SHA = "21964ed8e5b56cbb2e5d6e6216aa5d701b48d36e95e7a5f278ecfe6a6398d734"
BASE = Path("/data/eightzoom-v7")


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2)


def score(records):
    checks = {}
    for workers in (112,224):
        for mode in ("normal","growth"):
            rows = sorted((r for r in records if (r["mode"],r["workers"])==(mode,workers)),key=lambda x:x["order"])
            if ([r["arm"] for r in rows] != list(ORDER) or len({r["batch"] for r in rows}) != 1 or
                    len({r["iterations"] for r in rows}) != 1 or any(r["seconds"] <= 0 for r in rows)):
                raise ValueError("incomplete or unmatched gate: {} {}".format(workers,mode))
            by_arm={arm:[r for r in rows if r["arm"]==arm] for arm in ("fixed","online")}
            ips={arm:sum(r["iterations"] for r in rr)/sum(r["seconds"] for r in rr) for arm,rr in by_arm.items()}
            ratio = ips["online"]/ips["fixed"]
            migrated = [r["splits"] for r in by_arm["online"]]
            valid = all(n >= 3 for n in migrated) if mode=="growth" else all(n==0 for n in migrated)
            checks["{}-{}".format(workers,mode)] = dict(ips=ips, ratio=ratio, minimum=FLOORS[mode],
                                                        splits=migrated, passed=bool(valid and ratio>=FLOORS[mode]))
    return {"checks":checks, "pass":all(v["passed"] for v in checks.values())}


def available(workers):
    sockets=collections.defaultdict(list)
    for cpu in sorted(os.sched_getaffinity(0)):
        path=Path("/sys/devices/system/cpu/cpu{}/topology/physical_package_id".format(cpu))
        sockets[int(path.read_text())].append(cpu)
    if len(sockets)!=2 or any(len(ids)!=112 for ids in sockets.values()):
        raise RuntimeError("expected two sockets of 112 CPUs each")
    return sorted(os.sched_getaffinity(0)) if workers==224 else sockets[min(sockets)]


def verify_idle():
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try: args=p.read_bytes().split(b"\0")
        except OSError: continue
        if b"train-v7-timed" in args:
            raise RuntimeError("formal training is active")
    if shutil.disk_usage(str(BASE)).free < 50*2**30:
        raise RuntimeError("insufficient free data disk")


def main(executable, out):
    verify_idle()
    executable=Path(executable).resolve()
    out=Path(out).resolve()
    if BASE not in out.parents or (BASE/"runs") in out.parents:
        raise ValueError("require dedicated scratch outside the formal runs")
    out.mkdir(mode=0o700)
    source=BASE/"runs"/RUN/"config.json"
    base_env=json.loads((BASE/"logs"/(RUN+".launch.json")).read_text())["environment"]
    config_sha=hashlib.sha256(source.read_bytes()).hexdigest()
    if config_sha != CONFIG_SHA:
        raise RuntimeError("unexpected frozen config")
    plan=dict(sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),config_sha256=config_sha,
              order=ORDER,workers=[112,224],baseline_store="fixed",modes=FLOORS,
              normal_batch=65536,normal_warm=65536,normal_count=262144,
              growth_batch=4096,growth_warm=81920,growth_count=131072,
              normal_index_gb=8,normal_arena_gb=32,growth_index_gb={"fixed":1.4,"online":0.65},
              growth_arena_gb=4,seed=11,requests=0)
    write(out/"frozen-plan.json",plan)
    # All benchmark arm subprocesses are sequential. No large training file is written.
    with (out/"exact-data.log").open("x") as f:
        subprocess.check_call([str(executable),PARITY,"--exact","--nocapture"],stdout=f,stderr=subprocess.STDOUT)
    if "1 passed" not in (out/"exact-data.log").read_text():
        raise RuntimeError("parity test did not run")
    records=[]
    for workers in (112,224):
        for mode in ("normal","growth"):
            for order,arm in enumerate(ORDER):
                verify_idle()
                case=out/("{}-{}-{}-{}".format(workers,mode,order,arm))
                case.mkdir()
                shutil.copyfile(str(source),str(case/"config.json"))
                index_gb=plan["normal_index_gb"] if mode=="normal" else plan["growth_index_gb"][arm]
                arena_gb=plan["normal_arena_gb"] if mode=="normal" else plan["growth_arena_gb"]
                env=dict(os.environ)
                env.update(base_env)
                env.update(ZOOM8_THREADS=str(workers), RAYON_NUM_THREADS=str(workers),
                           ZOOM8_STORE_GB=str(index_gb+arena_gb), ZOOM8_INDEX_GB=str(index_gb),
                           ZOOM8_ARENA_GB=str(arena_gb), ZOOM8_AUTO_SOCKET="0", ZOOM8_PIN_WORKERS="1",
                           ZOOM8_ONLINE_GROWTH="1" if arm=="online" else "0",
                           ZOOM8_SPEED_GATE_DIR=str(case), ZOOM8_SPEED_GATE_MODE=mode,
                           ZOOM8_STOP_FILE=str(case/"stop.request"))
                cmd=["taskset","-c",",".join(str(i) for i in available(workers)),str(executable),
                     TEST,"--exact","--ignored","--nocapture","--test-threads=1"]
                log=out/(case.name+".log")
                print("start",case.name,flush=True)
                ts=time.time()
                with log.open("x") as f:
                    subprocess.check_call(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
                res=json.loads((case/"speed-gate.json").read_text())
                if res["workers"]!=workers or res["online"]!=(arm=="online"):
                    raise ValueError("backend mismatch")
                events=[]
                for line in log.read_text().splitlines():
                    line=line[line.find("{"):] if "{" in line else ""
                    try: v=json.loads(line)
                    except ValueError:continue
                    if isinstance(v,dict):events.append(v)
                split=sum(r["splits"] for r in events if r.get("phase")=="online_growth" and
                          res["measure"]["start"] <= r["progress"] < res["measure"]["end"])
                row=dict(workers=workers,mode=mode,arm=arm,order=order,seconds=res["measure"]["seconds"],
                         iterations=res["measure"]["iterations"],batch=res["batch"],visits=res["measure"]["visits"],
                         rows=res["measure"]["added_rows"],splits=split,process_seconds=time.time()-ts,
                         index_before=res["index_before"],index_after=res["index_after"])
                records.append(row)
                with (out/"samples.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
                print(json.dumps(row),flush=True)
    report=score(records)
    write(out/"result.json",report)
    print(json.dumps(report),flush=True)
    return 0 if report["pass"] else 2


if __name__=="__main__":
    sys.exit(main(*sys.argv[1:]))
