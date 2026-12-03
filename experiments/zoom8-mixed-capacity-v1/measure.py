"""Windows CPU/memory/disk capacity pilot using one byte-identical mixed training config."""
import argparse
import ctypes
from ctypes import wintypes as w
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time


ROOT=Path(__file__).resolve().parents[2]
GENERATED=ROOT/"experiments/generated"
PILOT=GENERATED/"zoom8-mixed-pilot-v1"
NATIVE=PILOT/"zoom8_mccfr.exe"
BUCKETS=ROOT.parents[1]/"data/eightzoom-real-v1-20261124/buckets-200"
GIB=2**30
HORIZON=16_384
THREADS=(1,5,10,20)
STORE_GB=2


def read(path):
    return json.loads(path.read_bytes())


def publish(path,value):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


class MemoryStatus(ctypes.Structure):
    _fields_=[("size",w.DWORD),("load",w.DWORD)]+[(x,ctypes.c_uint64) for x in
        ("physical","available","page","pagefree","virt","vfree","ext")]


class ProcessMemory(ctypes.Structure):
    _fields_=[("size",w.DWORD),("faults",w.DWORD)]+[(s,ctypes.c_size_t) for s in
        ("peak_rss","rss","pool_peak","pool","nonpool_peak","nonpool","page","peak_page","private")]


class ProcessIo(ctypes.Structure):
    _fields_=[(s,ctypes.c_uint64) for s in
        ("reads","writes","others","read_bytes","write_bytes","other_bytes")]


def total_seconds(proc):
    times=[w.FILETIME() for _ in range(4)]
    if not ctypes.windll.kernel32.GetProcessTimes(w.HANDLE(int(proc._handle)),*[ctypes.byref(x) for x in times]):
        raise ctypes.WinError()
    return sum((x.dwHighDateTime<<32)+x.dwLowDateTime for x in times[-2:])/1e7


def memory():
    m=MemoryStatus()
    m.size=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise ctypes.WinError()
    return m


def peak_working_set(proc):
    m=ProcessMemory()
    m.size=ctypes.sizeof(m)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(w.HANDLE(int(proc._handle)),ctypes.byref(m),m.size):
        raise ctypes.WinError()
    return m.peak_rss


def process_io(proc):
    io=ProcessIo()
    if not ctypes.windll.kernel32.GetProcessIoCounters(w.HANDLE(int(proc._handle)),ctypes.byref(io)):
        raise ctypes.WinError()
    return {"os_process_read_bytes":io.read_bytes,"os_process_write_bytes":io.write_bytes}


def native_profile(path):
    raw=path/"blueprint.bin"
    sums=path/"snapshots.sum"
    r=read(path/"complete.json")
    rows,slots,n=r["infosets"],r["slots"],r["iteration"]
    assert raw.stat().st_size==24+18*rows+4*slots
    return dict(iterations=n,rows=rows,slots=slots,raw_bytes=raw.stat().st_size,
                snapshot_bytes=sums.stat().st_size,raw_plus_snapshot_bytes=raw.stat().st_size+sums.stat().st_size,
                snapshots=r["snapshot_count"],store_index_gb=r["runtime_allocated_index_gb"],
                store_arena_gb=r["runtime_allocated_arena_gb"],nodes=r["stage_nodes"],
                street_visits=r["visits_by_street"],regret_updates=r["regret_update_calls_by_street"])


def pilot_growth(pilot,early,late):
    bound=read(pilot/"bind.json")
    seeds={}
    for seed in ("11","22","33"):
        base=pilot/f"seed-{seed}"
        runs=[read(p) for p in base.glob("session-*.json")]
        stages={}
        for n in (early,late):
            p=native_profile(base/"checkpoints"/f"checkpoint-{n}")
            session,=[r for r in runs if r["requested"]==n]
            p["phase_peak_rss_bytes"]=session["peak_rss_bytes"]
            # The default native split commits 64% of the byte budget to the index,
            # 36% to the arena. Stop guards are 65% and 80% respectively.
            p["observed_min_table_gb_at_default_split"]=max(p["rows"]*16/(.65*.64),
                                                            p["slots"]*4/(.8*.36))/1e9
            stages[str(n)]=p
        assert seed in bound["seeds"]
        seeds[seed]={"stages":stages,
                     "observed_rows_growth":stages[str(late)]["rows"]/stages[str(early)]["rows"],
                     "observed_slots_growth":stages[str(late)]["slots"]/stages[str(early)]["slots"],
                     "final_retained_job_bytes":sum(x.stat().st_size for x in base.rglob("*") if x.is_file())}
    return seeds


def folder_size(folder):
    total=0
    for path in folder.rglob("*"):
        try:
            if path.is_file():
                total+=path.stat().st_size
        except FileNotFoundError:
            pass  # The native writer renames temporary files at commit.
    return total


def trial(out,config,threads,native):
    job=out/f"threads-{threads}"
    job.mkdir()
    log=job/"native.log"
    stop=job/"STOP"
    env={k:v for k,v in os.environ.items() if not k.startswith("ZOOM8_")}
    env.update(ZOOM8_THREADS=str(threads),ZOOM8_STORE_GB=str(STORE_GB),ZOOM8_BUCKETS=str(BUCKETS),
               ZOOM8_STOP_FILE=str(stop))
    argv=[native,"train",config,job/"checkpoints",HORIZON,3600]
    min_ram=memory().available
    min_disk=shutil.disk_usage(job).free
    assert min_ram>=5*GIB and min_disk>=52*GIB, "insufficient headroom"
    peak=peak_directory=0
    start=time.monotonic()
    with log.open("xb") as f, subprocess.Popen(list(map(str,argv)),stdout=f,stderr=subprocess.STDOUT,env=env) as child:
        sample=0
        while child.poll() is None:
            ram,free=memory().available,shutil.disk_usage(job).free
            min_ram,min_disk=min(min_ram,ram),min(min_disk,free)
            if ram<=4*GIB or free<=50*GIB:
                child.kill()
                raise RuntimeError("memory/disk floor")
            if ram<=5*GIB or free<=52*GIB:
                stop.touch(exist_ok=True)
            peak=max(peak,peak_working_set(child))
            if sample%12==0:
                peak_directory=max(peak_directory,folder_size(job))
            sample+=1
            time.sleep(.05)
        if child.returncode!=0:
            raise RuntimeError(f"native failed; inspect {log}")
        # Retained process handle gives final User+Kernel accounting, independent of poll interval.
        cpu=total_seconds(child)
        io=process_io(child)
    elapsed=time.monotonic()-start
    records=[json.loads(x) for x in log.read_bytes().splitlines() if x.startswith(b"{")]
    final=records[-1]
    assert final["reason"]=="target" and final["finished_at"]==HORIZON and not stop.exists()
    markers=[r for r in records if r.get("checkpoint_sha256")]
    assert len(markers)==4 and all(r["runtime_threads"]==threads and r["seed"]==701 for r in markers)
    root=job/"checkpoints"
    assert digest(config)==digest(root/"config.json")
    saved=native_profile(root/f"checkpoint-{HORIZON}")
    used=folder_size(job)
    return dict(threads=threads,iterations=HORIZON,wall_seconds=elapsed,native_loop_seconds=final["elapsed"],
                cpu_user_plus_kernel_seconds=cpu,mean_logical_cores=cpu/elapsed,
                cpu_pct_of_host=100*cpu/elapsed/os.cpu_count(),iterations_per_wall_second=HORIZON/elapsed,
                peak_rss_bytes=peak,min_system_available_ram_bytes=min_ram,min_free_disk_bytes=min_disk,
                retained_job_bytes=used,sampled_peak_job_bytes=max(used,peak_directory),checkpoint_count=len(markers),
                checkpoint_boundaries=[r["iteration"] for r in markers],final_generation=saved,
                native_log_sha256=digest(log),**io)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--variant",type=int,choices=[1,2],default=1)
    a=ap.parse_args()
    if os.name!="nt" or os.cpu_count()<20:
        raise RuntimeError("this host comparison requires >=20 logical CPUs on Windows")
    variant=a.variant
    name=f"zoom8-mixed-capacity-v{variant}"
    pilot=GENERATED/f"zoom8-mixed-pilot-v{variant}"
    native=pilot/"zoom8_mccfr.exe"
    init=read(pilot/"inputs.json")
    assert digest(native)==init["trainer_sha256"]
    heldout=GENERATED/f"zoom8-mixed-holdout-v{variant}/verdict.json"
    if not heldout.is_file():
        raise ValueError("wait for independent judge to finish before measuring performance")
    out=(a.out or GENERATED/name).resolve()
    out.mkdir(parents=True,exist_ok=False)
    bound=read(pilot/"bind.json")
    growth=pilot_growth(pilot,bound["early_iteration"],bound["late_iteration"])
    config=out/"config.json"
    init_command="init-mixed" if variant==1 else "init-mixed-v2"
    subprocess.run(list(map(str,[native,init_command,config,BUCKETS,701,HORIZON,20,STORE_GB])),check=True)
    anchor=digest(config)
    values=[]
    for n in THREADS:
        print(f"Timing {n} threads",flush=True)
        v=trial(out,config,n,native)
        assert digest(config)==anchor
        publish(out/f"threads-{n}.json",v)
        values.append(v)
    for v in values:
        v["speedup_vs_one"]=v["iterations_per_wall_second"]/values[0]["iterations_per_wall_second"]
    obj=dict(profile=name,seed=701,trainer_sha256=digest(native),config_sha256=anchor,
             main_bind_sha256=digest(pilot/"bind.json"),completed_judge_sha256=digest(heldout),
             cpu=os.environ.get("PROCESSOR_IDENTIFIER"),logical_processors=os.cpu_count(),
             os=platform.platform(),installed_ram_bytes=memory().physical,store_budget_gb_decimal=STORE_GB,
             main_pilot_growth=growth,thread_trials=values,
             scope="One sequential timing per thread count, same shared configuration and seed. Updates are asynchronous, so visited row/node counts need not agree. Timing includes fresh process load, updates, 64 snapshot folds and 4 durable generation commits. Disk high-water and free RAM sampled; IO is Windows process accounting, not physical device writes. No huge-horizon memory extrapolation.")
    publish(out/"result.json",obj)
    print(out/"result.json",flush=True)


if __name__=="__main__":
    main()
