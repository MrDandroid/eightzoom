"""Same-trace Windows binary KV comparison. No poker traversal or learning.

python -B native_binary_bench.py INPUT FRESH_OUTPUT NATIVE_EXE --stage all
For resumed orchestration use sqlite-first, seed, native, sqlite-last, crash, summary.
Each population has independent SQLite/native/native/SQLite fresh databases.
"""
import argparse
import ctypes
import json
import random
import shutil
import statistics
import struct
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path

from disk_store import decode
from growing_scale_control import BACKGROUND, UINT64, payloads, signed_background_key, verify_replay
from growing_trace import HIGH, LOW, Trace, verify
from run import digest, write_result
from windows_metrics import IO, ProcessMemory, _io, _memory, disk_snapshot, sample_process, volume_io


HERE = Path(__file__).resolve().parent
SQLITE_BASE = Path("E:/eightzoom/outputs/v7-growing-disk-v1/scale-16m/base/growing.sqlite")
ORDER = ("01-sqlite", "02-native", "03-native", "04-sqlite")
HEADER = struct.Struct("<QBB")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_headroom(path):
    available = sample_process()["system_available_bytes"]
    free = shutil.disk_usage(path).free
    if available < 4 * 2**30 or free < 50 * 2**30:
        raise RuntimeError("Local system memory or disk guard reached")
    return available, free


def guarded(command, db, log, expected_exit=0):
    """Watch the actual child's process lifetime peak WS/commit and the DB's allocated bytes."""
    ram, free = check_headroom(db)
    initial = disk_snapshot(db)["allocated_bytes"]
    peak_disk = initial
    volume_before = volume_io(db)
    ws = commit = samples = 0
    start = time.perf_counter()
    with log.open("xb") as output:
        proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                sample = ProcessMemory()
                sample.cb = ctypes.sizeof(sample)
                if _memory(int(proc._handle), ctypes.byref(sample), sample.cb):
                    ws, commit = max(ws, sample.peak_ws), max(commit, sample.peak_commit)
                    samples += 1
                avail, disk_free = check_headroom(db)
                ram, free = min(ram, avail), min(free, disk_free)
                peak_disk = max(peak_disk, disk_snapshot(db)["allocated_bytes"])
                try:
                    proc.wait(.08)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        ios = IO()
        process_io = {}
        if _io(int(proc._handle), ctypes.byref(ios)):
            process_io = {name: getattr(ios, name) for name in ("read_bytes", "write_bytes", "reads", "writes")}
        sample = ProcessMemory()
        sample.cb = ctypes.sizeof(sample)
        if _memory(int(proc._handle), ctypes.byref(sample), sample.cb):
            ws, commit = max(ws, sample.peak_ws), max(commit, sample.peak_commit)
    if proc.returncode != expected_exit:
        raise RuntimeError(f"{command!r}: exit {proc.returncode}: {log.read_text(errors='replace')[-1800:]}")
    final = disk_snapshot(db)["allocated_bytes"]
    volume_after = volume_io(db)
    volume = {k: volume_after[k] - volume_before[k] for k in ("read_bytes", "write_bytes")
              if k in volume_before and k in volume_after}
    return dict(pid=proc.pid, exit_code=proc.returncode, elapsed_s=time.perf_counter() - start,
                samples=samples, peak_working_set_bytes=ws, peak_commit_bytes=commit,
                min_available_ram=ram, min_free_disk=free, initial_bytes=initial, final_bytes=final,
                peak_sampled_disk_bytes=max(peak_disk,final), volume_io_including_other_activity=volume,
                process_io_requests=process_io)


def json_result(log):
    for line in reversed(log.read_text(encoding="utf8").splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise ValueError(f"No JSON result in {log}")


def exported_rows(path):
    with path.open("rb") as f:
        while header := f.read(HEADER.size):
            key,n,avg = HEADER.unpack(header)
            if n not in range(1,9) or avg not in (0,1):
                raise ValueError(f"Invalid native record: {key}")
            width = n*(1+avg)
            yield key,n,avg,struct.unpack(f"<{width}i",f.read(4*width))


def native_replay(exe, trial, input_dir, background):
    db = trial / "db"
    log = trial / "writer.log"
    meters = guarded([exe,"replay",db,input_dir],db,log)
    replay = json_result(log)
    expected = Trace(input_dir)
    if replay["visits"] != expected.visits or replay["created"] != expected.distinct:
        raise ValueError("Native replay counts mismatch")
    write_result(trial/"native-replay.json",dict(writer=replay,resources=meters,
                                                 background_rows=background))


def export(exe, trial, background, stem):
    path, log = trial / (stem+".bin"), trial / (stem+".log")
    guarded([exe,"export",trial/"db",path,str(background)],trial/"db",log)
    result = json_result(log)
    if result["verified_background"] != background:
        raise ValueError("Native export omitted background records")
    return path, result


def native_verify(exe, trial, input_dir, background):
    path, exported = export(exe,trial,background,"rows")
    oracle = verify(input_dir,exported_rows(path))
    if (exported["exported_rows"],exported["exported_cells"]) != (oracle["verified_rows"],oracle["verified_cells"]):
        raise ValueError("Native export counts mismatch")
    probes = []
    if background:
        rng = random.Random(16777216)
        ranks = sorted({0,1,7,8,background//2,background-2,background-1,
                        *rng.sample(range(background),64)})
        keys = [signed_background_key(r) & UINT64 for r in ranks]
        found = subprocess.run([exe,"get",trial/"db",*map(str,keys)],capture_output=True,check=True,text=True)
        records = [json.loads(line) for line in found.stdout.splitlines() if line.startswith("{")]
        if len(records) != len(keys):
            raise ValueError("Wrong number of background reads")
        for r,key,row in zip(ranks,keys,records):
            n,avg,values = decode(payloads()[r%8])
            if (row["key"],row["n"],row["avg"],tuple(row["values"])) != (key,n,avg,values):
                raise ValueError(f"Independent public lookup failed for {key}")
            probes.append(key)
    write_result(trial/"native-verify.json",dict(oracle=oracle,native_scan=exported,
                 independent_background_probes=len(probes),export_sha256=digest(path)))


def sqlite_trial(trial,input_dir,populated):
    db = trial / "db"
    db.mkdir(parents=True)
    check_headroom(db)
    if populated:
        clone = db / "growing.sqlite"
        shutil.copyfile(SQLITE_BASE,clone)
        if digest(clone) != read_json(SQLITE_BASE.parent.parent/"base.json")["source_sha256"]:
            raise ValueError("SQLite template copy differs")
    common = [sys.executable,"-B",HERE/"growing_bench.py",input_dir,trial,"--batch","256","--phase"]
    subprocess.run([*common,"replay"],check=True)
    if populated:
        verify_replay(trial,input_dir)
    else:
        subprocess.run([*common,"verify"],check=True)


def fingerprint(directory):
    return {str(p.relative_to(directory)):digest(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def native_trial(exe, trial, input_dir, template):
    db = trial / "db"
    trial.mkdir(parents=True)
    if template:
        shutil.copytree(template,db)
        if fingerprint(db) != read_json(template.parent/"template-hashes.json"):
            raise ValueError("Native template copy differs")
    else:
        db.mkdir()
    background = BACKGROUND if template else 0
    native_replay(exe,trial,input_dir,background)
    native_verify(exe,trial,input_dir,background)


def prefix_check(input_dir, path):
    expected = {}
    trace = Trace(input_dir)
    for w in range(trace.workers):
        for k,n,avg,cell,delta in islice(trace.partition(w), trace.counts[w]//2):
            if k not in expected:
                expected[k] = (n,avg,[0]*(n*(1+avg)))
            row = expected[k][2]
            if cell is not None:
                row[cell] = max(LOW,min(HIGH,row[cell]+delta))
    count = len(expected)
    for k,n,avg,vals in exported_rows(path):
        n0,avg0,values = expected.pop(k)
        if (n,avg,vals) != (n0,avg0,tuple(values)):
            raise ValueError(f"Incorrect row on post-crash read for {k}")
    if expected:
        raise ValueError("Missing committed rows after abrupt exit")
    return count


def crash_check(exe, trial, input_dir):
    db = trial / "db"
    db.mkdir(parents=True)
    exit_info = guarded([exe,"crash",db,input_dir],db,trial/"forced-exit.log",73)
    boundary = json_result(trial/"forced-exit.log")
    if boundary["saved_visits"] != 500_000 or boundary["uncommitted_visits"] != 20 * 1024:
        raise ValueError("The crash was not injected at the agreed boundary")
    half, _ = export(exe,trial,0,"post-crash")
    count = prefix_check(input_dir,half)
    resumed = guarded([exe,"replay",db,input_dir,"25000","50000"],db,trial/"resumed.log")
    report = json_result(trial/"resumed.log")
    if report["visits"] != Trace(input_dir).visits//2:
        raise ValueError("Wrong resume cursor")
    native_verify(exe,trial,input_dir,0)
    write_result(trial/"crash.json",dict(abrupt_exit=exit_info,boundary=boundary,restored_prefix_rows=count,
                 resumed=resumed,verified_final=read_json(trial/"native-verify.json")["oracle"]))


def summarize(root):
    result = {}
    for size in ("empty","seeded"):
        runs = []
        for name in ORDER:
            trial = root/size/name
            if name.endswith("sqlite"):
                rep = read_json(trial/"replay.json")
                ver = read_json(trial/("verify.json" if size=="empty" else "verify-scale.json"))
                ref = ver["verification"]["result"] if size=="empty" else ver["trace"]
                work = sum(h["work"]["seconds"] for h in rep["halves"])
                save = sum(h["checkpoint"]["seconds"] for h in rep["halves"])
                res = rep["resources"]
                read = sum(h[phase]["volume_io"].get("read_bytes",0)
                           for h in rep["halves"] for phase in ("work","checkpoint"))
                written = sum(h[phase]["volume_io"].get("write_bytes",0)
                              for h in rep["halves"] for phase in ("work","checkpoint"))
                request_read = sum(h[phase]["process_io"]["process_read_bytes"]
                                   for h in rep["halves"] for phase in ("work","checkpoint"))
                request_write = sum(h[phase]["process_io"]["process_write_bytes"]
                                    for h in rep["halves"] for phase in ("work","checkpoint"))
                active_s = rep["open_seconds"] + work + save + rep["close"]["seconds"]
                first = 0 if size=="empty" else SQLITE_BASE.stat().st_size
                final = rep["closed_disk"]["allocated_bytes"]
                rss, commit = res["peak_working_set_bytes"],res["peak_private_commit_bytes"]
                peak = res["peak_sampled_allocated_bytes"]
            else:
                rep = read_json(trial/"native-replay.json")
                res, writer = rep["resources"],rep["writer"]
                work,save = writer["work_s"], writer["save_s"]
                ref = read_json(trial/"native-verify.json")["oracle"]
                rss,commit = res["peak_working_set_bytes"],res["peak_commit_bytes"]
                first,final,peak = res["initial_bytes"],res["final_bytes"],res["peak_sampled_disk_bytes"]
                read = res["volume_io_including_other_activity"].get("read_bytes")
                written = res["volume_io_including_other_activity"].get("write_bytes")
                request_read = res["process_io_requests"].get("read_bytes")
                request_write = res["process_io_requests"].get("write_bytes")
                active_s = writer["end_to_end_s"]
            runs.append(dict(name=name,work_s=work,save_s=save,durable_s=work+save,active_s=active_s,
                             visits_per_s=ref["verified_visits"]/work,
                             durable_per_s=ref["verified_visits"]/(work+save),
                             inclusive_visits_per_s=ref["verified_visits"]/active_s,
                             initial_bytes=first,final_bytes=final,delta_bytes=final-first,
                             peak_sampled_disk_bytes=peak,peak_working_set_bytes=rss,
                             peak_commit_bytes=commit,volume_reads_bytes=read,volume_write_bytes=written,
                             process_read_request_bytes=request_read,process_write_request_bytes=request_write,
                             verified_rows=ref["verified_rows"],verified_cells=ref["verified_cells"]))
        result[size] = {"trials":runs, "medians":{}, "paired_speedups":[]}
        for arm in ("sqlite","native"):
            group = [r for r in runs if r["name"].endswith(arm)]
            result[size]["medians"][arm] = {k:statistics.median(r[k] for r in group)
                for k in group[0] if isinstance(group[0][k],(int,float)) and all(r[k] is not None for r in group)}
        for sql,native in ((runs[0],runs[1]),(runs[3],runs[2])):
            result[size]["paired_speedups"].append(sql["durable_s"]/native["durable_s"])
    result["scope"] = ("20 workers, same 1M visits, interval includes two durable checkpoints. "
                       "Native preloads trace; SQLite streams it. Default file cache. "
                       "Native I/O is process lifetime, SQLite I/O covers work and both flushes. "
                       "Volume IO includes unrelated activity. Synthetic background.")
    write_result(root/"summary.json",result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("exe",type=Path)
    cli.add_argument("--stage",choices=["all","sqlite-first","seed","native","sqlite-last","crash","summary"],
                     default="all")
    args = cli.parse_args()
    root, input_dir, exe = args.output.resolve(),args.input.resolve(),args.exe.resolve()
    template = root/"background"/"db"
    trace = Trace(input_dir)
    for w in range(trace.workers):
        if digest(trace.path(w)) != trace.manifest["worker_sha256"][w]:
            raise ValueError("Frozen trace was modified")
    root.mkdir(parents=True, exist_ok=True)
    source = dict(trace_path=str(input_dir), manifest_sha256=digest(input_dir/"manifest.json"),
                  source_checkpoint_sha256=trace.manifest["checkpoint_sha256"],
                  source_street_stats_sha256=trace.manifest["street_stats_sha256"],
                  worker_sha256=trace.manifest["worker_sha256"])
    source_file = root/"input-fingerprints.json"
    if source_file.exists() and read_json(source_file) != source:
        raise ValueError("Benchmark has different source data")
    if not source_file.exists():
        write_result(source_file,source)
    stages = ("sqlite-first","seed","native","sqlite-last","crash","summary") if args.stage=="all" else [args.stage]
    for stage in stages:
        if stage == "seed":
            template.mkdir(parents=True)
            meters = guarded([exe,"seed",template,str(BACKGROUND)],template,template.parent/"build.log")
            write_result(template.parent/"resources.json",meters)
            write_result(template.parent/"template-hashes.json",fingerprint(template))
        elif stage == "native":
            for name in ORDER[1:3]:
                for size in ("empty","seeded"):
                    native_trial(exe,root/size/name,input_dir,template if size=="seeded" else None)
        elif stage in ("sqlite-first","sqlite-last"):
            name = ORDER[0] if stage=="sqlite-first" else ORDER[-1]
            for size in ("empty","seeded"):
                sqlite_trial(root/size/name,input_dir,size=="seeded")
        elif stage == "crash":
            crash_check(exe,root/"crash",input_dir)
        elif stage == "summary":
            summarize(root)


if __name__=="__main__":
    main()
