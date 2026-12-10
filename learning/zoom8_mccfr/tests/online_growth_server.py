"""Qualify a finished V7 generation in a private directory. Never starts production."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

GIB = 1 << 30
ORIGIN = 334_633_792
WINDOW = 65_536
THREADS = 224
RAM_FLOOR = 64 * GIB
DISK_FLOOR = 50 * GIB


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def proc_kib(path, name):
    for line in path.read_text().splitlines():
        if line.startswith(name + ":"):
            return 1024 * int(line.split()[1])
    raise ValueError(f"{name} unavailable in {path}")


def under(child, parent):
    return child == parent or parent in child.parents


def resources(root, pid=None):
    available = proc_kib(Path("/proc/meminfo"), "MemAvailable")
    # Match native cgroup v1/v2 floors, including constraints from ancestors.
    cgroup_root = Path("/sys/fs/cgroup")
    v2 = (cgroup_root / "cgroup.controllers").is_file()
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":",2)
        if (v2 and controllers) or (not v2 and "memory" not in controllers.split(",")):
            continue
        base = cgroup_root if v2 else cgroup_root / "memory"
        cg = base / relative.lstrip("/")
        if ".." in cg.parts or not cg.exists():
            cg = base
        limit_name, current_name = (("memory.max","memory.current") if v2 else
                                     ("memory.limit_in_bytes","memory.usage_in_bytes"))
        for parent in (cg, *cg.parents):
            if not under(parent, base):
                break
            limit_file = parent / limit_name
            if not limit_file.is_file():
                continue
            limit = limit_file.read_text().strip()
            if limit != "max":
                available = min(available, max(0, int(limit) - int((parent / current_name).read_text())))
    rss = peak = 0
    if pid:
        try:
            status = Path(f"/proc/{pid}/status")
            rss, peak = proc_kib(status, "VmRSS"), proc_kib(status, "VmHWM")
        except (FileNotFoundError, ProcessLookupError, ValueError):
            pass
    return dict(time=time.time(), available=available, disk_free=shutil.disk_usage(root).free,
                rss=rss, process_peak_rss=peak)


def require_floors(row):
    if row["available"] <= RAM_FLOOR or row["disk_free"] <= DISK_FLOOR:
        raise RuntimeError(f"resource protection stopped the isolated test: {row}")


def preflight(source, root):
    marker = read(source / "complete.json")
    rows, slots = marker["infosets"], marker["slots"]
    raw = 24 + 18 * rows + 4 * slots
    # Current-state lower bound on the space the native admission gate requires.
    # The exact bound is recalculated using real counts immediately before saving.
    reserve = (raw + raw // 256 + 8 * ((slots + 31) // 32) + (slots + 32767) // 32768
               + (source / "preflop-fill.bin").stat().st_size + (18 << 20) + (1 << 30))
    row = None
    for attempt in range(5):
        row = resources(root)
        if row["available"] > RAM_FLOOR and row["disk_free"] > reserve + DISK_FLOOR:
            return {"resource_sample":row, "minimum_checkpoint_reserve":reserve}
        if attempt < 4:
            time.sleep(10)
    raise RuntimeError("preflight exhausted; current resources={} minimum new-generation bytes={} "
                       "plus 50 GiB disk reserve".format(row,reserve))


def freeze(args, source, scratch, exe):
    marker = read(source / "complete.json")
    if any((marker.get("iteration") != ORIGIN, marker.get("seed") != 11,
            marker.get("snapshot_count") != 0, not marker.get("checkpoint_storage_sha256"))):
        raise ValueError("expected the committed seed 11 generation before its first snapshot")
    for p in [source, *source.iterdir()]:
        if p.is_symlink() or not (p == source or p.is_file()):
            raise ValueError(f"unsupported checkpoint entry {p}")
    if (under(source.parent, scratch) or under(scratch, source.parent)
            or scratch == Path("/") or scratch.is_symlink()):
        raise ValueError("scratch and production run must be disjoint")
    config = source.parent / "config.json"
    if sha(config) != marker["config_sha256"]:
        raise ValueError("source config mismatch")
    # Freeze both workers and geometry. A/B differ only in the index implementation.
    # Source profile remains byte-identical; these runtime caps allow baseline windows
    # to operate beyond the original soft stop without displacing either floor.
    # Both arms need physical headroom below the OLD soft stops (58.5%, 72%).
    # Keep the online renderer and legacy renderer at the same requested capacities.
    guard = marker["capacity_guard"]
    rows = max(1 << 22, ((guard["rows"] + 2 * guard["max_batch_new_rows"]) * 100 + 55) // 56)
    slots = max(1 << 24, ((guard["slots"] + 4 * guard["max_batch_new_slots"]) * 100 + 68) // 69)
    index_gb, arena_gb = rows * 16 / 1e9, slots * 4 / 1e9
    initial = preflight(source, scratch.parent)
    plan = dict(source=str(source), source_marker_sha256=sha(source / "complete.json"),
                binary_sha256=sha(exe), origin=ORIGIN, threads=THREADS, window_iterations=WINDOW,
                warmup_iterations_per_side=16_384, dispatch="native resident_batch equal in both arms",
                windows_per_side=3, forced_splits=3,
                ram_floor=RAM_FLOOR, disk_floor=DISK_FLOOR, index_gb=index_gb, arena_gb=arena_gb,
                initial_scans_excluded_from_timing=True, performance_review_ratio=0.90,
                speed_rule="review if all 3 matched post windows and amortized throughput <90% of fixed baseline",
                disk_admission="both charge actual zero snapshot payload plus full write and floors, no hardlink credit",
                combine_claims=True, exact_resume=True, current_export=True, preflight=initial)
    scratch.mkdir(mode=0o700, exist_ok=False)
    write_new(scratch / "qa-plan.json", plan)
    if source.stat().st_dev != scratch.stat().st_dev:
        raise ValueError("use the same volume: immutable inputs must be hardlinked")
    for case in ("baseline", "candidate"):
        run = scratch / case
        run.mkdir()
        shutil.copyfile(config, run / "config.json")
        target = run / source.name
        target.mkdir()
        for part in source.iterdir():
            os.link(part, target / part.name)


def validate(source, scratch, exe):
    plan = read(scratch / "qa-plan.json")
    checks = (str(source) == plan["source"],
              sha(source / "complete.json") == plan["source_marker_sha256"],
              sha(exe) == plan["binary_sha256"], plan["origin"] == ORIGIN,
              plan["threads"] == THREADS, plan["performance_review_ratio"] == 0.90,
              plan["ram_floor"] == RAM_FLOOR, plan["disk_floor"] == DISK_FLOOR)
    if not all(checks):
        raise ValueError("frozen plan, executable or source changed")
    return plan


def run_stage(source, scratch, exe, stage):
    plan = validate(source, scratch, exe)
    env = dict(os.environ)
    for unsafe in ("ZOOM8_STOP_FILE", "ZOOM8_CPU_BUDGET_SECONDS"):
        env.pop(unsafe, None)
    env.update(ZOOM8_QA_CASE=stage, ZOOM8_QA_ROOT=str(scratch), ZOOM8_THREADS=str(THREADS),
               ZOOM8_AUTO_SOCKET="0", ZOOM8_PIN_WORKERS="1", ZOOM8_NUMA_INTERLEAVE="1",
               ZOOM8_PARALLEL_LEDGER="1", ZOOM8_FAST_CLAIMS="1", ZOOM8_COMBINE_CLAIMS="1",
               ZOOM8_CHECKPOINT_ZSTD="1",
               ZOOM8_INDEX_GB=str(plan["index_gb"]), ZOOM8_ARENA_GB=str(plan["arena_gb"]),
               ZOOM8_STORE_GB=str(plan["index_gb"] + plan["arena_gb"]), ZOOM8_INDEX_GUARD_PCT="65",
               ZOOM8_ONLINE_GROWTH="0" if stage == "baseline" else "1")
    require_floors(resources(scratch))
    if stage == "restore" and not (scratch / "candidate/qa-saved-policy.json").is_file():
        raise RuntimeError("candidate qualification has not finished")
    cmd = [str(exe), "--exact", "online_growth_qa::real_checkpoint", "--ignored", "--nocapture",
           "--test-threads=1"]
    start = time.monotonic()
    minima = [float("inf"), float("inf")]
    peak = 0
    with (scratch / f"qa-{stage}.log").open("xb") as log, \
         (scratch / f"qa-{stage}-resources.jsonl").open("x") as samples:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                row = resources(scratch, proc.pid)
                samples.write(json.dumps(row) + "\n")
                samples.flush()
                minima = [min(minima[0], row["available"]), min(minima[1], row["disk_free"])]
                peak = max(peak, row["rss"], row["process_peak_rss"])
                require_floors(row)
                time.sleep(2)
            if proc.returncode:
                raise RuntimeError(f"{stage} exited {proc.returncode}, see qa-{stage}.log")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    output = scratch / ("candidate/qa-restore.json" if stage == "restore" else stage + "/qa-windows.json")
    if not output.is_file():
        raise RuntimeError("missing native QA evidence")
    write_new(scratch / f"qa-{stage}-resources.json", dict(
        pid=proc.pid, peak_rss=peak, min_available=minima[0], min_disk_free=minima[1],
        elapsed_seconds=time.monotonic()-start, exit_code=proc.returncode))
    validate(source, scratch, exe)


def summarize(scratch):
    records = {arm: read(scratch / arm / "qa-windows.json") for arm in ("baseline", "candidate")}
    assert records["baseline"]["batch_size"] == records["candidate"]["batch_size"]
    geometries = {arm: data["initial_geometry"] for arm,data in records.items()}
    for key in ("arena_capacity","index_budget_gb","arena_budget_gb"):
        assert geometries["baseline"][key] == geometries["candidate"][key], key
    # The sharded store rounds the last leaf width upward (less than one part per million).
    a, b = (geometries[arm]["index_capacity"] for arm in ("baseline","candidate"))
    assert abs(a-b) <= max(a,b)*1e-6
    original_equal = read(scratch/"baseline/qa-original.json") == read(scratch/"candidate/qa-original.json")
    assert original_equal
    windows = {arm:data["windows"] for arm,data in records.items()}
    speeds, core_speeds, overhead = {}, {}, {}
    for arm, data in windows.items():
        speeds[arm], core_speeds[arm], overhead[arm] = {}, {}, {}
        for phase in ("before", "after"):
            part = [r for r in data if r["window"] == phase]
            assert len(part) == 3 and all(r["iterations"] == WINDOW for r in part)
            speeds[arm][phase] = sum(r["iterations"] for r in part) / sum(r["seconds"] for r in part)
            core_speeds[arm][phase] = sum(r["iterations"] for r in part) / sum(r["core_seconds"] for r in part)
            overhead[arm][phase] = {name:sum(r[name] for r in part) for name in
                        ("admission_including_growth_seconds","admission_with_migration_seconds","joined_checks_seconds")}
    baseline = windows["baseline"]
    candidate = windows["candidate"]
    assert [(r["start"], r["end"]) for r in baseline] == [(r["start"], r["end"]) for r in candidate]
    splits = read(scratch / "candidate/qa-splits.json")
    saved = read(scratch / "candidate/qa-saved.json")
    reloaded = read(scratch / "candidate/qa-restore.json")
    policy = read(scratch / "candidate/qa-saved-policy.json")
    assert len(splits["boundaries"]) == 3 and splits["before"] == splits["after"]
    assert saved["process"] != reloaded["process"] and saved["logical_state"] == reloaded["logical_state"]
    assert policy == reloaded["policy"]
    ratios = dict(candidate_after_vs_baseline_after=speeds["candidate"]["after"]/speeds["baseline"]["after"],
                  candidate_after_vs_own_before=speeds["candidate"]["after"]/speeds["candidate"]["before"])
    threshold = read(scratch / "qa-plan.json")["performance_review_ratio"]
    steady = sum(item["seconds"] for item in candidate)
    split_time = sum(item["seconds"] for item in splits["boundaries"])
    amortized = 6 * WINDOW / (steady + split_time)
    reference = 6 * WINDOW / sum(r["seconds"] for r in baseline)
    pairwise = [a["iterations_s"]/b["iterations_s"] for a,b in zip(candidate,baseline) if a["window"]=="after"]
    repeatable = all(r < threshold for r in pairwise) and amortized/reference < threshold
    summary = dict(status="REVIEW_PERFORMANCE" if repeatable else "PASS", original_equal=original_equal,
                   speeds=speeds, core_speeds=core_speeds, overhead_seconds=overhead,
                   ratios=ratios, matched_post_ratios=pairwise, amortized_ratio=amortized/reference,
                   geometry=geometries, preflight_seconds={arm:data["preflight_seconds"] for arm,data in records.items()},
                   repeatable_slowdown=repeatable, resource_gate="passed", logical_gate="passed",
                   iterations_s_including_three_splits=amortized,
                   splits=splits["boundaries"], full_logical_state=saved["logical_state"]["index"],
                   resources={case:read(scratch/f"qa-{case}-resources.json")
                              for case in ("baseline", "candidate", "restore")})
    write_new(scratch / "qa-result.json", summary)
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise RuntimeError("throughput gate failed; inspect all six windows before deployment")


def cleanup(source, scratch):
    """Unlink only known files in successful private generations; retain audit receipts."""
    if read(scratch / "qa-result.json")["status"] != "PASS":
        raise RuntimeError("preserve artifacts until failure is reviewed")
    saved = read(scratch / "candidate/qa-saved.json")
    allowed = {"complete.json", "blueprint.bin", "blueprint.bin.zst", "preflop-fill.bin",
               "snapshots.sum", "v7-street-stats.bin"}
    count = allocated = 0
    allocation_known = True
    for case, generation in (("baseline", ORIGIN), ("candidate", saved["iteration"])):
        directory = scratch / case / ("checkpoint-" + str(generation))
        if not directory.exists():
            continue
        if directory.resolve() != directory or directory == source or directory.parent.parent != scratch:
            raise RuntimeError("refusing to clean outside private test case")
        marker = read(directory / "complete.json")
        if marker["iteration"] != generation:
            raise RuntimeError("wrong generation at cleanup")
        entries = list(directory.iterdir())
        if not all(p.name in allowed and p.is_file() and not p.is_symlink() for p in entries):
            raise RuntimeError("unknown checkpoint companion; preserve for review")
        receipt = {"generation":generation, "marker":marker, "sizes":{}}
        for p in entries:
            st = p.stat()
            if case == "baseline" and (not os.path.samefile(str(p), str(source/p.name)) or st.st_nlink < 2):
                raise RuntimeError("baseline file is not a link to the original")
            receipt["sizes"][p.name] = st.st_size
        write_new(scratch / ("qa-retired-"+case+".json"), receipt)
        for p in entries:
            st = p.stat()
            if st.st_nlink == 1:
                allocation_known = allocation_known and hasattr(st, "st_blocks")
                allocated += getattr(st, "st_blocks", 0) * 512
            p.unlink()
            count += 1
        directory.rmdir()
    write_new(scratch / "qa-cleanup.json", {"unlinked_entries":count,
              "exclusive_allocated_bytes_unlinked":allocated if allocation_known else None,
              "source_marker_sha256":sha(source/"complete.json"), "disk_free":shutil.disk_usage(scratch).free})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="completed generation directory")
    parser.add_argument("--scratch", type=Path, required=True, help="new sibling outside the production run")
    parser.add_argument("--test-binary", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "prepare", "baseline", "candidate", "restore", "verify"),
                        required=True)
    args = parser.parse_args()
    src = args.source.resolve(strict=True)
    exe = args.test_binary.resolve(strict=True)
    scratch = args.scratch.resolve()
    with ExitStack() as leases:
        # In Linux these are the same flock locks the native production writer uses.
        # Hold shared leases until the last read so a simultaneous job cannot distort
        # throughput or rotate the source. Open only existing production files read-only.
        for lock_name in ("mixed-train.lock", ".v4-checkpoint-rotation.lock"):
            lease = leases.enter_context((src.parent / lock_name).open("rb"))
            fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if args.stage == "prepare" or (args.stage == "all" and not scratch.exists()):
            freeze(args, src, scratch, exe)
        lock = leases.enter_context((scratch / "qa-supervisor.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate(src,scratch,exe)
        stage = args.stage
        try:
            for stage in ("baseline", "candidate", "restore"):
                if args.stage in ("all", stage):
                    if not (scratch / ("qa-"+stage+"-resources.json")).exists():
                        run_stage(src, scratch, exe, stage)
            if args.stage in ("all", "verify"):
                stage = "verify"
                if not (scratch / "qa-result.json").exists():
                    summarize(scratch)
                if not (scratch / "qa-cleanup.json").exists():
                    cleanup(src, scratch)
        except Exception as error:
            failure = scratch / ("qa-blocked-{}-{}.json".format(stage,int(time.time())))
            write_new(failure, {"stage":stage, "cause":str(error), "resources":resources(scratch),
                      "source_marker_sha256":sha(src/"complete.json"), "deployment_approved":False})
            raise


if __name__ == "__main__":
    main()
