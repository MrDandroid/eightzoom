"""Short checkpoint-only archive test on Windows. All training takes place in disposable clones."""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

OUT = Path(r"E:\eightzoom\outputs")
FORMAL = OUT / "v7-disk-live-seed11" / "run"
BASE = 2571670
STEP = 8192
ENDS = [BASE + STEP, BASE + 2 * STEP]
SRC = FORMAL / f"checkpoint-{BASE}"
LAB = Path(os.environ.get("V7_ARCHIVE_PILOT_ROOT", str(OUT / "v7-native-archive-short-seed11-v1")))
if LAB.parent != OUT or not LAB.name.startswith("v7-native-archive-short-") or LAB.resolve() != LAB:
    raise ValueError("use a fresh canonical pilot directory under outputs")
EXE = Path(os.environ.get("V7_ARCHIVE_PILOT_EXE", r"E:\eightzoom\build\v7-native-archive-short\release\zoom8_mccfr.exe"))
VERIFY = Path(r"E:\eightzoom\build\v7-zero-candidate\release\examples\v7_disk_restore_audit.exe")
NATIVE = FORMAL.parent / "bin" / "zoom8_mccfr.exe"
NAMES = {"blueprint.bin", "complete.json", "preflop-fill.bin", "v7-street-stats.bin"}
GIB = 1 << 30

def load(p):
    return json.loads(p.read_bytes())

def save(p, d):
    if p.exists():
        raise FileExistsError(p)
    with p.with_suffix(".pending").open("x", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    p.with_suffix(".pending").rename(p)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def available():
    status = (ctypes.c_uint64 * 8)()
    ctypes.cast(status, ctypes.POINTER(ctypes.c_uint32))[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status[2], shutil.disk_usage(OUT).free

def alloc(p):
    class Standard(ctypes.Structure):
        _fields_ = [("allocated", ctypes.c_int64), ("length", ctypes.c_int64),
                    ("links", wintypes.DWORD), ("pending", ctypes.c_byte), ("directory", ctypes.c_byte)]
    query = ctypes.windll.kernel32.GetFileInformationByHandleEx
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    with p.open("rb") as f:
        info = Standard()
        if not query(msvcrt.get_osfhandle(f.fileno()), 1, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError()
        return info.allocated

def allocated_files(d):
    return {f.relative_to(d).as_posix(): alloc(f) for f in d.rglob("*") if f.is_file()}

def source_proof():
    marker = load(SRC / "complete.json")
    assert (marker["seed"], marker["iteration"], marker["runtime_threads"]) == (11, BASE, 20)
    assert marker["config_sha256"] == sha(FORMAL / "config.json")
    assert marker["disk_origin_sha256"] == sha(FORMAL / "disk-origin.json")
    fields = {"blueprint.bin": "checkpoint_sha256", "preflop-fill.bin": "preflop_fill_sha256",
              "v7-street-stats.bin": "street_stats_sha256"}
    assert set(p.name for p in SRC.iterdir()) == NAMES
    proof = {n: sha(SRC / n) for n in NAMES}
    for n, key in fields.items():
        if proof[n] != marker[key]:
            raise ValueError(f"source mismatch: {n}")
    return proof

def prepare():
    ram, disk = available()
    if ram < 4 * GIB or disk < 150 * GIB:
        raise RuntimeError("insufficient current headroom")
    LAB.mkdir()
    save(LAB / "protocol.json", {
        "base": BASE, "ends": ENDS, "seed": 11, "threads": 20, "batch_size": 256,
        "order": ["delta", "full"], "real_training_only": True, "native_read_path": "native mutable disk Store in both arms",
        "same_schedule": True, "stop_after_short_diagnostic": True, "ram_floor_gib": 4, "volume_floor_gib": 50,
        "trial_executable_sha256": sha(EXE),
        "windows": ["ordinary writes, no global discount", "includes global discount; preflop averaging is not active before iteration 6,944,000"],
        "throughput": "measure each true traversal window only; report separately with/without discount; +/-10% practical screen, a single pair cannot prove speed equivalence",
        "disk": "NTFS allocated bytes. Compare net cost as full model grows (rolling latest baseline) separately from retaining complete historical checkpoints; count both delta dependencies",
        "recovery": "freshly materialize chained deltas; require direct live-state proof plus native reader and disposable continuation; do not compare independent parallel runs byte-for-byte",
        "retention": "keep deltas, logs, measurements; remove only own full scratch models once verified"})
    proof = source_proof()
    save(LAB / "source-before.json", proof)
    for mode in ("full", "delta"):
        run = LAB / mode
        dst = run / SRC.name
        dst.mkdir(parents=True)
        (run / "storage-pilot.owner").write_text("v7-native-archive-short\n", encoding="ascii")
        for n in NAMES:
            (dst / n).hardlink_to(SRC / n)
        for n in ("config.json", "disk-origin.json"):
            shutil.copyfile(FORMAL / n, run / n)
    print("Prepared both isolated arms and verified the full source checkpoint.", flush=True)

def run_process(label, args):
    proc_report = LAB / (label + "-process.json")
    out = LAB / (label + ".log")
    if proc_report.exists() or out.exists():
        raise FileExistsError(label)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    env.update(ZOOM8_THREADS="20", RAYON_NUM_THREADS="20", ZOOM8_BUCKETS=load(FORMAL / "config.json")["buckets"],
               RUST_BACKTRACE="1", ZOOM8_STOP_FILE=str(LAB / (label + ".stop")))
    t = time.perf_counter()
    events = []
    min_ram, min_disk = available()
    if min_ram <= 4 * GIB or min_disk <= 50 * GIB:
        raise RuntimeError("floor reached before launching")
    breach = None
    with out.open("x", encoding="utf8") as log:
        p = subprocess.Popen([str(x) for x in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, cwd=LAB, env=env)
        def capture():
            for b in p.stdout:
                line = b.decode("utf8", errors="replace").rstrip()
                log.write(line + "\n")
                log.flush()
                try:
                    k = json.loads(line)
                except ValueError:
                    continue
                if isinstance(k, dict) and ("phase" in k or "finished_at" in k):
                    events.append({"time": time.perf_counter() - t, "phase": k.get("phase"),
                                   "iteration": k.get("progress", k.get("iteration", k.get("finished_at")))})
        reader = threading.Thread(target=capture)
        reader.start()
        while p.poll() is None:
            ram, disk = available()
            min_ram = min(min_ram, ram)
            min_disk = min(min_disk, disk)
            if ram <= 4 * GIB or disk <= 50 * GIB:
                breach = {"available_ram": ram, "disk": disk}
                Path(env["ZOOM8_STOP_FILE"]).touch()
                p.kill()
                break
            time.sleep(.15)
        code = p.wait()
        reader.join()
    save(proc_report, {"exit_code": code, "wall_s": time.perf_counter()-t, "events": events,
                       "min_ram": min_ram, "min_disk": min_disk, "floor_reached": breach, "args": [str(x) for x in args]})
    if code or breach:
        raise RuntimeError(f"{label} stopped; inspect {out}")
    print(f"{label} finished in {time.perf_counter()-t:.2f}s", flush=True)

def arm(mode):
    run_process(mode, [EXE, "native-archive-short", mode, LAB / mode])

def materialize(generation):
    dest = LAB / f"recover-{generation}"
    dest.mkdir()
    for n in ("config.json", "disk-origin.json"):
        shutil.copyfile(FORMAL / n, dest / n)
    finish = ENDS[generation - 1]
    checkpoint = dest / f"checkpoint-{finish}"
    run_process(f"materialize-{generation}", [EXE, "native-archive-materialize", LAB / "delta", generation, checkpoint])

def native_audit():
    checkpoint = LAB / "recover-2" / f"checkpoint-{ENDS[-1]}"
    run_process("native-audit", [VERIFY, checkpoint, LAB/"audit-scratch", LAB/"native-audit-result.json"])

def resume():
    run_process("resume", [NATIVE, "train-v7-disk", LAB/"recover-2", ENDS[-1]+128])
    cp = LAB/"recover-2"/f"checkpoint-{ENDS[-1]+128}"
    m = load(cp/"complete.json")
    if m["stage_iterations"] != 128 or m["iteration"] != ENDS[-1]+128 or m["runtime_threads"] != 20:
        raise RuntimeError("native resume failed")
    save(LAB/"resume-result.json", {"checkpoint":m["iteration"], "stages":m["stage_iterations"], "sha":m["checkpoint_sha256"]})


def summarise():
    proof = source_proof()
    if proof != load(LAB / "source-before.json"):
        raise ValueError("frozen seed-11 checkpoint changed")
    initial = sum(allocated_files(SRC).values())
    table = []
    verification = load(LAB / "native-audit-result.json")
    resume_result = load(LAB / "resume-result.json")
    if not verification["passed"] or verification["iteration"] != ENDS[-1] or resume_result["stages"] != 128:
        raise ValueError("end-to-end native recovery incomplete")
    parent = initial
    recovered_parent = initial
    for i, end in enumerate(ENDS, 1):
        full_dir = LAB / "full" / f"checkpoint-{end}"
        inc_dir = LAB / "delta" / f"delta-{end}"
        f = load(LAB / "full" / f"window-{i}.json")
        b = load(LAB / "delta" / f"window-{i}.json")
        m = load(inc_dir / "archive.json")
        if any(x["end"] != end or x["iterations"] != STEP or x["threads"] != 20 or not x["native_store"] or x["frozen_value_decompressions"] != 0 for x in (f, b)):
            raise ValueError("timed runs do not match protocol")
        recovered = LAB / f"recover-{i}" / f"checkpoint-{end}"
        if load(recovered / "complete.json")["checkpoint_sha256"] != m["arena"]["blueprint_sha256"]:
            raise ValueError("wrong restored image")
        if load(LAB / f"materialize-{i}-process.json")["exit_code"] != 0:
            raise ValueError("reconstruction did not verify")
        for mode in ("full", "delta"):
            if load(LAB / (mode + "-process.json"))["floor_reached"]:
                raise ValueError("resource floor")
        full_parts = allocated_files(full_dir)
        delta_parts = allocated_files(inc_dir)
        full_size, delta_size = sum(full_parts.values()), sum(delta_parts.values())
        restored_full_size = sum(allocated_files(recovered).values())
        norm = 1e6 / STEP / GIB
        def times(x):
            batches = x["batches"]
            isolated = [v for v in batches if not v["global_discount"]]
            return dict(training_s=x["training_s"], rate=x["iteration_rate"], save_s=x["saving_s"],
                        audit_s=x["independent_live_audit_s"], visits=x["new_nodes"], batches=len(batches),
                        non_discount_batches_rate=sum(v["end"]-v["from"] for v in isolated)/sum(v["seconds"] for v in isolated),
                        discount_seconds=sum(v["seconds"] for v in batches if v["global_discount"]),
                        average_calls=x["average_trigger_calls"])
        table.append(dict(end=end, cases={"full":times(f),"delta":times(b)}, full_size=full_size,
                         compact_delta_size=delta_size, full_files=full_parts, delta_files=delta_parts,
                         ordinary_full_growth=full_size-parent, normalized_full_growth=(full_size-parent)*norm,
                         normalized_delta=delta_size*norm, normalized_net_saved=(full_size-parent-delta_size)*norm,
                         historical_saved_this_checkpoint=full_size-delta_size, parent_rows=m["arena"]["parent_rows"],
                         identical_model_full_allocated=restored_full_size,
                         identical_model_normalized_full_growth=(restored_full_size-recovered_parent)*norm,
                         identical_model_normalized_net_saved=(restored_full_size-recovered_parent-delta_size)*norm,
                         new_rows=m["arena"]["new_rows"], changed_old_counters=m["arena"]["changed_existing_counters"],
                         new_slots=m["arena"]["new_slots"], matched_restored_sha=m["arena"]["blueprint_sha256"],
                         includes_discount=any(k["global_discount"] for k in b["batches"])))
        parent = full_size
        recovered_parent = restored_full_size
    speed = {mode: 2*STEP/sum(v["cases"][mode]["training_s"] for v in table) for mode in ("full","delta")}
    core = {mode: sum(sum(k["end"]-k["from"] for k in load(LAB/mode/f"window-{i}.json")["batches"] if not k["global_discount"]) for i in (1,2)) /
            sum(sum(k["seconds"] for k in load(LAB/mode/f"window-{i}.json")["batches"] if not k["global_discount"]) for i in (1,2)) for mode in ("full","delta")}
    reports = {n:load(LAB/f"{n}-process.json") for n in ("full","delta","materialize-1","materialize-2","native-audit","resume","full-audit-1","full-audit-2","delta-audit-1","delta-audit-2") if (LAB/f"{n}-process.json").is_file()}
    result=dict(rows=table, initial_allocated=initial, ordinary_batch_rate=core,
                all_training_rates=speed, retained_history_saved=sum(v["historical_saved_this_checkpoint"] for v in table),
                rolling_two_full_minus_base_plus_deltas=sum(v["full_size"]-v["compact_delta_size"] for v in table)-initial,
                both_full_allocated=sum(v["full_size"] for v in table),
                both_deltas_allocated=sum(v["compact_delta_size"] for v in table), latest_only_growth=parent-initial,
                normalized_two_windows_mixed_net_saved=sum(v["normalized_net_saved"] for v in table)/2,
                checkpoint_only_writes=True, base_required=True, snapshot_count=0,
                source_after=proof, native_audit=verification, native_disposable_resume=resume_result,
                process_metrics=reports)
    save(LAB/"results.json",result)
    print(json.dumps(dict(speed=speed, ordinary=core, intervals=[(r["normalized_full_growth"],r["normalized_delta"],r["normalized_net_saved"]) for r in table])))


def extra_audits():
    for n, end in enumerate(ENDS,1):
        for arm, parent in (("full", LAB/"full"), ("delta", LAB/f"recover-{n}")):
            run_process(f"{arm}-audit-{n}", [EXE,"native-archive-audit-file", LAB/arm, n, parent/f"checkpoint-{end}"])

def cleanup_generated():
    import stat
    result = load(LAB/"results.json")
    if not result["native_audit"]["passed"] or result["native_disposable_resume"]["stages"]!=128:
        raise RuntimeError("verification incomplete")
    def plain(path):
        return path.is_relative_to(LAB) and path.resolve(strict=True)==path and not (path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    checkpoint_dirs = [(LAB/"full"/f"checkpoint-{n}") for n in ENDS]
    checkpoint_dirs += [LAB/f"recover-{i}"/f"checkpoint-{n}" for i,n in enumerate(ENDS,1)]
    checkpoint_dirs += [LAB/"recover-2"/f"checkpoint-{ENDS[-1]+128}"]
    scratch = LAB/"audit-scratch"
    store = scratch/"store"
    files, dirs = [], []
    evidence = LAB/"native-markers"
    evidence.mkdir(exist_ok=True)
    for cp in checkpoint_dirs:
        if not plain(cp) or set(f.name for f in cp.iterdir())!=NAMES:
            raise RuntimeError(f"unexpected checkpoint contents: {cp}")
        marker = cp/"complete.json"
        copy = evidence/(cp.parent.name+"-"+cp.name+".json")
        if not copy.exists():
            shutil.copyfile(marker,copy)
        if sha(copy)!=sha(marker):
            raise ValueError("marker copy differs")
        files.extend(cp.iterdir())
        dirs.append(cp)
    if not plain(store) or not plain(scratch) or {p.name for p in scratch.iterdir()}!={"store","v7-street-stats.bin","preflop-fill.bin"}:
        raise RuntimeError("unexpected native audit output")
    for p in store.iterdir():
        if not re.fullmatch(r"(disk-index-\d+-\d+|cells-\d+|street-(presence|words)-\d+)\.bin",p.name):
            raise RuntimeError(f"unrecognized scratch file {p}")
        files.append(p)
    files += [scratch/"v7-street-stats.bin",scratch/"preflop-fill.bin"]
    dirs += [store,scratch]
    if any(not p.is_file() or p.stat().st_nlink!=1 or not plain(p) for p in files):
        raise RuntimeError("refusing to remove linked, missing or unexpected file")
    total = sum(alloc(p) for p in files)
    for p in files:p.unlink()
    for p in dirs:p.rmdir()
    if not all((SRC/n).is_file() for n in NAMES):
        raise RuntimeError("missing source file")
    save(LAB/"cleanup.json",dict(temporary_files_removed=len(files),temporary_allocated_bytes_released=total,
        kept="compressed generations, all logs and raw timings, frozen source, native manifests and verifications",
        verified_source_after=result["source_after"]))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare","full","delta","materialize-1","materialize-2","audit","resume","summarise","extra-audits","tidy"])
    cmd = p.parse_args().action
    if cmd == "prepare":
        prepare()
    elif cmd in ("full","delta"):
        arm(cmd)
    elif cmd.startswith("materialize"):
        materialize(int(cmd[-1]))
    elif cmd == "audit":
        native_audit()
    elif cmd=="resume":
        resume()
    elif cmd=="summarise":
        summarise()
    elif cmd=="extra-audits":
        extra_audits()
    elif cmd=="tidy":
        cleanup_generated()
