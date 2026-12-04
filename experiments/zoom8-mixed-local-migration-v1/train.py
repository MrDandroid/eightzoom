"""Train and bind new mixed-depth average policies; never load the opponent judge."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "generated" / HERE.name
PREVIOUS = HERE.parent / "generated/zoom8-mixed-rank-training-dose-v1"
OPERATOR = ROOT / "verification/zoom8_selfplay/mixed_run.py"
RESTORE = ROOT / "learning/zoom8_mccfr/tests/mixed_resume.py"
NATIVE = BASE / "build/release/zoom8_mccfr.exe"
PROFILE = "zoom8-mixed-depth-v3"
STAGES = (262_144, 1_048_576, 4_194_304)
SEEDS = (11, 22, 33)
THREADS = 20
STORE_GB = 6


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(value, message):
    if not value:
        raise ValueError(message)


def publish(path, value):
    if path.is_file():
        check(read(path) == value, f"immutable record changed: {path}")
    else:
        with path.open("x", encoding="utf-8") as out:
            json.dump(value, out, indent=2, allow_nan=False)
            out.write("\n")


def allocated_bytes(path):
    if os.name != "nt":
        return path.stat().st_blocks * 512
    import msvcrt
    from ctypes import wintypes

    class FileStandardInfo(ctypes.Structure):
        _fields_ = [("allocation", ctypes.c_int64), ("logical", ctypes.c_int64),
                    ("links", wintypes.DWORD), ("pending_delete", ctypes.c_ubyte),
                    ("directory", ctypes.c_ubyte)]

    query = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    info = FileStandardInfo()
    with path.open("rb") as f:
        if not query(msvcrt.get_osfhandle(f.fileno()), 1, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
    return info.allocation


def footprint(directory):
    files = [p for p in directory.rglob("*") if p.is_file()]
    return {"files": len(files), "logical_bytes": sum(p.stat().st_size for p in files),
            "allocated_file_bytes": sum(allocated_bytes(p) for p in files)}


def method_config(config):
    # V3 has its own version ID and public representation. The remaining native training
    # schedule, layout stream, game, bucket files and action abstraction must match V2.
    common = {k:v for k, v in config.items() if k not in ("format", "mixed_depth")}
    common["mixed_depth"] = {k:v for k,v in config["mixed_depth"].items() if k != "representation"}
    return common


def stage_info(job, seed, n, initial):
    cfg_path = job / "checkpoints/config.json"
    cfg = read(cfg_path)
    old = PREVIOUS / f"seed-{seed}/checkpoints"
    check(cfg["format"] == PROFILE and cfg["seed"] == seed
          and method_config(cfg) == method_config(read(old / "config.json")), "training config mismatch")
    ck = job / "checkpoints" / f"checkpoint-{n}"
    mark = read(ck / "complete.json")
    old_mark = read(old / ck.name / "complete.json")
    policy = job / f"policy-{n}.bin"
    export = read(Path(str(policy) + ".export.json"))
    check(mark["iteration"] == n and mark["player_traversals"] == n*8 and mark["seed"] == seed
          and mark["rules"] == PROFILE and not (mark["teacher_used"] or mark["collisions"] or mark["full"])
          and mark["snapshot_count"] == n // cfg["snapshot_every"], f"invalid generation: {ck}")
    for name in ("last_layout_ticks", "next_layout_ticks"):
        check(mark[name] == old_mark[name] and len(mark[name]) == 8
              and all(10_000 <= x <= 60_000 for x in mark[name]), f"wrong public layout at {ck}")
    check(mark["config_sha256"] == sha(cfg_path) == export["config_sha256"]
          and mark["checkpoint_sha256"] == sha(ck / "blueprint.bin") == export["checkpoint_sha256"]
          and mark["snapshot_sha256"] == sha(ck / "snapshots.sum") == export["snapshot_sha256"]
          and export["mode"] == "average_or_uniform" and export["rules"] == PROFILE
          and export["iteration"] == n and export["seed"] == seed and export["policy_sha256"] == sha(policy),
          f"immutable training state or exported strategy failed validation: {policy}")
    sessions = [read(p) for p in job.glob("session-*.json")]
    matches = [s for s in sessions if s["initial"] == initial and s["requested"] == n
               and s["iteration"] == n and s["stop_reason"] == "target" and s["exitcode"] == 0]
    check(len(matches) == 1, f"missing unique native completion from {initial} to {n}")
    session = matches[0]
    check(mark["stage_iterations"] == n - initial and mark["stage_nodes"] == sum(mark["visits_by_street"]),
          f"iteration and decision counters disagree: {ck}")
    return {
        "session": session, "start_iteration": initial, "end_iteration": n,
        "player_traversals_during_stage": 8 * (n-initial), "decision_node_visits": mark["stage_nodes"],
        "street_visits": mark["visits_by_street"], "regret_updates_per_street": mark["regret_update_calls_by_street"],
        "infosets_at_end": mark["infosets"], "action_slots_at_end": mark["slots"],
        "snapshots_at_end": mark["snapshot_count"], "average_trigger_calls": mark["average_trigger_calls"],
        "checkpoint_bytes": (ck / "blueprint.bin").stat().st_size + (ck / "snapshots.sum").stat().st_size,
        "export_bytes": policy.stat().st_size, "policy_sha256": export["policy_sha256"],
        "marker_sha256": sha(ck / "complete.json"), "config_sha256": mark["config_sha256"],
        "last_layout_ticks": mark["last_layout_ticks"], "next_layout_ticks": mark["next_layout_ticks"]
    }


def train(out, native, protocol, expected, smoke):
    check(sha(protocol) == expected, "wrong preregistered experiment")
    old = read(PREVIOUS / "seed-11/checkpoints/config.json")
    buckets = Path(old["buckets"])
    check(all(sha(buckets/name) == h for name,h in old["bucket_hashes"].items()), "card tables changed")
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "identities.json"
    check(lock.is_file() or not any(out.iterdir()), "new training requires an empty or identically bound directory")
    identity = {"protocol_sha256": expected, "profile": PROFILE, "seeds": list(SEEDS), "stages": list(STAGES),
                "planned": STAGES[-1], "threads": THREADS, "store_gb_decimal": STORE_GB,
                "trainer_sha256": sha(native), "operator_sha256": sha(OPERATOR),
                "trainer_driver_sha256": sha(Path(__file__)), "buckets_sha256": old["bucket_hashes"]}
    publish(lock, identity)
    recovery = out / "recovery"
    if not (recovery / "receipt.json").is_file():
        subprocess.run([sys.executable, "-B", RESTORE, native, buckets, recovery, "--variant", "4"], check=True)
    restored = read(recovery / "receipt.json")
    check(restored["native_sha256"] == identity["trainer_sha256"] and restored["profile"] == PROFILE
          and restored["matched_continuous_and_resumed"] == ["raw", "sums", "policy"], "restoration gate failed")
    if smoke:
        return
    binding = {"planned_iterations": STAGES[-1], "early_iteration": STAGES[1], "late_iteration": STAGES[-1],
               "profile": PROFILE, "trainer_sha256": identity["trainer_sha256"], "seeds": {}}
    receipts = {}
    for seed in SEEDS:
        job = out / f"seed-{seed}"
        row = {"config": str(job/"checkpoints/config.json")}
        receipts[str(seed)] = {}
        for initial,n in zip((0,*STAGES[:-1]),STAGES):
            policy = job/f"policy-{n}.bin"
            if not (job/f"checkpoints/checkpoint-{n}/complete.json").is_file():
                print(f"Training mixed V3 seed {seed}: {initial:,} -> {n:,}",flush=True)
                subprocess.run([sys.executable,"-B",OPERATOR,"train","--profile","v3","--trainer",native,
                                "--run",job,"--buckets",buckets,"--seed",str(seed),"--planned",str(STAGES[-1]),
                                "--target",str(n),"--threads",str(THREADS),"--store-gb",str(STORE_GB)],check=True)
            if not policy.is_file():
                subprocess.run([sys.executable,"-B",OPERATOR,"export","--trainer",native,
                                "--run",job,"--iteration",str(n),"--output",policy],check=True)
            receipt = stage_info(job, seed, n, initial)
            publish(job/f"stage-{n}.json", receipt)
            receipts[str(seed)][str(n)] = receipt
            row[str(n)] = str(policy)
        row.update(early=row[str(STAGES[1])], late=row[str(STAGES[-1])])
        binding["seeds"][str(seed)] = row
    publish(out/"bind.json", binding)
    resources = {"bind_sha256":sha(out/"bind.json"), "identities":identity, "seeds":receipts,
                 "resume_verification":restored, "seed_directory_footprints":{str(s):footprint(out/f"seed-{s}") for s in SEEDS},
                 "notes":"Native process CPU time / RSS sampled every 0.3s, CPU time can slightly undercount. Training iteration has eight player traversals with branched decision nodes; complete terminal hand count is not recorded by the native training process. Footprints are final retained per-seed file allocations, excluding buckets, build, engineering fixture and evaluation."}
    publish(out/"resources.json", resources)
    print(f"Verified nine original average policies and three final recovery checkpoints: {out/'bind.json'}",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trainer",type=Path,default=NATIVE)
    p.add_argument("--out",type=Path,default=BASE/"train")
    p.add_argument("--protocol",type=Path,default=HERE/"protocol.json")
    p.add_argument("--protocol-sha256",required=True)
    p.add_argument("--resume-proof-only",action="store_true")
    args=p.parse_args()
    train(args.out.resolve(),args.trainer.resolve(),args.protocol.resolve(),args.protocol_sha256,args.resume_proof_only)
