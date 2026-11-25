"""Same-trajectory corrected-average continuation; no old artifact writes.

Commands: freeze, train, judge. Run from the repository root. Immutable job logs
and bundle markers permit inspection after interruption; they never imply that
an exited process is still running. Training is serial and does not use Teacher.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from . import jobs
from .campaign import sha
from .headroom_resume import hidden_jobs

GIB = 1024**3
ROOT = Path(os.environ.get("ZOOM8_CONTINUATION_ROOT", str(
    Path.home()/".codex/outputs/eightzoom-average-continuation-v1")))
LOGS = Path("experiments/generated/zoom8-average-continuation-runtime")
OLD_LOGS = Path("experiments/generated/zoom8-average-v2/runtime")
PARENT = jobs.ROOT/"average-correction-v1/pilot"
BUCKETS = Path("E:/eightzoom-real-v1-20261124/buckets-200")
TARGET = Path("experiments/generated/zoom8-average-continuation-target").resolve()
EXE = TARGET/"release/zoom8_average_v2.exe"
JUDGE = Path("experiments/generated/sharingan-training-v1/target/release/evaluate.exe").resolve()


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, data):
    with path.open("x", encoding="utf8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def unique_bytes(root=ROOT):
    identities = set()
    total = 0
    for path in root.rglob("*"):
        try:
            if not path.is_file():
                continue
            s = path.stat()
        except FileNotFoundError:
            continue
        key = (s.st_dev, s.st_ino)
        if key not in identities:
            identities.add(key)
            total += s.st_size
    return total


def protection_reason(free_c, new_bytes, stop=False):
    if stop:
        return "stop_requested"
    if free_c < 64*GIB:
        return "C_free_below64GiB"
    if new_bytes > 64*GIB:
        return "new_unique_logical_bytes_above64GiB"
    return None


def spent():
    # Both engineering reservations plus all guarded old/new child wall time.
    total = 600
    for folder in (OLD_LOGS, LOGS):
        if not folder.is_dir():
            raise RuntimeError(f"Missing job accounting directory: {folder}")
        for suffix in (".stdout.log", ".stderr.log", ".resources.jsonl"):
            for evidence in folder.glob("*"+suffix):
                name = evidence.name.removesuffix(suffix)
                if not (folder/(name+".result.json")).is_file():
                    raise RuntimeError(f"Missing wall time for interrupted job: {evidence}")
        for path in folder.glob("*.result.json"):
            wall = read(path)["wall_seconds"]
            if not math.isfinite(wall) or wall < 0:
                raise RuntimeError(f"Invalid job wall time: {path}")
            total += wall
    return total


def guard():
    return protection_reason(psutil.disk_usage(ROOT.anchor).free,
                             unique_bytes(), (ROOT/"STOP").exists())


def run(name, command, seconds, environment=None):
    LOGS.mkdir(parents=True, exist_ok=True)
    if (LOGS/(name+".result.json")).exists():
        raise FileExistsError(name)
    # Allow for the 0.5s monitor poll, process-tree termination and final sample.
    remaining = 7200-spent()-10
    if remaining <= 30:
        return dict(exit_code=None, stop_reason="shared_compute_budget_exhausted")
    reason = guard()
    if reason:
        return dict(exit_code=None, stop_reason=reason)
    owned = None

    def observe(proc):
        nonlocal owned
        owned = proc

    jobs.LOGS = LOGS  # jobs.ROOT stays on E: for its E>=500GiB protection.
    with hidden_jobs(on_spawn=observe):
        try:
            return jobs.job(name, command, min(seconds, remaining), environment,
                            resource_guard=guard)
        except BaseException:
            if owned is not None and owned.poll() is None:
                jobs.ProcessTree(owned).stop()
                owned.wait(timeout=5)
            raise


def check_digest(path, expected):
    if sha(path) != expected:
        raise RuntimeError(f"SHA256 mismatch: {path}")
    return expected


def prior_judge_sha():
    expected = read(OLD_LOGS/"pilot-native-judge.result.json")["executable_sha256"]
    return check_digest(JUDGE, expected)


def verify_buckets(expected):
    names = {"meta.txt", "flop.u16", "turn.u16", "river.u16"}
    if set(expected) != names:
        raise RuntimeError("Incomplete bucket file identity")
    for name in sorted(names):
        check_digest(BUCKETS/name, expected[name])
    return expected


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    original = read(jobs.ROOT/"average-correction-v1/pilot-freeze.json")
    old_exe = Path("experiments/generated/zoom8-average-v2-target/release/zoom8_average_v2.exe")
    assert sha(old_exe) == original["binary_sha256"]
    parents = {}
    bucket_hashes = None
    judge_sha = prior_judge_sha()
    for seed in (11, 22, 33):
        run_dir = PARENT/f"seed-{seed}"
        cp = run_dir/"checkpoint-50000"
        m = read(cp/"complete.json")
        check_digest(run_dir/"config.json", m["config_sha256"])
        config = read(run_dir/"config.json")
        if (m["boundary"] != 50000 or config["seed"] != seed
                or m["bucket_sha256"] != config["bucket_sha256"]):
            raise RuntimeError(f"Inconsistent parent identity for seed {seed}")
        if bucket_hashes is None:
            bucket_hashes = verify_buckets(config["bucket_sha256"])
        elif config["bucket_sha256"] != bucket_hashes:
            raise RuntimeError(f"Different bucket files for seed {seed}")
        # Native continuation repeats full checks before loading; binding the
        # immutable parent manifest here freezes its entire declared file set.
        parents[str(seed)] = dict(path=str(run_dir), manifest_sha256=sha(cp/"complete.json"),
                                  config_sha256=m["config_sha256"], files=m["files"])
    write_new(ROOT/"freeze.json", dict(
        format="zoom8-corrected-average-continuation-freeze-v1", created_epoch=time.time(),
        source_base="1546a9a723164b402de92473aa0a08a4376052a7", parents=parents,
        seeds=[11, 22, 33], checkpoints=[75000, 100000], original_binary_sha256=sha(old_exe),
        binary_sha256=sha(EXE), judge_sha256=judge_sha, bucket_sha256=bucket_hashes,
        source_sha256={str(p): sha(p) for p in sorted(Path("learning/zoom8_average_v2").rglob("*")) if p.is_file()},
        controller_sha256=sha(Path(__file__)),
        training="Same native config bytes, primary RNG, full corrected average every1000 and post snapshots every10000; no reset or altered weights.",
        limits=dict(shared_old_new_child_wall_seconds=7200, total_reserved_development_seconds=600,
                    available_ram_min=4*GIB, C_free_min=64*GIB, E_free_min=500*GIB,
                    new_unique_logical_bytes_max=64*GIB, process_tree_rss_max=20*GIB),
        escalation="All seeds75000 first. Attempt100000 in11,22,33 order only if host available>=max75000 sampledRSS+6GiB and Cfree>=80GiB; stop escalation on any failed job. Common target is the highest fully published stage of all3, chosen before outcomes.",
        quality=[dict(name="reused-development", clusters=512, deck_seed=6070611),
                 dict(name="new-development", clusters=2048, deck_seed=6072633)],
        quality_scope="Paired independent full-deal clusters across fields/seats/seeds, synthetic only; not formal blindtest or promotion.",
        no_paid_services=True, no_teacher=True, automatic_beyond100000=False))


def verify_frozen():
    frozen = read(ROOT/"freeze.json")
    check_digest(EXE, frozen["binary_sha256"])
    check_digest(JUDGE, frozen["judge_sha256"])
    assert sha(Path(__file__)) == frozen["controller_sha256"]
    for name, h in frozen["source_sha256"].items():
        assert sha(Path(name)) == h, name
    for parent in frozen["parents"].values():
        path = Path(parent["path"])
        check_digest(path/"checkpoint-50000/complete.json", parent["manifest_sha256"])
        check_digest(path/"config.json", parent["config_sha256"])
    return frozen


def completed(seed, stage):
    path = ROOT/f"seed-{seed}/checkpoint-{stage}/complete.json"
    return path.exists() and read(path)["boundary"] == stage


def train():
    frozen = verify_frozen()
    terminal = None
    attempted = []
    for stage in (75000, 100000):
        if stage == 100000:
            previous = [read(LOGS/f"train-{s}-75000.result.json") for s in frozen["seeds"]]
            peak = max(r["sampled_peak_rss"] for r in previous)
            if (psutil.virtual_memory().available < peak+6*GIB
                    or psutil.disk_usage(ROOT.anchor).free < 80*GIB):
                terminal = "100000_preflight_headroom_insufficient"
                break
        for seed in frozen["seeds"]:
            directory = ROOT/f"seed-{seed}"
            command = [EXE, "continue", "--seed", str(seed), "--buckets", BUCKETS,
                       "--parent-run", PARENT/f"seed-{seed}", "--out-dir", directory,
                       "--target", str(stage), "--seconds", "1800"]
            if stage != 75000:
                command.append("--resume")
            result = run(f"train-{seed}-{stage}", command, 1815, {"RAYON_NUM_THREADS": "1"})
            attempted.append(dict(seed=seed, target=stage, **result))
            if result["exit_code"] != 0 or result["stop_reason"] or not completed(seed, stage):
                terminal = result["stop_reason"] or "native_failure_or_incomplete_checkpoint"
                break
        if terminal:
            break
    common = max([50000]+[t for t in (75000, 100000)
                          if all(completed(s, t) for s in frozen["seeds"])])
    write_new(ROOT/"training-result.json", dict(common_completed_stage=common,
        termination=terminal or "target_completed", attempted=attempted,
        shared_wall_seconds_with_reservations=spent(), unique_new_logical_bytes=unique_bytes()))


def judge_models(frozen, common, clusters):
    if common not in (75000, 100000) or clusters not in (512, 2048):
        raise ValueError("Unexpected common training stage or evaluation deck")
    stages = [50000, 75000, 100000] if common == 100000 and clusters == 512 else [50000, common]
    models = []
    for stage in stages:
        for seed in frozen["seeds"]:
            parent = frozen["parents"][str(seed)]
            directory = Path(parent["path"]) if stage == 50000 else ROOT/f"seed-{seed}"
            complete = directory/f"checkpoint-{stage}/complete.json"
            if stage == 50000:
                check_digest(complete, parent["manifest_sha256"])
            manifest = read(complete)
            files = manifest["files"]
            if (manifest["boundary"] != stage or manifest["config_sha256"] != parent["config_sha256"]
                    or manifest["bucket_sha256"] != frozen["bucket_sha256"]
                    or (stage == 50000 and files != parent["files"])):
                raise RuntimeError(f"Incompatible evaluation manifest: {complete}")
            model = directory/f"average-{stage}.bin"
            meta = model.with_suffix(".bin.meta.json")
            check_digest(model, files["average.bin"])
            check_digest(meta, files["average.bin.meta.json"])
            side = read(meta)
            if (side["model_sha256"] != files["average.bin"] or side["iteration"] != stage
                    or side["config_sha256"] != manifest["config_sha256"]
                    or side["bucket_sha256"] != manifest["bucket_sha256"]
                    or side["inference_only"] is not True):
                raise RuntimeError(f"Incompatible evaluation sidecar: {meta}")
            models.append(model)
    return models


def judge():
    frozen = verify_frozen()
    common = read(ROOT/"training-result.json")["common_completed_stage"]
    if common == 50000:
        raise RuntimeError("No new common complete stage; no misleading strength comparison")
    for dataset in frozen["quality"]:
        verify_buckets(frozen["bucket_sha256"])
        models = judge_models(frozen, common, dataset["clusters"])
        name = dataset["name"]
        native = ROOT/(name+".jsonl")
        result = run("judge-"+name, [JUDGE, PARENT/"seed-11/config.json", BUCKETS,
            str(dataset["clusters"]), str(dataset["deck_seed"]), native, *models], 600,
            {"RAYON_NUM_THREADS": "1", "ZOOM8_UNKNOWN_POLICY": "uniform"})
        if result["exit_code"] != 0 or result["stop_reason"]:
            raise RuntimeError("judge stopped; preserve raw partial evidence")
        result = run("score-"+name, [sys.executable, "-m", "verification.zoom8_selfplay.score",
            native, ROOT/(name+"-results.json"), "--summary-only"], 180)
        if result["exit_code"] != 0 or result["stop_reason"]:
            raise RuntimeError("scoring stopped")


if __name__ == "__main__":
    {"freeze": freeze, "train": train, "judge": judge}[sys.argv[1]]()
