"""Repeat the 20k–52k Windows timing with the current trainer and the pinned Sharingan CLI."""
import argparse
import json
from pathlib import Path
import runpy
import shutil
import statistics
import struct
import sys
import tempfile
import zipfile

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from verification.zoom8_selfplay import live_training as live
from verification.zoom8_selfplay.profile_mature_batches import measure_continuation
from verification.zoom8_selfplay.checkpoint_cycle_bench import digest
from verification.zoom8_selfplay.capacity import checkpoint_shape

PREVIOUS = ROOT / "experiments/zoom8-sharingan-production-compare-v1"
SHA = runpy.run_path(str(PREVIOUS / "sharingan/run.py"))
ZOOM = runpy.run_path(str(PREVIOUS / "zoom8/run.py"))
START, END = ZOOM["START"], ZOOM["END"]
ARMS = ("legacy_args", "sharingan", "finite", "equal_counts")
ORDERS = [ARMS, ("finite", "equal_counts", "sharingan", "legacy_args"),
          ("equal_counts", "legacy_args", "finite", "sharingan")]


def header(path):
    with Path(path).open("rb") as f:
        magic, count = struct.unpack("<8sQ", f.read(16))
    return {b"PLSA1\0\0\0": 16, b"PLSA2\0\0\0": 64}[magic], count


def zoom(arm, folder, logs):
    source = ZOOM["SOURCE"]
    parent = live.read(source)
    arena, index = parent["runtime_allocation_slots"], parent["runtime_index_max_infosets"]
    prior = parent["raw_proofs"][str(START)]
    infosets, _ = checkpoint_shape(prior["path"])
    protocol = dict(workers=20, capacity=dict(allocation_slots=arena, index_max_infosets=index,
                    planned_bytes=12*arena + 16*max(16, index*10//7) + 4*live.GIB, source_infosets=infosets))
    horizon = {"legacy_args": None, "finite": END, "equal_counts": 230_400}[arm]
    flags = ["--postflop-horizon", str(horizon)] if horizon else []
    if arm == "equal_counts":
        flags.append("--checkpoint-on-postflop-average")
    directory = folder / "model"
    profile = measure_continuation(live.SHA_AVERAGE_EXE, directory, protocol, source, ZOOM["SOURCE_SHA"],
                                   END-START, flags)
    raw = directory / "batches.jsonl"
    events = [json.loads(line) for line in raw.read_bytes().splitlines()]
    logged_folds = [r["boundary"] for r in events if r.get("event") == "postflop-averaging" and r["boundary"] > START]
    if horizon is None:
        logged_folds = [r["boundary"] for r in events if r.get("event") == "batch-profile" and r["average_fold_s"] > 0]
    if arm == "finite":
        expected = list(range(20_800, END+1, 800))
    elif arm == "equal_counts":
        expected = list(range(24_000, END+1, 4_000))
    else:
        expected = [30_000, 40_000, 50_000]
    saves = [r["boundary"] for r in events if r.get("event") == "live-checkpoint"]
    frames = [r["boundary"] for r in events if r.get("event") == "incremental-history-frame"]
    if logged_folds != expected or saves != (expected if arm == "equal_counts" else [END]):
        raise ValueError(f"unexpected schedule: {logged_folds}, {saves}")
    if frames != list(range(START+1000, END+1, 1000)):
        raise ValueError("incomplete preflop history")
    _, initial = header(parent["post_sums"]["path"])
    for n in saves:
        saved = live.read(directory/f"manifest-{n}.json")
        previous = str(parent["completed_boundary"])
        if saved["parent_raw_sha256"] != parent["raw_proofs"][previous]["sha256"]:
            raise ValueError("checkpoint parent mismatch")
        parent = saved
    end_files = [saved["raw_proofs"][str(END)], saved["post_sums"], saved["storage_archive"]]
    if any(digest(Path(r["path"])) != r["sha256"] for r in end_files):
        raise ValueError("invalid final checkpoint payload")
    bits, final = header(saved["post_sums"]["path"])
    if (saved != live.read(directory/"manifest.json") or saved["runtime_workers"] != 20 or saved["seed"] != 11
            or final != initial+len(expected) or bits != (16 if horizon else 64)):
        raise ValueError("invalid publication or average format/count")
    shutil.copyfile(raw, logs/"batches.jsonl")
    shutil.copyfile(directory/"batches.stdout", logs/"receipt.json")
    times = profile["measured"]["phases_seconds"]
    return dict(wall_s=profile["measured"]["wall_seconds"], core_s=profile["phases"]["traversal_s"],
                training_incl_averages_s=times["training"], checkpoint_s=times["saving_checkpoint"],
                fold_s=profile["phases"]["average_fold_s"], nodes=profile["nonterminal_nodes"],
                nodes_per_core_s=profile["nonterminal_nodes_per_traversal_second"], full_saves=len(saves),
                new_folds=len(expected), player_traversals=8*(END-START), peak_rss=profile["measured"]["peak_working_set"],
                preflop_frames=len(frames), initial_folds=initial, final_folds=final, bits=bits,
                fold_at=expected, save_at=saves, horizon=horizon, profile=profile,
                final_hashes=[r["sha256"] for r in end_files])


def sharingan(exe, folder, logs):
    p = SHA["run"](exe, 11, folder, logs)
    if p["source_manifest_sha256"] != live.read(PREVIOUS/"sharingan/measured/runs.json")[0]["source_manifest_sha256"]:
        raise ValueError("unexpected Sharingan parent checkpoint")
    times = p["times"]
    return dict(wall_s=p["wall_seconds"], core_s=times["core_seconds"],
                training_incl_averages_s=times["excluding_all_full_checkpoints"], checkpoint_s=times["checkpoint_seconds"],
                fold_s=times["fold_seconds"], nodes=p["stage_nodes"], nodes_per_core_s=p["stage_nodes"]/times["core_seconds"],
                full_saves=8, new_folds=p["after"]["postflop_folds"]-p["before"]["postflop_folds"],
                player_traversals=6*(END-START), peak_rss=p["peak_working_set"], profile=p)


def run(output, exe):
    scratch = ROOT/"experiments/generated"
    output.mkdir(exist_ok=False, parents=True)
    if digest(live.SHA_AVERAGE_EXE) != live.read(live.SHA_AVERAGE_RELEASE)["train_growth.exe"]:
        raise ValueError("unexpected eightzoom release")
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work = Path(tmp)
        if exe is None:
            exe = SHA["build"](work)
        SHA["provenance"](work)
        inputs = live.read(work/"inputs.json")
        if inputs != live.read(PREVIOUS/"sharingan/measured/inputs.json"):
            raise ValueError("Sharingan sources or buckets differ from original comparison")
        inputs["config"]["seeds"] = [11]
        runs = []
        result = dict(start=START, end=END, workers=20, seed=11, hardware_threads=psutil.cpu_count(),
                      physical_ram_bytes=psutil.virtual_memory().total, order=ORDERS, sharingan_inputs=inputs, runs=runs)
        with zipfile.ZipFile(output/"native-logs.zip", "x", compression=zipfile.ZIP_DEFLATED) as bundle:
            for repeat, order in enumerate(ORDERS, 1):
                for arm in order:
                    name = f"r{repeat}-{arm}"
                    logs = work/name
                    logs.mkdir()
                    with tempfile.TemporaryDirectory(dir=work) as tmp_model:
                        model = Path(tmp_model)
                        row = sharingan(exe, model, logs) if arm == "sharingan" else zoom(arm, model, logs)
                    for log in logs.iterdir():
                        bundle.write(log, f"{name}/{log.name}")
                    runs.append(dict(repeat=repeat, arm=arm, **row))
                    SHA["save"](output/"measured.json", result)
                    print(name, round(row["wall_s"], 3), "s", flush=True)
        fields = ("wall_s", "core_s", "training_incl_averages_s", "checkpoint_s", "fold_s",
                  "nodes", "nodes_per_core_s", "full_saves", "new_folds", "peak_rss")
        result["medians"] = {arm:{field:statistics.median(r[field] for r in runs if r["arm"] == arm)
                                  for field in fields} for arm in ARMS}
        SHA["save"](output/"measured.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the JSON and native logs")
    parser.add_argument("--executable", type=Path, help="existing instrumented Sharingan build from the pinned helper")
    args = parser.parse_args()
    run(args.output.resolve(), args.executable.resolve() if args.executable else None)
