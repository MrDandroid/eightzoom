"""Run the shipped Windows trainer on isolated copies of existing checkpoint manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from verification.zoom8_selfplay import live_training as live
from verification.zoom8_selfplay.checkpoint_cycle_bench import digest, measure
from verification.zoom8_selfplay.score import read_state
from verification.zoom8_selfplay.timed_checkpoint_smoke import stage

GENERATED = ROOT / "experiments/generated"
RELEASE = Path(__file__).resolve().parent / "windows-x64"
SMALL = live.OUTPUTS / "zoom8-history-validation-1796221423564348500/deterministic-wide-disk/manifest-20000.json"
MATURE = GENERATED / "zoom8-sharingan-production-latest-2009k-verified/manifest-2041000.json"
HORIZON = 183_000_000_000


def decoded(path):
    """Canonical digest over coverage and all values, independent of their stored width."""
    with Path(path).open("rb") as stream:
        magic, count = struct.unpack("<8sQ", stream.read(16))
        width = {b"PLSA1\0\0\0": 2, b"PLSA2\0\0\0": 8}[magic]
        header = stream.read(count * 8 + 8)
        slots, = struct.unpack("<Q", header[-8:])
        sha = hashlib.sha256(header)
        remaining = slots
        while remaining:
            chunk = min(remaining, 1 << 18)
            data = stream.read(chunk * width)
            if len(data) != chunk * width:
                raise ValueError("incomplete sum payload")
            sha.update(np.frombuffer(data, dtype=f"<u{width}").astype("<u8", copy=False))
            remaining -= chunk
        if stream.read(1):
            raise ValueError("extra sum payload")
    return dict(folds=count, slots=slots, bytes=Path(path).stat().st_size,
                bits=width * 8, decoded_sha256=sha.hexdigest())


def advance(directory, dest, target, exe, horizon=None, mature=False):
    fresh = not (directory / "manifest.json").exists()
    parent = {"completed_boundary": 0} if fresh else live.read(directory / "manifest.json")
    start = parent["completed_boundary"]
    command = [exe, "--temporal", "--disk-history",
               "--buckets", live.BUCKETS, "--live-stop", directory / "STOP",
               "--out-dir", directory, "--seed", "11", "--threads", "1",
               "--seconds", "1800", "--target", str(target)]
    if not fresh:
        command.extend(["--resume", "--rolling", "--resident-checkpoint-seconds", "1800"])
    if mature:
        # Same geometry in both arms. Enough headroom for the one new batch.
        command.extend(["--allocation-slots", "923000000", "--index-infosets", "291000000",
                        "--live-memory-bytes", str(live.continuous_budget())])
    if horizon is not None:
        command.extend(["--postflop-horizon", str(horizon)])
    timing = measure([str(x) for x in command], dest, start, target)
    child = live.read(directory / f"manifest-{target}.json")
    parent_sha = None if fresh else parent["raw_proofs"][str(start)]["sha256"]
    if child != live.read(directory / "manifest.json") or child.get("parent_raw_sha256") != parent_sha:
        raise ValueError("invalid published lineage")
    sums = child["post_sums"]
    if digest(Path(sums["path"])) != sums["sha256"]:
        raise ValueError("invalid sums checksum")
    return dict(start=start, target=target, sums=decoded(sums["path"]), timing=timing,
                raw_sha256=child["raw_proofs"][str(target)]["sha256"],
                schedule=child.get("postflop_schedule"))


def evaluate(directory, dest):
    export = directory / "verified-export"
    subprocess.run([RELEASE / "evaluate_growth.exe", directory / "manifest.json", live.BUCKETS,
                    "1", "1", export, "--live-checkpoint", "--export-post-average"], check=True)
    records, weights = read_state(export / "average.bin")
    policy = dict(infosets=len(records), weights=len(weights),
                  key_layout_sha256=hashlib.sha256(np.sort(records, order="key")).hexdigest(),
                  weights_sha256=hashlib.sha256(weights).hexdigest())
    del records, weights
    subprocess.run([RELEASE / "evaluate_growth.exe", directory / "manifest.json", live.BUCKETS,
                    "4", "87654321", dest, "--live-checkpoint"], check=True)
    rows = [json.loads(line) for line in dest.read_text().splitlines()]
    stats = next(r for r in rows if r["type"] == "summary")
    clusters = [r for r in rows if r["type"] == "cluster"]
    if (len(clusters) != 12 or stats["complete_hands"] != 96 or not rows[-1]["unchanged_after_evaluation"]
            or stats["illegal_count"] or stats["conservation_failures"]):
        raise ValueError("evaluation integrity failure")
    return dict(export=policy, hands=stats["complete_hands"], queries=stats["counts"],
                returns=[(r["returns_ticks"], r["rake_ticks"]) for r in clusters])


def run(mode, out):
    out = out.resolve()
    if not out.is_relative_to(GENERATED.resolve()):
        raise ValueError("write the measurement into a new scratch directory in experiments/generated")
    out.mkdir(parents=True, exist_ok=False)
    mature = mode.startswith("mature")
    source = MATURE if mature else SMALL
    pinned = ("2e52bc9e41ab3f39c77af581e6055b3c70e1df0f99b612661c40f23459e3768f" if mature else
              "a650ff754fe99e8c4174a38085a084c1693e7b4f80f1a12d9fbfad6317868570")
    if digest(source) != pinned:
        raise ValueError("frozen source mismatch")
    result = dict(source_sha256=pinned, checks={})
    frozen = decoded(live.read(source)["post_sums"]["path"])
    for name in ([mode] if mature else ["legacy", "compact", "short", "resume", "fresh"]):
        legacy = name in ("legacy", "mature-legacy")
        exe = live.FOLD_CHECKPOINT_EXE if legacy else RELEASE / "train_growth.exe"
        target = 2_042_000 if mature else (26_000 if name in ("short", "resume") else 21_000)
        if name == "fresh":
            target = 2_000
        horizon = None if legacy else (target if name in ("short", "resume", "fresh") else HORIZON)
        if shutil.disk_usage(out).free < 50 * live.GIB + 2 * live.checkpoint_disk_reserve(live.read(source)):
            raise RuntimeError("insufficient disk headroom")
        with tempfile.TemporaryDirectory(dir=out, prefix=name + "-") as scratch:
            directory = Path(scratch) / "model"
            if name != "fresh":
                stage(source, directory)
            if name == "resume":
                advance(directory, out / "prefix", 23_000, exe, horizon)
            case = advance(directory, out / name, target, exe, horizon, mature)
            case["exe_sha256"] = digest(exe)
            if name in ("legacy", "compact") or mature:
                if case["sums"]["decoded_sha256"] != frozen["decoded_sha256"]:
                    raise ValueError("previous averages changed in a batch without a fold")
            elif name == "fresh" and case["sums"]["folds"] != 7:
                raise ValueError("expected seven folds at 800, 1000, ..., 2000")
            elif case["sums"]["folds"] <= frozen["folds"]:
                raise ValueError("short schedule produced no new samples")
            if case["sums"]["bits"] != (64 if legacy else 16):
                raise ValueError("wrong physical checkpoint encoding")
            if not mature:
                case["evaluation"] = evaluate(directory, out / (name + "-hands.jsonl"))
            result["checks"][name] = case
        live.atomic(out / "result.json", result)
        print(name, case["sums"], "RSS", case["timing"]["peak_working_set"], flush=True)
    if not mature:
        for left, right in [("legacy", "compact"), ("short", "resume")]:
            a, b = (result["checks"][k] for k in [left, right])
            if a["raw_sha256"] != b["raw_sha256"] or a["sums"]["decoded_sha256"] != b["sums"]["decoded_sha256"] or a["evaluation"] != b["evaluation"]:
                raise ValueError(f"mismatched raw state, accumulated action values or replay between {left} and {right}")
    if digest(source) != pinned:
        raise ValueError("frozen source changed")
    result["passed"] = True
    live.atomic(out / "result.json", result)


def summary(small, baseline, compact):
    reports = [json.loads((p / "result.json").read_text()) for p in (small, baseline, compact)]
    if not all(r["passed"] for r in reports):
        raise ValueError("a required check has not passed")
    a, b = reports[1]["checks"]["mature-legacy"], reports[2]["checks"]["mature-compact"]
    if (reports[1]["source_sha256"] != reports[2]["source_sha256"] or
            (a["raw_sha256"], a["sums"]["decoded_sha256"]) != (b["raw_sha256"], b["sums"]["decoded_sha256"])):
        raise ValueError("mature runs disagree")
    def metrics(case):
        timing = case["timing"]
        return dict(start=case["start"], target=case["target"], **case["sums"],
                    raw_sha256=case["raw_sha256"], executable_sha256=case["exe_sha256"],
                    peak_working_set_bytes=timing["peak_working_set"],
                    elapsed_seconds=timing["wall_seconds"])
    cases = {}
    for name, case in reports[0]["checks"].items():
        cases[name] = {**metrics(case), **case["evaluation"]["export"],
                       "evaluated_hands": case["evaluation"]["hands"]}
    return dict(workers=1, mature_source_sha256=reports[1]["source_sha256"], mature_legacy=metrics(a),
                mature_compact=metrics(b), small_source_sha256=reports[0]["source_sha256"], small=cases,
                identical_mature_raw_and_all_inherited_sums=True,
                identical_small_migration_and_split_run_exports_and_hand_returns=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for mode in ("small", "mature-legacy", "mature-compact"):
        modes.add_parser(mode).add_argument("out", type=Path)
    report = modes.add_parser("report")
    for arg in ("small", "baseline", "compact"):
        report.add_argument(arg, type=Path)
    args = cli.parse_args()
    if args.mode == "report":
        print(json.dumps(summary(args.small, args.baseline, args.compact), indent=2))
    else:
        run(args.mode, args.out)
