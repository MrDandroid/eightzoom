"""Exercise V6 training, restart and inference and audit the exported choices independently.

Run as python -m verification.zoom8_selfplay.formal_fill_smoke --help.
The two one-thread runs span two real preflop recording passes, with one on
each side of the restart. The old released V6 is a same-rule, no-fill control.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

import numpy as np
import psutil

from .formal_smoke import canonical_policy, digest, read
from .score import read_snapshots
from .verify_preflop_recording_ab import Table, weights


LEGACY_SHA = "265a58d27e3eb99e657319665c22979085387accd218f0c41edad8ceaa85595d"
FIRST = 10_511
LAST = 20_500


def load_ledger(checkpoint):
    path = checkpoint / "preflop-fill.bin"
    assert digest(path) == read(checkpoint / "complete.json")["preflop_fill_sha256"]
    with path.open("rb") as fp:
        magic, count = struct.unpack("<8sQ", fp.read(16))
        assert magic == b"Z8FILL1\0" and path.stat().st_size == 16 + 16 * count
        entries = np.fromfile(fp, dtype="<u8").reshape((-1, 2))
    assert len(entries) > 0 and np.all(entries[1:, 0] > entries[:-1, 0])
    assert np.all(entries[:, 1] > 0)
    return entries


def audit(checkpoint, policy, legacy_policy=None):
    raw = Table(checkpoint / "blueprint.bin")
    exported = Table(policy)
    assert np.array_equal(raw.rows, exported.rows)
    assert np.unique(raw.rows["key"]).size == len(raw.rows)
    marker = read(checkpoint / "complete.json")
    meta = read(Path(str(policy) + ".export.json"))
    assert digest(raw.path) == marker["checkpoint_sha256"] == meta["checkpoint_sha256"]
    sums_path = checkpoint / "snapshots.sum"
    assert digest(sums_path) == marker["snapshot_sha256"] == meta["snapshot_sha256"]
    assert digest(policy) == meta["policy_sha256"]
    assert marker["preflop_fill_sha256"] == meta["preflop_fill_sha256"]
    assert marker["rules"] == meta["rules"] == "zoom8-mixed-depth-v6"
    assert marker["mixed_depth"]["rake_cap_bb"] == 5 and not marker["mixed_depth"]["rake_preflop"]
    assert not marker["collisions"] and not marker["full"]
    entries = load_ledger(checkpoint)
    evidence = np.zeros(len(raw.arena), dtype=np.uint64)
    evidence[entries[:, 0]] = entries[:, 1]
    coverage, snapshot = read_snapshots(sums_path)
    padded = np.zeros(len(raw.arena), dtype=np.uint16)
    padded[:coverage[-1]] = snapshot
    legacy = Table(legacy_policy) if legacy_policy else None
    if legacy is not None:
        assert np.array_equal(raw.rows, legacy.rows)

    counts = Counter()
    for pre in (0, 1):
        subset = raw.rows[raw.rows["pre"] == pre]
        for width in np.unique(subset["n"]):
            n = int(width)
            offsets = subset["offset"][subset["n"] == n].astype(np.int64)
            for row_start in range(0, len(offsets), 32_768):
                index = offsets[row_start:row_start + 32_768, None] + np.arange(n)
                actual = exported.arena[index]
                if not pre:
                    expected = weights(padded[index])
                    assert np.array_equal(expected, actual), "postflop no longer matches snapshot sums"
                    if legacy is not None:
                        assert np.array_equal(legacy.arena[index], actual), "postflop control changed"
                    counts["postflop_rows_unchanged"] += len(index)
                    continue
                phi = raw.arena[index + n]
                extra = evidence[index]
                assert np.all(phi >= 0) and not np.any(exported.arena[index + n])
                regular = np.any(phi != 0, axis=1)
                sampled = np.any(extra != 0, axis=1)
                source = np.where(regular[:, None], phi.astype(np.uint64), extra)
                assert np.array_equal(weights(source), actual), "wrong original, supplemental or empty action weights"
                if legacy is not None:
                    assert np.array_equal(weights(phi), legacy.arena[index]), "old policy differs from original counts"
                counts["preflop_supported_unchanged"] += int(regular.sum())
                counts["preflop_supported_with_extra_unchanged"] += int((regular & sampled).sum())
                counts["preflop_empty_filled"] += int((~regular & sampled).sum())
                counts["preflop_unsampled_still_empty"] += int((~regular & ~sampled).sum())
                counts["ledger_action_cells_checked"] += int(np.count_nonzero(extra))
    assert counts["ledger_action_cells_checked"] == len(entries), "ledger credited outside preflop action slots"
    for name in ("postflop_rows_unchanged", "preflop_supported_unchanged", "preflop_empty_filled",
                 "preflop_unsampled_still_empty"):
        assert counts[name] > 0, f"fixture did not exercise {name}"
    public = meta["counts_by_street"]["preflop"]
    assert public["phi_nonempty"] == counts["preflop_supported_unchanged"]
    assert public["supplement_filled"] == counts["preflop_empty_filled"]
    assert public["average_nonempty"] == public["phi_nonempty"] + public["supplement_filled"]
    assert public["average_empty"] == public["uniform_empty"] == counts["preflop_unsampled_still_empty"]
    return dict(counts)


def run(trainer, evaluator, legacy_trainer, buckets, dest):
    trainer, evaluator, legacy_trainer, buckets = (
        p.resolve(strict=True) for p in (trainer, evaluator, legacy_trainer, buckets))
    assert digest(legacy_trainer) == LEGACY_SHA, "expected the frozen pre-change V6 Release"
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("ZOOM8_", "RAYON_"))}
    timings = {}

    def execute(label, *cmd, should_fail=False):
        begin = time.monotonic()
        peak_rss = 0
        with (dest / (label + ".log")).open("xb") as log, subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=env) as child:
            try:
                native = psutil.Process(child.pid)
                while child.poll() is None:
                    if psutil.virtual_memory().available < 4 * 2**30 or shutil.disk_usage(dest).free < 50 * 2**30:
                        raise RuntimeError(f"resource floor reached during {label}")
                    if time.monotonic() - begin > 300:
                        raise TimeoutError(f"{label} exceeded short-run timeout")
                    try:
                        peak_rss = max(peak_rss, native.memory_info().rss)
                    except psutil.NoSuchProcess:
                        pass
                    try:
                        child.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            assert (child.returncode != 0) == should_fail, f"unexpected exit {child.returncode}, see {label}.log"
        timings[label] = {"seconds": round(time.monotonic() - begin, 3), "peak_sampled_rss_bytes": peak_rss}

    setups = {}
    for label, threads, binary in (("legacy", 1, legacy_trainer), ("new", 1, trainer), ("parallel", 4, trainer)):
        cfg = dest / (label + ".json")
        execute("init-" + label, binary, "init-mixed-v6", cfg, buckets, "11", "115200", str(threads), "0.30")
        setups[label] = cfg
        identity = read(cfg)["mixed_depth"].get("preflop_fill")
        assert identity == (None if label == "legacy" else "sampled-empty-only-v1"), (
            "fresh V6 training must collect supplemental evidence", label, identity)

    def train_tree(label, cfg, binary, target, suffix=""):
        directory = dest / label
        execute("train-" + label + suffix, binary, "train", cfg, directory, str(target), "240")
        cp = directory / f"checkpoint-{target}"
        assert read(cp / "complete.json")["iteration"] == target
        return cp

    base = train_tree("baseline", setups["legacy"], legacy_trainer, LAST)
    single = train_tree("continuous", setups["new"], trainer, LAST)
    split = train_tree("resumed", setups["new"], trainer, FIRST, "-first")
    before = load_ledger(split)
    first_digest = digest(split / "preflop-fill.bin")
    resumed = train_tree("resumed", setups["new"], trainer, LAST, "-last")
    later = load_ledger(resumed)
    keep = np.searchsorted(later[:, 0], before[:, 0])
    assert np.all(keep < len(later)) and np.array_equal(later[keep, 0], before[:, 0])
    assert np.all(later[keep, 1] >= before[:, 1]) and int(later[:, 1].sum()) > int(before[:, 1].sum())
    assert digest(single / "preflop-fill.bin") == digest(resumed / "preflop-fill.bin")
    for cp in (single, resumed):
        assert canonical_policy(cp / "blueprint.bin") == canonical_policy(base / "blueprint.bin")
        assert digest(cp / "snapshots.sum") == digest(base / "snapshots.sum")

    parallel = train_tree("four-workers", setups["parallel"], trainer, FIRST)
    assert read(parallel / "complete.json")["runtime_threads"] == 4
    for name, binary, cp in (("baseline", legacy_trainer, base), ("continuous", trainer, single),
                             ("resumed", trainer, resumed), ("parallel", trainer, parallel)):
        execute("export-" + name, binary, "export-average", cp, dest / (name + ".bin"))
    assert canonical_policy(dest / "resumed.bin") == canonical_policy(dest / "continuous.bin")
    single_counts = audit(resumed, dest / "resumed.bin", dest / "baseline.bin")
    parallel_counts = audit(parallel, dest / "parallel.bin")
    legacy_copy = dest / "legacy-through-new.bin"
    execute("legacy-export-through-new", trainer, "export-average", base, legacy_copy)
    assert canonical_policy(legacy_copy) == canonical_policy(dest / "baseline.bin")
    legacy_resume = train_tree("baseline", setups["legacy"], trainer, LAST + 1, "-legacy-resume")
    assert read(legacy_resume / "complete.json").get("preflop_fill_sha256") is None
    assert not (legacy_resume / "preflop-fill.bin").exists()
    score = dest / "inference.jsonl"
    execute("inference", evaluator, setups["new"], buckets, "24", "34566847", score, dest / "resumed.bin")
    summary, = (r for r in map(json.loads, score.read_bytes().splitlines())
                if r["type"] == "summary" and Path(r["arm"]) == dest / "resumed.bin")
    assert summary["complete_hands"] == 24 * 3 * 8 and summary["accepted"]
    assert not (summary["illegal_count"] or summary["conservation_failures"] or any(summary["shape_mismatch_by_street"]))

    # Damage only private fixture copies. Neither operation may publish an artifact.
    for kind in ("missing", "corrupt"):
        root = dest / ("broken-" + kind)
        cp = root / resumed.name
        shutil.copytree(resumed, cp)
        shutil.copy2(resumed.parent / "config.json", root / "config.json")
        ledger = cp / "preflop-fill.bin"
        if kind == "missing":
            ledger.unlink()
        else:
            with ledger.open("r+b") as fp:
                fp.seek(-1, os.SEEK_END)
                byte = fp.read(1)
                fp.seek(-1, os.SEEK_END)
                fp.write(bytes([byte[0] ^ 1]))
        target = dest / ("unexpected-" + kind + ".bin")
        execute("reject-export-" + kind, trainer, "export-average", cp, target, should_fail=True)
        assert not target.exists() and not Path(str(target) + ".export.json").exists()
        execute("reject-train-" + kind, trainer, "train", setups["new"], root, str(LAST + 1), "60", should_fail=True)
        assert not (root / f"checkpoint-{LAST + 1}" / "complete.json").exists()
    receipt = dict(legacy_sha256=LEGACY_SHA, trainer_sha256=digest(trainer), evaluator_sha256=digest(evaluator),
                   profile="zoom8-mixed-depth-v6", seed=11, threads_single=1, parallel_workers=4,
                   continuous_iterations=LAST, split_after=FIRST, resumed_iterations=LAST,
                   first_ledger_cells=len(before), final_ledger_cells=len(later), first_ledger_sha256=first_digest,
                   final_ledger_sha256=digest(resumed / "preflop-fill.bin"),
                   final_ledger_bytes=(resumed / "preflop-fill.bin").stat().st_size,
                   command_measurements=timings,
                   identical_ordinary_checkpoint_control_continuous_resumed=True,
                   identical_postflop_snapshots_control_continuous_resumed=True,
                   identical_fill_ledger_continuous_resumed=True, identical_policy_continuous_resumed=True,
                   legacy_export_and_resume_verified=True,
                   canonical_export_sha256=canonical_policy(dest / "resumed.bin"),
                   single_thread_rows=single_counts, parallel_rows=parallel_counts,
                   rejected_missing_and_corrupt_ledger_on_resume_and_export=True,
                   complete_hands=summary["complete_hands"], illegal=summary["illegal_count"],
                   settlement_errors=summary["conservation_failures"], seconds=round(time.monotonic() - start, 2))
    (dest / "result.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("trainer", "evaluator", "legacy-trainer", "buckets", "dest"):
        parser.add_argument("--" + flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
