"""Streaming probe-membership audit of published NFSP rollout observations."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import psutil


def self_test():
    def observation(street=0):
        g = [0.] * 46
        g[street] = 1.
        c = [0.] * 208
        c[0] = c[1] = 1.
        if street:
            c[52] = c[53] = c[54] = 1.
        return {"cards": c, "seats": [0.] * 176, "global": g, "history": []}
    a = observation()
    almost = copy.deepcopy(a)
    almost["seats"][0] = 1e-10
    assert packed_key(a) == packed_key(almost), "Replay-equivalent rounding must match"
    b = observation(1)
    altered = copy.deepcopy(b)
    altered["history"] = [[1.] + [0.] * 19]
    probes = [a, b, altered]
    tracker = CoverageTracker(probes)
    tracker.add(a)
    tracker.add(b)
    summary = tracker.summary()
    assert summary["training_rows"] == 2
    assert summary["by_street"]["flop"]["probe_exact_input_unseen"] == 1
    assert summary["by_street"]["flop"]["probe_board_unseen"] == 0
    assert summary["by_street"]["flop"]["probe_public_history_unseen"] == 1
    assert summary["seen_probe_indices"]["exact_input"] == [0, 1]
    assert summary["training_rows_by_street"] == [1, 1, 0, 0]
    print(json.dumps({"self_test": "pass"}))


STREETS = ("preflop", "flop", "turn", "river")


def card_key(observation):
    return np.asarray(observation["cards"], dtype=np.uint8).tobytes()


def history_key(observation):
    history = np.asarray(observation["history"], dtype="<f2").reshape(-1, 20)
    return struct.pack("<Q", len(history)) + history.tobytes()


def packed_key(observation, cards=None, history=None):
    # Mirrors PackedObservation.pack without importing Torch or allocating GPU state.
    return (card_key(observation) if cards is None else cards) + np.asarray(
        observation["seats"], dtype="<f2").tobytes() + np.asarray(
        observation["global"], dtype="<f2").tobytes() + (
        history_key(observation) if history is None else history)


class CoverageTracker:
    def __init__(self, probes):
        self.probes = probes
        self.streets = [int(np.argmax(p["global"][:4])) for p in probes]
        self.cards = {card_key(p) for p in probes}
        self.boards = {card_key(p)[52:] for p in probes}
        self.histories = {history_key(p) for p in probes}
        self.inputs = {packed_key(p) for p in probes}
        self.seen_boards = set()
        self.seen_histories = set()
        self.seen_inputs = set()
        self.rows = 0
        self.street_rows = [0] * 4
        self.card_pattern_matches = 0

    def add(self, observation):
        self.rows += 1
        self.street_rows[int(np.argmax(observation["global"][:4]))] += 1
        cards = card_key(observation)
        board = cards[52:]
        if board in self.boards:
            self.seen_boards.add(board)
        # This additional check distinguishes unseen action sequences from merely
        # unseen hole-card/board combinations. No unbounded training-key set.
        history = history_key(observation)
        if history in self.histories:
            self.seen_histories.add(history)
        if cards in self.cards:
            self.card_pattern_matches += 1
            key = packed_key(observation, cards, history)
            if key in self.inputs:
                self.seen_inputs.add(key)

    def summary(self):
        seen = {"board": [], "public_history": [], "exact_input": []}
        by_street = {s: {"probes": 0, "probe_board_unseen": 0,
                        "probe_public_history_unseen": 0,
                        "probe_exact_input_unseen": 0,
                        "probe_board_and_public_history_unseen": 0} for s in STREETS}
        for i, p in enumerate(self.probes):
            board_seen = card_key(p)[52:] in self.seen_boards
            history_seen = history_key(p) in self.seen_histories
            input_seen = packed_key(p) in self.seen_inputs
            for name, found in (("board", board_seen), ("public_history", history_seen),
                                ("exact_input", input_seen)):
                if found:
                    seen[name].append(i)
            cell = by_street[STREETS[self.streets[i]]]
            cell["probes"] += 1
            cell["probe_board_unseen"] += int(not board_seen)
            cell["probe_public_history_unseen"] += int(not history_seen)
            cell["probe_exact_input_unseen"] += int(not input_seen)
            cell["probe_board_and_public_history_unseen"] += int(not board_seen and not history_seen)
        return {"training_rows": self.rows, "training_rows_by_street": self.street_rows,
                "training_card_pattern_matches_to_probe": self.card_pattern_matches,
                "by_street": by_street, "seen_probe_indices": seen}


def read_document(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def published_files(folder, required_stage):
    candidates = []
    for path in folder.glob("policy-*.json"):
        suffix = path.stem.removeprefix("policy-")
        if suffix.isdigit():
            candidates.append((int(suffix), path))
    if not candidates:
        raise ValueError(f"No published policy in {folder}")
    stage, policy = max(candidates)
    if stage < required_stage:
        raise ValueError(f"{folder.name}: latest published stage {stage} < required {required_stage}")
    document, policy_sha = read_document(policy)
    if document["metadata"]["stage"] != stage:
        raise ValueError("Policy filename/metadata stage mismatch")
    files = []
    total = 0
    for index, path in enumerate(sorted(folder.glob("rollout-*.jsonl"))):
        if total == stage:
            break
        if path.stem != f"rollout-{index:06d}":
            raise ValueError("Noncontiguous rollout sequence")
        report_path = path.with_suffix(".report.json")
        descriptor_path = path.with_suffix(".generation.json")
        report, report_sha = read_document(report_path)
        descriptor, descriptor_sha = read_document(descriptor_path)
        count = report["decisions"]
        if count <= 0 or total + count > stage:
            raise ValueError("Rollout report counts cannot reconstruct published stage")
        files.append((path, count, report_sha, descriptor_sha, descriptor["policy_sha256"]))
        total += count
    if total != stage:
        raise ValueError("Insufficient completed rollouts for published stage")
    return document["metadata"]["seed"], stage, policy, policy_sha, files


def audit_seed(folder, probes, required_stage, deadline, memory_limit):
    seed, stage, policy, policy_sha, files = published_files(folder, required_stage)
    tracker = CoverageTracker(probes)
    process = psutil.Process()
    started, cpu_started = time.perf_counter(), time.process_time()
    peak_rss = process.memory_info().rss
    provenance = []
    for path, expected, report_sha, descriptor_sha, behavior_sha in files:
        before = path.stat()
        digest = hashlib.sha256()
        count = 0
        with path.open("rb", buffering=1024 * 1024) as stream:
            for line in stream:
                digest.update(line)
                if not line.strip():
                    raise ValueError(f"Unexpected blank training row: {path}")
                row = json.loads(line)
                tracker.add(row["state"])
                count += 1
                if count % 2048 == 0:
                    peak_rss = max(peak_rss, process.memory_info().rss)
                    if time.perf_counter() >= deadline:
                        raise TimeoutError("Coverage scan exceeded total wall budget")
                    if peak_rss > memory_limit:
                        raise MemoryError("Coverage scan exceeded RSS budget")
        after = path.stat()
        if count != expected or before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise ValueError(f"Training file count mismatch or mutation during scan: {path}")
        provenance.append({"path": str(path.resolve()), "rows": count, "bytes": before.st_size,
                           "sha256": digest.hexdigest(), "report_sha256": report_sha,
                           "generation_sha256": descriptor_sha, "behavior_policy_sha256": behavior_sha})
        if len(provenance) % 10 == 0:
            print(json.dumps({"seed": seed, "scanned_rows": tracker.rows,
                              "wall_seconds": time.perf_counter() - started}), flush=True)
    if tracker.rows != stage:
        raise ValueError("Scanned rows MUST equal published metadata.stage")
    return dict(tracker.summary(), seed=seed, published_stage=stage,
                stage_count_verified=True, policy_path=str(policy.resolve()), policy_sha256=policy_sha,
                files=provenance, wall_seconds=time.perf_counter()-started,
                cpu_seconds=time.process_time()-cpu_started, peak_sampled_rss_bytes=peak_rss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--required-stage", type=int, default=1_000_000)
    parser.add_argument("--max-seconds", type=float, default=600.)
    parser.add_argument("--max-rss-mib", type=float, default=512.)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.probes or not args.runs or not args.output:
        parser.error("--probes, --runs and --output required")
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite published coverage audit")
    started, cpu_started = time.perf_counter(), time.process_time()
    raw = args.probes.read_bytes()
    wrappers = [json.loads(line) for line in raw.splitlines() if line]
    probes = [row.get("observation", row) for row in wrappers]
    for p in probes:
        if len(p["cards"]) != 208 or len(p["seats"]) != 176 or len(p["global"]) != 46:
            raise ValueError("Invalid probe feature dimensions")
        packed_key(p)
    # Validate publication for all seeds before starting the large scan.
    for folder in args.runs:
        published_files(folder, args.required_stage)
    result = {"format": "neural-multiway-training-coverage-audit-v1",
              "status": "complete", "probes": len(probes), "probe_path": str(args.probes.resolve()),
              "probe_sha256": hashlib.sha256(raw).hexdigest(),
              "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "runtime": {"numpy": np.__version__, "json_backend": "stdlib json",
                          "worker_threads": 1, "max_seconds": args.max_seconds,
                          "max_rss_mib": args.max_rss_mib},
              "probe_index": [{"index": i, "street": STREETS[int(np.argmax(p["global"][:4]))],
                               "observation_sha256": row.get("observation_sha256")}
                              for i, (row, p) in enumerate(zip(wrappers, probes))],
              "definitions": {
                  "training_input": "Every persisted rollout row.state through the latest published policy stage; next observations recur as row.state at the next own decision. Replay eviction does not erase historical exposure.",
                  "board": "Exact 156 uint8 card bits after own-hole block; unordered flop block plus separate turn and river blocks, matching the actual encoder.",
                  "public_history": "Actor-relative complete 20-feature event sequence, rounded to float16, with explicit sequence length. Current public state/cards are excluded from this separate membership check.",
                  "exact_input": "All PackedObservation feature bytes: uint8 cards, little-endian float16 seats/global/history and explicit history length. Full input is packed only when the 208-card-bit pattern matches a probe.",
                  "counts": "Probe-weighted counts, including multiple different input probes sharing the same board/history; seen probe indices refer to probe_index."},
              "limitations": [
                  "This checks actual recorded observation exposure, not merely disjoint deck seeds. Only target probe keys are retained; total unique training boards/inputs are not estimated.",
                  "Preflop shares the empty public board and common early histories; exact preflop inputs can repeat.",
                  "Replay float16 rounding merges some distinct chip-size features; equality is at the trainer's recorded precision.",
                  "Observed means present in collected training data, not proof that an optimizer update sampled it. Unseen means absent from these complete published trajectories.",
                  "Unseen input/board/history queries and legal nonuniform outputs do not prove useful decisions, held-out-board profit, low exploitability, or multiplayer convergence.",
                  "No action labels, Teacher outputs, model changes, or training updates are generated by this audit."],
              "seeds": []}
    for folder in args.runs:
        result["seeds"].append(audit_seed(folder, probes, args.required_stage,
                                        started + args.max_seconds, args.max_rss_mib * 1024**2))
    result["wall_seconds"] = time.perf_counter() - started
    result["cpu_seconds"] = time.process_time() - cpu_started
    result["peak_sampled_rss_bytes"] = max(s["peak_sampled_rss_bytes"] for s in result["seeds"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "wall_seconds": result["wall_seconds"],
                      "rows": [s["training_rows"] for s in result["seeds"]]}), flush=True)


if __name__ == "__main__":
    main()
