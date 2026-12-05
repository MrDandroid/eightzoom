"""Run paired 20-thread fixed updates and summarize verify_storage.py's accepted results."""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

from verify_storage import digest


def paired_range(pairs):
    old, new = zip(*pairs)
    changes = [100 * (1 - b/a) for a, b in pairs]
    return {"legacy_range": [min(old), max(old)], "packed_range": [min(new), max(new)],
            "paired_percent_saving_range": [min(changes), max(changes)],
            "percent_saving_ratio_of_means": 100 * (1-sum(new)/sum(old))}


def summarize(rows):
    def value(row, path):
        for key in path:
            row = row[key]
        return row
    by_id = {(r["case"], r["phase"], r["backend"]): r for r in rows}
    assert len(by_id) == len(rows)
    metrics = {}
    for name, path in {"main_table": ["allocated_storage_bytes"],
                       "index": ["allocated_index_bytes"], "arena": ["allocated_arena_bytes"],
                       "working_set": ["after_updates","working_set"],
                       "private_commit": ["after_updates","private_commit"],
                       "peak_working_set": ["after_save","peak_working_set"],
                       "peak_private_commit": ["after_save","peak_process_commit"]}.items():
        pairs = [(value(r,path)/2**20, value(by_id[c,p,"packed"],path)/2**20)
                 for (c,p,b),r in by_id.items() if b=="legacy"]
        metrics[name + "_MiB"] = paired_range(pairs)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--timing-source", required=True, type=Path)
    parser.add_argument("--memory-jsonl", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--timing-jsonl", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.memory_jsonl.read_text(encoding="utf8").splitlines()]
    assert len(rows) == 20
    binary_sha = digest(args.binary)
    source_sha = digest(args.timing_source)
    # Counterbalance launch order, one process at a time. Each run uses the same independent
    # source and operation stream; timings exclude input loading, verification and saving.
    pairs = []
    with args.timing_jsonl.open("x", encoding="utf8") as f:
        for i, order in enumerate([("legacy","packed"), ("packed","legacy"), ("legacy","packed")]):
            times = {}
            for backend in order:
                command = [args.binary, backend, "timing", args.timing_source, "1024"]
                row = json.loads(subprocess.check_output(command, text=True))
                row.update(pair=i, binary_sha256=binary_sha, input_sha256=source_sha)
                f.write(json.dumps(row)+"\n")
                f.flush()
                times[backend] = row["seconds"]
            pairs.append((times["legacy"], times["packed"]))
    assert digest(args.binary) == binary_sha and digest(args.timing_source) == source_sha
    ratios = [b/a for a,b in pairs]
    result = {"binary_sha256": binary_sha, "memory_file_sha256": digest(args.memory_jsonl),
              "timing_file_sha256": digest(args.timing_jsonl),"verified_source_sha256": {
                  row["case"]:row["source_sha256"] for row in rows},
              "original_v6_rows":sum(row["original_rows"] for row in rows if
                                     row["case"].startswith("seed") and row["backend"]=="legacy" and row["phase"]==1),
              "original_v6_cells":sum(row["original_cells"] for row in rows if
                                      row["case"].startswith("seed") and row["backend"]=="legacy" and row["phase"]==1),
              "real_v6": summarize([r for r in rows if r["case"].startswith("seed")]),
              "v7_legal_keys_with_v6_values":summarize([r for r in rows if r["case"]=="v7-layout"]),
              "timing_seconds":paired_range(pairs),"paired_time_ratio_range":[min(ratios),max(ratios)],
              "paired_time_ratio_median":statistics.median(ratios),
              "scope":"20 isolated memory/correctness processes and 6 isolated fixed-update timing processes. Each timing run: 1024 rounds on 20 OS threads, 419430400 cell updates, 83886080 existing-key queries. Timing excludes load/save. No self-play or full training throughput measurement."}
    with args.summary.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
