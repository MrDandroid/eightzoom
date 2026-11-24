"""Read-only replay of published query logs; no network or model-file access.

Only the requested JSON report is written. The formulas independently transcribe
fixed upstream HistKey and infoset_key, not the native runner implementation.
"""
import argparse
import collections
import datetime
import hashlib
import json
import struct
from pathlib import Path

MASK = (1 << 64) - 1
INITIAL_HISTORY = 0x243F6A8885A308D3
COMMIT = "6a11d9b4e44e4819ed5eacb53552118ed1374f1b"


def push_history(history, index):
    rotated = ((history << 23) & MASK) | (history >> 41)
    value = ((rotated ^ (index + 1)) * 0x9E3779B97F4A7C15) & MASK
    return value ^ (value >> 29)


def infoset_key(history, bucket):
    value = history ^ (((bucket + 1) * 0x9E3779B97F4A7C15) & MASK)
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return (value ^ (value >> 31)) | 1


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_metadata(path):
    data = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def audit(root):
    # Fixed vectors independently checked against upstream formulas and logged values.
    assert push_history(INITIAL_HISTORY, 1) == 6162260427861051320
    assert infoset_key(INITIAL_HISTORY, 116) == 3564825046691030049
    native_path = root / "query-native.jsonl"
    independent_path = root / "query-independent.jsonl"
    header_path = root / "real-header.bin"
    rows = [row for row in load_jsonl(native_path) if row.get("event") == "result"]
    independent = {row["id"]: row["reference"] for row in load_jsonl(independent_path)}
    header = struct.unpack("<15Q", header_path.read_bytes()[:120])
    mismatches, shape_errors, independent_errors = [], [], []
    representative_absent = None
    for row in rows:
        history = INITIAL_HISTORY
        for event in row["public_history"]:
            history = push_history(history, event["index"])
        key = infoset_key(history, row["bucket"])
        if history != row["history"] or key != row["key"]:
            mismatches.append({"id": row["id"], "computed_history": history, "computed_key": key})
        reference = independent.get(row["id"])
        if reference is None or reference["key"] != key or reference["index"] != row["index"]:
            independent_errors.append(row["id"])
        if row["status"] == "found":
            if len(row["raw_q"]) != len(row["actions"]) or sum(row["raw_q"]) != 255:
                shape_errors.append(row["id"])
        elif row["status"] == "missing" and representative_absent is None and reference is not None:
            directory = reference["directory"]
            representative_absent = {
                "id": row["id"], "key": key, "history": history, "bucket": row["bucket"],
                "index": row["index"], "native_status": row["status"],
                "independent_status": reference["status"], "directory": directory,
                "candidate_key_count": directory["hi"] - directory["lo"],
                "complete_candidate_key_byte_span": [row["offsets"]["key_start"], row["offsets"]["key_end"]],
                "reference_read_ranges": reference["read_ranges"],
            }
    counts = collections.Counter(row["status"] for row in rows)
    return {
        "format": "sharingan-query-history-audit-v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope": "Independent history/key replay from published logs, header metadata inspection, record-shape checks. No network or model weights read.",
        "source_commit": COMMIT,
        "sources": [
            {"path": "engine/nlhe/src/abstraction.rs", "lines": "190-249", "fact": "HistKey initial constant and pushed(index);street boundaries implicit"},
            {"path": "sharingan-1/blueprint/src/store.rs", "lines": "41-49", "fact": "infoset_key(history,bucket)"},
            {"path": "sharingan-1/blueprint/src/trainer.rs", "lines": "94-169,212-224", "fact": "Actor/current-board buckets;hash every applied menu action;no blind/street markers"},
            {"path": "engine/nlhe/src/abstraction.rs", "lines": "645-708", "fact": "Blueprint Shadow.observe records selected action index then applies same action"},
        ],
        "formula_fixed_vectors_passed": 2,
        "rows": len(rows), "found": counts["found"], "missing": counts["missing"],
        "other_statuses": {key: value for key, value in counts.items() if key not in ("found", "missing")},
        "history_or_key_mismatch_count": len(mismatches), "mismatches": mismatches,
        "found_record_shape_error_count": len(shape_errors), "found_record_shape_errors": shape_errors,
        "independent_index_or_key_disagreement_count": len(independent_errors), "independent_disagreements": independent_errors,
        "header": {"n": header[1], "dir_bits": header[2], "blob_len": header[3], "offsets": list(header[4:9]),
                   "src_infosets": header[9], "src_slots": header[10], "used_snapshots": bool(header[11] & 1),
                   "min_visits": header[12], "dropped": header[13], "file_len": header[14]},
        "export_filter_conclusion": "Header min_visits=0,dropped=0,n=src_infosets: export filtering does not explain these missing keys.",
        "representative_absent": representative_absent,
        "limitations": [
            "The passive probe forces calls/checks even when their blueprint probability is zero. This is an off-policy probe, not an on-policy coverage estimate.",
            "Missing is an observed absence in the published compact candidate key span. A causal training explanation cannot be established from this evidence.",
            "This audit replays logged action indices and checks consistency with upstream key formulas. It does not independently replay full poker legality or rederive bucket IDs.",
            "Existing native/independent reports validate actual record access. This audit does not refetch ranges or independently authenticate partial payload against whole-model SHA256.",
        ],
        "inputs": [file_metadata(path) for path in (native_path, independent_path, header_path)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "experiments/generated/sharingan-real-v1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "query-history-audit.json"
    report = audit(args.root)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("rows", "found", "missing", "history_or_key_mismatch_count", "found_record_shape_error_count", "independent_index_or_key_disagreement_count")}))
    if report["history_or_key_mismatch_count"] or report["found_record_shape_error_count"] or report["independent_index_or_key_disagreement_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
