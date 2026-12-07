"""Bind the pilot to the actual immutable native checkpoint and its audited compact view."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
RUN = Path("E:/eightzoom/outputs/v7-disk-live-seed11/run")
BASE = Path("E:/eightzoom/outputs/v7-bounded-storage-seed11-2571670-v1/state")
PROTOCOL = HERE / "protocol.json"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(out):
    out.mkdir(parents=True, exist_ok=True)
    p = json.loads(PROTOCOL.read_text())
    marker_path = RUN / "checkpoint-2571670/complete.json"
    checkpoint = marker_path.parent
    marker = json.loads(marker_path.read_text(encoding="utf-8-sig"))
    manifest = json.loads((BASE / "state.json").read_text(encoding="utf-8-sig"))
    assert manifest["source_marker"] == marker
    assert marker["config_sha256"] == p["config_sha256"]
    assert marker["checkpoint_sha256"] == p["source_sha256"]
    assert marker["snapshot_count"] == 0
    conf = json.loads((RUN / "config.json").read_text(encoding="utf-8-sig"))
    entries = {RUN / "config.json": p["config_sha256"],
               checkpoint / "blueprint.bin": p["source_sha256"],
               checkpoint / "v7-street-stats.bin": marker["street_stats_sha256"],
               checkpoint / "preflop-fill.bin": marker["preflop_fill_sha256"],
               BASE / "arena.i32": manifest["arena_sha256"],
               BASE / "v7-street-stats.bin": marker["street_stats_sha256"],
               BASE / "preflop-fill.bin": marker["preflop_fill_sha256"]}
    entries.update({BASE / "index" / k: v for k, v in manifest["index_sha256"].items()})
    entries.update({Path(conf["buckets"]) / k: v for k, v in conf["bucket_hashes"].items()})
    for path, expected in entries.items():
        if digest(path) != expected:
            raise ValueError(f"frozen input mismatch: {path.name}")
    report = {"source_iteration": marker["iteration"], "source_rows": marker["infosets"],
              "protocol_sha256": digest(PROTOCOL), "matched_files": len(entries),
              "bytes_checked": sum(p.stat().st_size for p in entries),
              "digests": {str(k): v for k, v in entries.items()}}
    with (out / "verified-input.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
