"""Summarize paired Windows runs, then recompress one identical logical input.

The reference stream uses the same Windows encoder options and worker count as
the compact stream. The larger uncompressed file is never used as the baseline.
"""
import argparse
from compression import zstd
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean


def load(path):
    return json.loads(path.read_bytes())


def sha(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def fixed_pair(run, out):
    verified = load(run / "results.json")
    step = verified["steps"][-1]
    name = "checkpoint-" + str(step["iteration"])
    before, after = [run / arm / name for arm in ("reference", "deferred")]
    old, new = (load(cp / "complete.json") for cp in (before, after))
    assert old["checkpoint_sha256"] == new["checkpoint_sha256"]
    assert step["identical_bytes"] and step["ordered_policy_sha256"]
    assert new["checkpoint_encoding"] == "zstd-deferred-1"
    workers = min(4, max(1, new["runtime_threads"]))
    z = zstd.CompressionParameter
    options = {z.compression_level: 1, z.checksum_flag: 1, z.nb_workers: workers}
    path = out / "same-input-reference.zst"
    with (before / "blueprint.bin").open("rb") as src, path.open("xb") as raw:
        with zstd.open(raw, "wb", options=options) as dst:
            shutil.copyfileobj(src, dst, 1048576)
    with zstd.open(path, "rb") as stream:
        assert sha(stream) == old["checkpoint_sha256"]
    with (after / "blueprint.bin.zst").open("rb") as src:
        assert sha(src) == new["checkpoint_storage_sha256"]
    aux = ["snapshots.sum", "preflop-fill.bin", "v7-street-stats.bin"]
    for key in aux:
        assert (before / key).read_bytes() == (after / key).read_bytes()
    common = sum((before / key).stat().st_size for key in aux)
    return dict(keys=step["keys"], cells=step["cells"], actions=step["actions"],
                ordered_policy_sha256=step["ordered_policy_sha256"],
                native_sha256=old["checkpoint_sha256"], zstd_workers=workers,
                payload_bytes=[path.stat().st_size, new["checkpoint_storage_bytes"]],
                shared_sidecars_bytes=common,
                store_bytes=[round(1e9 * (x["runtime_allocated_index_gb"] +
                                          x["runtime_allocated_arena_gb"])) for x in (old, new)])


def stats(rows, iterations):
    n = len(rows) * iterations
    train_s = sum(r["train_s"] for r in rows)
    return dict(n=len(rows), iterations=n, ips=n / train_s,
                total_ips=n / sum(r["total_s"] for r in rows),
                nodes_s=sum(r["stage_nodes"] for r in rows) / train_s,
                mean_checkpoint_s=mean(r["checkpoint_s"] for r in rows),
                avg_peak_ws=mean(r["peak_ws"] for r in rows),
                max_peak_ws=max(r["peak_ws"] for r in rows),
                avg_checkpoint_allocated=mean(r["cp_allocated"] for r in rows),
                mean_rows=mean(r["infosets"] for r in rows),
                min_available=min(r["min_available"] for r in rows))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--paired", nargs=2, type=Path, required=True)
    args.add_argument("--verify", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    opt = args.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    a, b = [load(p / "results.json") for p in opt.paired]
    assert a["threads"] == b["threads"] == 20
    assert a["iterations"] == b["iterations"]
    assert a["exe_sha256"] == b["exe_sha256"] == load(opt.verify / "results.json")["candidate"]
    assert len(a["runs"]) == len(b["runs"]) == 6
    for left, right in zip(a["runs"], b["runs"]):
        assert left["seed"] == right["seed"] and left["mode"] != right["mode"]
        assert left["config_sha256"] == right["config_sha256"]
    arms = ("original", "deferred")
    summary = {mode: stats([r for r in a["runs"] + b["runs"] if r["mode"] == mode],
                           a["iterations"]) for mode in arms}
    summary["fixed"] = fixed_pair(opt.verify, opt.out)
    summary["exe_sha256"] = a["exe_sha256"]
    result = json.dumps(summary, indent=2)
    (opt.out / "summary.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
