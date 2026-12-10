"""Exercise the formal training/export CLIs on disposable seeded fixtures.

Pass a legacy executable, the candidate executable, real buckets, and a new output
directory. Python 3.14, python-zstandard, or an independent zstd CLI decodes the
actual compressed payload in a separate caller; these can share libzstd with
the candidate. --source-run ROOT --origin N selects a frozen input.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


BLOCK = 1 << 20
AUX = {"snapshots.sum": "snapshot_sha256", "preflop-fill.bin": "preflop_fill_sha256",
       "v7-street-stats.bin": "street_stats_sha256"}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(BLOCK), b""):
            h.update(chunk)
    return h.hexdigest()


def decoder_identity():
    try:
        from compression import zstd
        return {"caller": "python compression.zstd", "version": str(zstd.zstd_version)}
    except ImportError:
        try:
            import zstandard
            return {"caller": "python-zstandard", "version": str(zstandard.__version__)}
        except ImportError:
            binary = shutil.which("zstd")
            if not binary:
                raise RuntimeError("No zstd decoder installed")
            return {"caller": binary, "version": subprocess.check_output([binary, "--version"]).decode().strip()}


def equal_streams(a, b):
    while True:
        x = a.read(BLOCK)
        y = b.read(BLOCK)
        assert x == y, "decoded bytes differ"
        if not x:
            return


@contextlib.contextmanager
def independently_decoded(path):
    try:
        from compression import zstd
    except ImportError:
        try:
            import zstandard
        except ImportError:
            binary = shutil.which("zstd")
            if not binary:
                raise RuntimeError("install an independent zstd decoder for this test")
            with subprocess.Popen([binary, "-dq", "--stdout", str(path)], stdout=subprocess.PIPE) as proc:
                yield proc.stdout
                proc.stdout.close()
                assert proc.wait() == 0
        else:
            with path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as decoded:
                yield decoded
    else:
        with zstd.open(path, mode="rb") as decoded:
            yield decoded


def manifest(cp):
    return json.loads((cp / "complete.json").read_bytes())


def generations(run):
    return sorted(int(p.name.split("-")[1]) for p in run.glob("checkpoint-*")
                  if p.name.split("-")[-1].isdigit() and (p / "complete.json").is_file())


def copy_source(source, n, dest):
    dest.mkdir()
    shutil.copyfile(source / "config.json", dest / "config.json")
    shutil.copytree(source / f"checkpoint-{n}", dest / f"checkpoint-{n}")


def assert_pair(reference, actual, compressed):
    left, right = manifest(reference), manifest(actual)
    for field in ("iteration", "infosets", "slots", "snapshot_count", "last_snapshot_iteration",
                  "checkpoint_sha256", "config_sha256", "stage_nodes", "visits_by_street",
                  "regret_update_calls_by_street", "base_average_trigger_calls", "collisions"):
        assert left[field] == right[field], field
    raw = reference / "blueprint.bin"
    assert sha(raw) == left["checkpoint_sha256"]
    if compressed:
        assert right.get("checkpoint_encoding") == "zstd-1", "compressed format not recorded"
        assert raw.stat().st_size == right["checkpoint_uncompressed_bytes"]
        assert not (actual / raw.name).exists()
        encoded = actual / "blueprint.bin.zst"
        assert encoded.stat().st_size == right["checkpoint_storage_bytes"]
        assert sha(encoded) == right["checkpoint_storage_sha256"]
        with raw.open("rb") as expected, independently_decoded(encoded) as got:
            equal_streams(expected, got)
    else:
        assert not (actual / "blueprint.bin.zst").exists()
        assert sha(actual / "blueprint.bin") == left["checkpoint_sha256"]
    for name, field in AUX.items():
        assert left[field] == right[field] == sha(reference / name) == sha(actual / name), name
    return {"iteration": right["iteration"], "logical_sha256": left["checkpoint_sha256"],
            "logical_bytes": raw.stat().st_size,
            "physical_bytes": (actual / ("blueprint.bin.zst" if compressed else "blueprint.bin")).stat().st_size,
            "snapshots": right["snapshot_count"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("baseline", "candidate", "buckets", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--origin", type=int)
    opt = parser.parse_args()
    if bool(opt.source_run) != (opt.origin is not None):
        parser.error("provide both --source-run and --origin or neither")
    old, candidate, buckets = (p.resolve(strict=True) for p in (opt.baseline, opt.candidate, opt.buckets))
    out = opt.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ZOOM8_", "ATTR_"))}
    env.update(ZOOM8_THREADS="1", RAYON_NUM_THREADS="1", ZOOM8_STORE_GB="1.5",
               ZOOM8_INDEX_GB="0.8", ZOOM8_ARENA_GB="0.7", ZOOM8_BUCKETS=str(buckets))
    logs = out / "logs"
    logs.mkdir()

    def cli(name, exe, args, compressed=False, rejected=False):
        options = dict(env)
        if compressed:
            options["ZOOM8_CHECKPOINT_ZSTD"] = "1"
        path = logs / (name + ".log")
        with path.open("xb") as log:
            p = subprocess.run([str(exe), *map(str, args)], stdout=log, stderr=subprocess.STDOUT, env=options)
        if rejected:
            assert p.returncode != 0, f"accepted malformed input: {name}"
        elif p.returncode:
            raise RuntimeError(path.read_bytes()[-1800:].decode(errors="replace"))

    if opt.source_run:
        src, origin = opt.source_run.resolve(strict=True), opt.origin
    else:
        src, origin = out / "legacy-fixture", 1040
        src.mkdir()
        cli("init-old", old, ["init-mixed-v7", src / "config.json", buckets, 11, 11520, 1, 1.5])
        cli("seed-old", old, ["train-v7-timed", src, origin])
    cpname = lambda n: f"checkpoint-{n}"
    source_cp = src / cpname(origin)
    source_hash = sha(source_cp / "blueprint.bin")
    assert source_hash == manifest(source_cp)["checkpoint_sha256"]
    config = json.loads((src / "config.json").read_bytes())
    assert config["seed"] == 11 and manifest(source_cp)["snapshot_count"] >= 1
    ref, test = out / "reference", out / "candidate"
    for d in (ref, test):
        copy_source(src, origin, d)

    def rejects_corruption(cp, n):
        rejected = []
        for tag in ("bitflip", "truncated", "bad-digest", "missing-codec", "unknown-codec",
                    "bad-length", "missing-length", "raw-only", "ambiguous", "trailing-garbage",
                    "bad-storage-length", "bad-storage-digest", "rehashed-truncation"):
            # Disposable copies allow replacing bytes while preserving every source inode.
            with tempfile.TemporaryDirectory(prefix="zstd-negative-", dir=out) as tmp:
                broken = Path(tmp) / "run"
                copy_source(cp.parent, n, broken)
                p = broken / cpname(n)
                encoded = p / "blueprint.bin.zst"
                m = manifest(p)
                if tag == "bitflip":
                    with encoded.open("r+b") as f:
                        offset = encoded.stat().st_size // 2
                        f.seek(offset)
                        value = f.read(1)[0] ^ 0x55
                        f.seek(offset)
                        f.write(bytes([value]))
                elif tag in ("truncated", "rehashed-truncation"):
                    with encoded.open("r+b") as f:
                        f.truncate(encoded.stat().st_size - 1)
                    if tag == "rehashed-truncation":
                        m["checkpoint_storage_bytes"] = encoded.stat().st_size
                        m["checkpoint_storage_sha256"] = sha(encoded)
                        (p / "complete.json").write_text(json.dumps(m), encoding="utf-8")
                elif tag == "raw-only":
                    encoded.rename(p / "blueprint.bin")
                elif tag == "ambiguous":
                    shutil.copyfile(ref / cpname(n) / "blueprint.bin", p / "blueprint.bin")
                elif tag == "trailing-garbage":
                    with encoded.open("ab") as f:
                        f.write(b"INVALID-TRAILER")
                else:
                    if tag == "bad-digest":
                        m["checkpoint_sha256"] = "0" * 64
                    if tag == "unknown-codec":
                        m["checkpoint_encoding"] = "unknown"
                    if tag == "missing-codec":
                        del m["checkpoint_encoding"]
                    if tag == "bad-length":
                        m["checkpoint_uncompressed_bytes"] += 4
                    if tag == "missing-length":
                        del m["checkpoint_uncompressed_bytes"]
                    if tag == "bad-storage-length":
                        m["checkpoint_storage_bytes"] += 1
                    if tag == "bad-storage-digest":
                        m["checkpoint_storage_sha256"] = "f" * 64
                    (p / "complete.json").write_text(json.dumps(m), encoding="utf-8")
                output = Path(tmp) / "must-not-publish"
                cli("reject-export-" + tag, candidate, ["export-average", p, output], rejected=True)
                assert not output.exists() and not Path(str(output) + ".export.json").exists()
                if tag in ("truncated", "bad-digest", "bad-length", "ambiguous", "rehashed-truncation"):
                    cli("reject-resume-" + tag, candidate,
                        ["train-v7-timed", broken, n + 1], compressed=True, rejected=True)
                    assert not (broken / cpname(n + 1) / "complete.json").exists()
                rejected.append(tag)
        return rejected

    def export(n):
        hashes = []
        for label, exe, d in [("baseline", old, ref), ("candidate", candidate, test)]:
            output = d / f"export-{n}.bin"
            cli(f"export-{label}-{n}", exe, ["export-average", d / cpname(n), output])
            metadata = json.loads(Path(str(output) + ".export.json").read_bytes())
            assert sha(output) == metadata["policy_sha256"]
            hashes.append(metadata["policy_sha256"])
        assert hashes[0] == hashes[1], "average export differs"
        return hashes[0]

    result = {"source": str(source_cp), "source_sha256": source_hash, "decoder": decoder_identity(),
              "binaries": {"baseline": sha(old), "candidate": sha(candidate)}, "steps": []}
    targets = [origin + config["snapshot_every"], origin + config["snapshot_every"] + 256,
               origin + config["snapshot_every"] + 512, origin + config["snapshot_every"] + 768]
    for i, n in enumerate(targets):
        compressed = i < 3
        cli(f"baseline-{n}", old, ["train-v7-timed", ref, n])
        cli(f"candidate-{n}", candidate, ["train-v7-timed", test, n], compressed=compressed)
        # The uncompressed reference can be the old two-generation executable
        # or the candidate itself. The candidate always retires its predecessor.
        previous = origin if i == 0 else targets[i - 1]
        assert generations(ref) in ([n], [previous, n])
        assert generations(test) == [n]
        row = assert_pair(ref / cpname(n), test / cpname(n), compressed)
        row["export_sha256"] = export(n)
        if i == 0:
            assert row["snapshots"] > manifest(source_cp)["snapshot_count"]
            result["rejected_inputs"] = rejects_corruption(test / cpname(n), n)
        result["steps"].append(row)
    assert source_hash == sha(source_cp / "blueprint.bin")
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

