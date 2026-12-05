"""Build and check a non-training, native in-RAM reference for the growable disk replay."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess

from growing_trace import verify
from run import digest, write_result
from workload import Fixture


def run(input_dir, output_dir, deps):
    output_dir.mkdir(parents=True, exist_ok=False)
    library, = deps.glob("libzoom8_mccfr-*.rlib")
    source = Path(__file__).with_suffix(".rs")
    exe = output_dir / "ram_reference.exe"
    subprocess.run([
        "rustc", "--edition=2021", "-C", "opt-level=3", "-C", "lto=thin",
        "-C", "codegen-units=1", source, "-L", f"dependency={deps}",
        "--extern", f"zoom8_mccfr={library}", "-o", exe,
    ], check=True)
    shape = {}
    for w in range(20):
        data = (input_dir / f"worker-{w:02}.bin").read_bytes()
        for key, actions, avg, street, cell, delta in struct.iter_unpack("<QBBBBi", data):
            width = actions * (1 + avg)
            if shape.setdefault(key, width) != width:
                raise ValueError("Inconsistent row width in trace")
    dimensions = [str(len(shape)), str(sum(shape.values()))]
    del shape, data
    timings = []
    for rep in range(2):
        path = output_dir / f"state-{rep}.bin"
        proc = subprocess.run(
            [exe, input_dir, *dimensions, path], capture_output=True, text=True, check=True,
            env=dict(os.environ, RAYON_NUM_THREADS="20"),
        )
        result = json.loads(proc.stdout)
        if digest(path) != result["checkpoint_sha256"]:
            raise ValueError("Native checkpoint checksum mismatch")
        with Fixture(path) as checkpoint:
            result["independent_verification"] = verify(input_dir, iter(checkpoint))
        result["visits_per_second"] = result["visits"] / result["visit_seconds"]
        timings.append(result)
    write_result(output_dir / "summary.json", {
        "native_rlib": str(library), "library_sha256": digest(library),
        "source_sha256": digest(source), "executable_sha256": digest(exe),
        "runs": timings, "training_iterations": 0,
        "scope": "Same operations in V7's Rust packed RAM store with matching per-shard "
                 "visibility locks, data preloaded. One final native verified save, outside "
                 "the visit timer. Disk replay uses Python and streams the trace.",
    })
    print([round(r["visits_per_second"]) for r in timings])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--deps", type=Path, default=Path("E:/eightzoom/build/v7-zero-candidate/release/deps"))
    args = cli.parse_args()
    run(args.input.resolve(), args.output.resolve(), args.deps.resolve())
