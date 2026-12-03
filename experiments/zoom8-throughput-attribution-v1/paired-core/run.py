"""Run each profile in a fresh process, serially. Raw rows are flushed after each run."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


PROFILES = (
    "up5-100-medium", "up6-100-medium", "up6-200-medium", "up6-200-compact",
    "z8-100-norake", "z8-200-norake", "z8-200-rake10",
)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("buckets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--warm", type=int, default=1000)
    parser.add_argument("--count", type=int, default=12000)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    binary = args.binary.absolute()
    buckets = args.buckets.absolute()
    provenance = {
        "binary": str(binary), "binary_sha256": file_hash(binary),
        "bucket_sha256": {f: file_hash(buckets / f)
                          for f in ["meta.txt", "flop.u16", "turn.u16", "river.u16"]},
        "profiles": args.profiles, "seeds": args.seeds, "threads": args.threads,
        "warm": args.warm, "count": args.count,
        "scope": "empty store, disabled pruning/discount/average/snapshots; elapsed only for measured run",
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "parameters.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    with (args.out / "runs.jsonl").open("x", encoding="utf-8") as raw:
        for i, seed in enumerate(args.seeds):
            order = list(args.profiles)
            if i % 2:
                order.reverse()
            if i >= 2:
                split = len(order) // 2
                order = order[split:] + order[:split]
            for profile in order:
                command = [str(binary), profile, str(args.threads), str(seed),
                           str(args.warm), str(args.count), str(buckets)]
                completed = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
                row = json.loads(completed.stdout)
                m = row["metrics"]
                assert row["profile"] == profile and row["seed"] == seed
                assert 0 < m["infosets_start"] <= m["infosets_end"] and m["nodes"] > 0
                assert not m["full"] and m["collisions"] == 0
                print(json.dumps(row), file=raw, flush=True)
                print(f"{profile} seed={seed} {m['nodes_per_iteration']:.1f} nodes/it "
                      f"{m['iterations_per_s']:.0f} it/s", flush=True)


if __name__ == "__main__":
    main()
