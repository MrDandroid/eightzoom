"""Time exactly one upstream Trainer::run batch per process from frozen local checkpoints."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/generated/zoom8-throughput-attribution"
PRIOR = ROOT / "experiments/generated/sharingan-training-v1"
TRAIN = ROOT / "experiments/sharingan-training-v1/bin/sharingan-train-native.exe"
BUCKETS = Path("E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200")
START = 8592


def run(seed, n, destination):
    source = PRIOR / f"seed-{seed}/it-{START}"
    # The CLI updates these files on completion. Give it private writable copies.
    with tempfile.TemporaryDirectory(dir=destination) as wd:
        work = Path(wd)
        for name in ["blueprint.bin", "config.txt", "progress.txt", "snapshots.sum"]:
            shutil.copyfile(source / name, work / name)
        args = [str(TRAIN), "train", "--out", str(work), "--iters", str(START + n),
                "--players", "6", "--stack", "10000", "--sizing", "medium",
                "--buckets", str(BUCKETS), "--mem-gb", "6", "--seed", str(seed),
                "--checkpoint-min", "9999", "--eval-min", "0", "--resume"]
        env = {**os.environ, "RAYON_NUM_THREADS": "20"}
        log_stem = destination / f"seed-{seed}-batch-{n}"
        with log_stem.with_suffix(".stderr").open("w", encoding="utf-8") as errors:
            start = perf_counter()
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=errors,
                                  text=True, encoding="utf-8", env=env) as proc:
                line = proc.stdout.readline()
                seen = perf_counter() - start
                remainder = proc.stdout.read()
                rc = proc.wait()
                wall = perf_counter() - start
        log_stem.with_suffix(".stdout").write_text(line + remainder, encoding="utf-8")
        assert rc == 0 and not remainder.strip(), (rc, remainder)
        event = json.loads(line)
        assert event["t"] == START+n and event["stage_iterations"] == n
        assert not event["full"] and event["collisions"] == 0
        assert (work / "progress.txt").read_text().strip() == str(START+n)
        secs = event["stage_seconds"]
        return dict(seed=seed, batch=n, from_iteration=START, threads=20, command=args,
                    event=event, run_seconds=secs, full_process_seconds=wall,
                    start_to_first_progress_minus_run_seconds=seen-secs,
                    progress_to_process_exit_seconds=wall-seen,
                    it_per_s=n/secs, nodes_per_s=event["stage_nodes"]/secs,
                    nodes_per_iter=event["stage_nodes"]/n, full_process_it_per_s=n/wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "sharingan20",
                        help="New directory for logs and per-run timings.")
    destination = parser.parse_args().output
    destination.mkdir(parents=True, exist_ok=False)
    result = []
    for n in [4096, 1000]:
        for seed in [11, 22, 33]:
            row = run(seed, n, destination)
            result.append(row)
            (destination / "runs.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(seed, n, round(row["it_per_s"]), round(row["full_process_seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
