"""Reproduce the fixed rank opponent audit from local V2 checkpoints, without training."""
import subprocess
import sys
from prepare import HERE, GENERATED, OUT, prepare


def main():
    prepare()
    subprocess.run(["cargo","build","--offline","--release","--manifest-path",HERE/"Cargo.toml",
                    "--target-dir",OUT/"build"],check=True)
    native=OUT/"build/release"
    subprocess.run([native/"mixed_rank_semantics_audit.exe",OUT/"mirror-config.json",
                    GENERATED/"zoom8-mixed-holdout-v2/confirm.json",OUT/"fixtures.json",OUT/"mirror.jsonl"],check=True)
    frozen_judge=GENERATED/"zoom8-mixed-judge-build-v2/release/mixed_holdout_judge.exe"
    for seed in (11,22,33):
        arm=f"late-{seed}"
        subprocess.run([native/"mixed_rank_price_counterfactual.exe",OUT/"fresh-freeze.json",OUT/"dev.json",
                        arm,OUT/f"price-{seed}.jsonl"],check=True)
        subprocess.run([frozen_judge,"eval",OUT/"fresh-freeze.json","dev","4096",arm,OUT/f"gold-{seed}.jsonl"],check=True)
    subprocess.run([sys.executable,HERE/"verify.py"],check=True)
    subprocess.run([sys.executable,HERE/"alias.py"],check=True)


if __name__=="__main__":main()
