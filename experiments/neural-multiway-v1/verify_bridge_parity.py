"""Compare Rust exported inference with PyTorch CPU/CUDA on complete histories."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from neural_multiway.model import Network, batch_observations, export_checkpoint, masked_probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "candidate/target/release/pluribus.exe")
    args = parser.parse_args()
    base = Path(__file__).parent
    generated = ROOT / "experiments/generated/neural-multiway-v1/bridge"
    generated.mkdir(parents=True, exist_ok=True)
    observations = [json.loads(line) for line in (base / "inference-fixtures.jsonl").read_text().splitlines()]
    long = copy.deepcopy(observations[-1])
    long["history"] = (long["history"] * 12)[:300]
    assert len(long["history"]) == 300
    long["global"][19] = 300 / 256
    observations.append(long)
    fixture = generated / "parity-observations.jsonl"
    fixture.write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in observations))
    profile = json.loads((base / "bridge-probe-report.json").read_text())["profile"]
    results = []
    for seed in [103, 104, 105]:
        torch.manual_seed(seed)
        q, average = Network().eval(), Network().eval()
        checkpoint = generated / "bridge-parity-checkpoint.json"
        export_checkpoint(checkpoint, q, average, profile, {"seed": seed, "stage": 0})
        raw = subprocess.check_output([str(args.binary), "zoom8-neural", "infer", "--checkpoint", str(checkpoint), "--observation", str(fixture)], text=True)
        rust = [json.loads(line) for line in raw.splitlines()]
        rust_q = torch.tensor([x["q"] for x in rust])
        rust_average = torch.tensor([x["avg"] for x in rust])
        rust_probabilities = torch.zeros(len(rust), 13)
        for i, row in enumerate(rust):
            for action, probability in row["avg_probabilities"]:
                rust_probabilities[i, action] = probability
        for device in ["cpu", "cuda"]:
            q.to(device)
            average.to(device)
            batch = batch_observations(observations, device)
            with torch.no_grad():
                q_values, average_values = q(*batch), average(*batch)
                probabilities = masked_probabilities(average_values, batch[2][:, 20:33] > 0.5)
            errors = {
                "seed": seed, "device": device,
                "q_max_abs_error": (q_values.cpu() - rust_q).abs().max().item(),
                "avg_max_abs_error": (average_values.cpu() - rust_average).abs().max().item(),
                "masked_probs_max_abs_error": (probabilities.cpu() - rust_probabilities).abs().max().item(),
            }
            errors["pass"] = max(errors[key] for key in ("q_max_abs_error", "avg_max_abs_error", "masked_probs_max_abs_error")) < 1e-5
            results.append(errors)
    report = {
        "states": len(observations), "history_lengths": [len(x["history"]) for x in observations],
        "torch_version": torch.__version__, "parameters_per_network": q.parameter_count,
        "binary_path": str(args.binary.resolve()), "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "results": results, "pass": all(row["pass"] for row in results),
    }
    (base / "bridge-parity-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    assert report["pass"]


if __name__ == "__main__":
    main()
