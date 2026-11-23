"""Export an explicitly unlearned fold/check falsification control.

No poker observations, labels, losses, optimizer steps, or training opponents are
used. Both network heads have zero weights and fixed final biases. The engine's
legal mask removes fold when checking is free. This is a sanity comparison only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from neural_multiway.model import Network


def control_document(profile):
    network = Network().eval()
    with torch.no_grad():
        for value in network.parameters():
            value.zero_()
        network.head[-1].bias.fill_(-80.)
        network.head[-1].bias[0] = 80.
        network.head[-1].bias[1] = 0.
    exported = network.export()
    return {"version": 1, "profile": profile, "q": exported, "avg": exported,
            "metadata": {"seed": 9000001, "stage": 0,
                         "algorithm": "diagnostic constant fold-if-legal/check-otherwise control; not NFSP learning",
                         "feature_version": 1, "diagnostic_control_not_learned": True,
                         "counts_as_training_seed": False, "used_for_training": False,
                         "teacher_fallback": False, "teacher_labels": False,
                         "description": "All parameters zero except final biases [80,0,-80,...]. Engine legal masking leaves check/call when fold is unavailable. Falsification/sanity control only; no post-data formal acceptance gate is introduced."}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, default=Path("configs/neural-multiway-v1-profile.json"))
    parser.add_argument("--output", type=Path, default=Path("models/neural-multiway-v1/control-fold-check.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite an existing control artifact")
    document = control_document(json.loads(args.profile.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as target:
        json.dump(document, target, separators=(",", ":"), allow_nan=False)
        target.write("\n")
    print(json.dumps({"path": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "diagnostic_control_not_learned": True, "counts_as_training_seed": False}))


if __name__ == "__main__":
    main()
