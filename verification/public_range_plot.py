"""Render the exported independent calibration bins with matplotlib."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dependencies", type=Path)
    args = parser.parse_args()
    if args.dependencies:
        sys.path.insert(0, str(args.dependencies.resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = json.loads(args.scores.read_bytes())
    groups = data["scores"]["public_action"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), layout="constrained")
    for ax, key in zip(axes.flat, ("source", "street", "position", "depth", "style", "size", "split")):
        for label, group in groups[key].items():
            model = group["models"]["candidate"]
            bins = model["top_calibration"]["bins"]
            pairs = [(b["mean_confidence"], b["frequency"]) for b in bins if b["n"] >= 3]
            if pairs:
                ax.plot(*zip(*pairs), marker="o", markersize=3, linewidth=1, label=f'{label} (n={model["n"]})')
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=key, xlabel="Predicted confidence", ylabel="Observed frequency")
        ax.legend(fontsize=6, loc="upper left")
        ax.grid(alpha=.2)
    ax = axes.flat[-1]
    overall = groups["overall"]["all"]["models"]["candidate"]
    if overall:
        for action, table in overall["action_calibration"].items():
            pairs = [(b["mean_confidence"], b["frequency"]) for b in table["bins"] if b["n"] >= 3]
            if pairs:
                ax.plot(*zip(*pairs), marker="o", markersize=3, linewidth=1, label=action)
    else:
        # Merge public bins by actual action across every fixed source.
        for action, group in groups["action"].items():
            table = group["models"]["candidate"]["action_calibration"][action]
            pairs = [(b["mean_confidence"], b["frequency"]) for b in table["bins"] if b["n"] >= 3]
            if pairs:
                ax.plot(*zip(*pairs), marker="o", markersize=3, linewidth=1, label=action)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), title="Action class (one vs rest)", xlabel="Predicted probability", ylabel="Observed frequency")
    ax.legend(fontsize=6, loc="upper left")
    ax.grid(alpha=.2)
    fig.suptitle("Public-history range V1 — independent synthetic public-action calibration", fontsize=16)
    fig.supxlabel("Size/realized-action subsets are selection-conditioned. Sparse bins (<3 rows) omitted only from the drawing.", fontsize=9)
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
