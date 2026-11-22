"""Plot measured blueprint admission differences and actual lookup coverage."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dependencies", type=Path)
    args = parser.parse_args()
    if args.dependencies:
        sys.path.insert(0, str(args.dependencies.resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = json.loads(args.report.read_bytes())
    names = [name for name in data["inputs"]["arm_order"] if name.startswith("blueprint_")]
    labels = [name.replace("blueprint_", "").replace("_seed", " / seed ") for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    all_names = data["inputs"]["arm_order"]
    axes[0].barh(range(len(all_names)), [data["overall"]["bb100"][name] for name in all_names],
                 color=["#8796aa" if not name.startswith("blueprint_") else "#447cab" for name in all_names])
    axes[0].set_yticks(range(len(all_names)), [n.replace("blueprint_", "").replace("_", " ") for n in all_names])
    axes[0].axvline(0, color="black", linewidth=.7)
    axes[0].set(title="Whole-hand net returns", xlabel="BB / 100 after rake")
    pairs = [data["overall"]["paired_bb100"][f"{name}_minus_teacher"] for name in names]
    means = [p["mean"] for p in pairs]
    axes[1].errorbar(means, range(len(names)),
                     xerr=[[m-p["lower95"] for m,p in zip(means,pairs)],
                           [p["upper95"]-m for m,p in zip(means,pairs)]],
                     fmt="o", color="#b34f39", capsize=4)
    axes[1].set_yticks(range(len(names)), labels)
    axes[1].axvline(0, color="black", linewidth=.7)
    axes[1].set(title="Paired difference vs Teacher", xlabel="BB / 100, 95% deck-cluster intervals")
    streets = ("preflop", "flop", "turn", "river")
    for i, name in enumerate(names):
        coverage = data["policies"][name]["decision"]["coverage"]["by_street"]
        axes[2].plot(range(4), [100*(coverage[s]["learned_fraction"] or 0) for s in streets],
                     marker="o", label=labels[i])
    axes[2].set_xticks(range(4), streets)
    axes[2].set(title="Average-strategy lookup coverage", ylabel="% of Hero decisions", ylim=(-2, 102))
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Eight-seat 100BB self-play blueprint V1 — independent synthetic evaluation", fontsize=14)
    fig.supxlabel("Policies trained for 1,000 / 10,000 traversals. Unseen rows use uniform abstract-legal actions. This experiment does not establish human profitability.", fontsize=9)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
