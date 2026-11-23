"""Measured NFSP learning/resource ledger and standalone learning curves.

This reads existing artifacts only. It never trains, fills missing milestones,
or turns diagnostic observations into a final strength/convergence claim.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def logical_name(path):
    return path.name.removesuffix(".gz")


def discover_json(folder):
    # A local original and its exact compressed publication represent one run.
    selected = {}
    for path in sorted(list(folder.glob("*.json"))+list(folder.glob("*.json.gz"))):
        name = logical_name(path)
        if name not in selected or path.suffix == ".json":
            selected[name] = path
    return [selected[name] for name in sorted(selected)]


def read(path, provenance):
    path = Path(path)
    if not path.exists() and Path(str(path)+".gz").exists():
        path = Path(str(path)+".gz")
    stored = path.read_bytes()
    data = gzip.decompress(stored) if path.suffix == ".gz" else stored
    provenance.append({"path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                       "artifact_sha256":hashlib.sha256(stored).hexdigest(),"stored_bytes":len(stored),
                       "compression":"gzip" if path.suffix==".gz" else "none"})
    return json.loads(data)


def progress_rows(path, provenance, warnings):
    if not path.exists():
        return []
    raw = path.read_bytes()
    provenance.append({"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
    lines = raw.splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines)-1:
                raise
            warnings.append(f"Ignored incomplete last progress line in {path}")
    return rows


def sessions(rows, resources):
    """Stage counts and sampler CPU are cumulative; wall time resets on resume."""
    completed = {r["stage"]: r for r in resources}
    segments = []
    for row in rows:
        if not segments or (segments[-1] and (
            row["wall_seconds"] < segments[-1][-1]["wall_seconds"] or
            segments[-1][-1]["stage"] in completed)):
            segments.append([])
        segments[-1].append(row)
    result = []
    used = set()
    for segment in segments:
        last = segment[-1]
        resource = completed.get(last["stage"])
        if resource:
            used.add(last["stage"])
        result.append({"first_observed_stage": segment[0]["stage"], "last_observed_stage": last["stage"],
                       "status": "completed_invocation_resource_snapshot" if resource else "progress_only_active_or_interrupted",
                       "wall_seconds": resource["wall_seconds"] if resource else last["wall_seconds"],
                       "python_cpu_seconds": resource.get("python_cpu_seconds") if resource else None,
                       "last_cumulative_sampler_cpu_seconds": last.get("sampler_cpu_seconds")})
    for stage, resource in completed.items():
        if stage not in used:
            result.append({"last_observed_stage": stage, "status": "resource_without_matching_progress_endpoint",
                           "wall_seconds": resource["wall_seconds"], "python_cpu_seconds": resource.get("python_cpu_seconds")})
    return result


def summarize_seed(folder, provenance, warnings):
    rows = progress_rows(folder/"progress.jsonl", provenance, warnings)
    resources = [read(path, provenance) for path in sorted(folder.glob("resources-*.json"))]
    probes = []
    for path in sorted(folder.glob("probe-*.json"), key=lambda p: int(p.stem.split("-")[-1])):
        value = read(path, provenance)
        probes.append({"stage": int(path.stem.split("-")[-1]), "heldout_states": value.get("heldout_states"), "by_street": value.get("by_street", {})})
    session_rows = sessions(rows, resources)
    latest = max(rows+resources, key=lambda r: r.get("stage", -1), default={})
    telemetry = [sample for resource in resources for sample in resource.get("samples", [])]
    gpu = {}
    for field in ("gpu_util_percent", "gpu_memory_util_percent", "gpu_memory_mib", "gpu_power_watts"):
        values = [r[field] for r in telemetry if isinstance(r.get(field), (int, float))]
        gpu[field] = {"samples": len(values), "sample_mean": sum(values)/len(values) if values else None,
                      "sample_max": max(values) if values else None}
    curve = [{key: row.get(key) for key in ("stage", "full_hands", "br_samples", "q_updates", "average_updates", "wall_seconds", "sampler_cpu_seconds", "loss", "street_samples", "position_samples")} for row in rows]
    return {"seed": latest.get("seed", int(folder.name.removeprefix("seed"))),
            "latest_counts": {key: latest.get(key) for key in ("stage", "full_hands", "br_samples", "q_updates", "average_updates")},
            "published_policy_stages": sorted(int(p.stem.split("-")[-1]) for p in folder.glob("policy-*.json")),
            "counts_definition": "stage=collected decision transitions; full_hands=terminal deals; br_samples=cumulative BR-only reservoir insertions; Q/average updates are separate optimizer counts. These units are not interchangeable.",
            "sessions": session_rows,
            "observed_invocation_wall_seconds_sum": sum(r["wall_seconds"] for r in session_rows),
            "completed_invocation_python_cpu_seconds_sum": sum(r["python_cpu_seconds"] for r in session_rows if r.get("python_cpu_seconds") is not None),
            "cumulative_sampler_cpu_seconds": max((r.get("sampler_cpu_seconds", 0) for r in rows+resources), default=0),
            "resource_count": len(resources), "peak_sampled_rss_bytes": max((r.get("peak_sampled_rss_bytes", 0) for r in resources), default=None),
            "cuda_peak_allocated_bytes": max((r.get("cuda_peak_allocated_bytes") or 0 for r in resources), default=None),
            "gpu_telemetry_shared_device_descriptive": gpu,
            "progress_curve": curve, "probe_curve": probes}


def evaluation(value, path):
    names = value.get("inputs", {}).get("checkpoints", [])
    points = []
    for model in names:
        arm = model["arm"]
        key = f"{arm}_minus_random_legal"
        points.append({"arm": arm, "seed": model["seed"], "stage": model["stage_collected_decision_transitions"],
                       "overall_vs_random_bb100": value.get("overall", {}).get("paired_bb100", {}).get(key),
                       "original_three_vs_random_bb100": value.get("mandatory_original_three_sources", {}).get("paired_bb100", {}).get(key)})
    return {"path": str(path.resolve()), "completed": value.get("completed"), "diagnostic_only": value.get("diagnostic_only"),
            "phase": value.get("inputs", {}).get("phase"), "network":value.get("inputs",{}).get("network"), "ablation": value.get("ablation", "none"),
            "inputs_sha256": value.get("inputs_sha256"), "hero_hands": value.get("hero_hands"),
            "throughput": value.get("throughput"), "points": points,
            "formal_acceptance_as_recorded": value.get("formal_acceptance")}


def collect(generated, experiments, budget):
    provenance, warnings = [], []
    seeds = [summarize_seed(folder, provenance, warnings) for folder in sorted(generated.glob("seed[0-9]*")) if folder.is_dir()]
    evals, toy_curves, toy_summary, feature_attribution = [], [], None, []
    for path in discover_json(experiments):
        name=logical_name(path)
        # Avoid interpreting unrelated fixtures/manifests as result series.
        if not (name.startswith(("development-", "final", "ablation-", "attribution-", "toy-nfsp-")) or name == "toy-summary.json"):
            continue
        value = read(path, provenance)
        if value.get("format") == "zoom8-neural-independent-evaluation-v1":
            evals.append(evaluation(value, path))
        if value.get("format") == "zoom8-neural-terminal-feature-attribution-v1":
            feature_attribution.append({"path":str(path.resolve()),"result":value})
        if name == "toy-summary.json":
            toy_summary = value
        if name.startswith("toy-nfsp-"):
            for run in value.get("runs", []):
                toy_curves.append({"source": name, "game": run["game"], "seed": run["seed"],
                                   "elapsed_seconds": run.get("elapsed_seconds"), "counts": run.get("counts"),
                                   "curve": [{key: row.get(key) for key in ("episodes", "elapsed_seconds", "nash_conv", "exploitability")} for row in run.get("curve", [])]})
    return {"format": "zoom8-neural-measured-learning-resource-ledger-v1", "snapshot_utc": datetime.now(timezone.utc).isoformat(),
            "status": "measured_diagnostics_only_no_final_pass_claim", "budget_context": read(budget, provenance),
            "seeds": seeds, "evaluations": evals, "feature_attribution_as_recorded":feature_attribution, "toy_summary_as_recorded": toy_summary, "toy_learning_curves": toy_curves,
            "resource_totals": {"observed_training_invocation_wall_seconds_sum": sum(r["observed_invocation_wall_seconds_sum"] for r in seeds),
                                "training_sampler_cpu_seconds_sum_once_per_seed": sum(r["cumulative_sampler_cpu_seconds"] for r in seeds),
                                "completed_training_python_cpu_seconds_sum": sum(r["completed_invocation_python_cpu_seconds_sum"] for r in seeds)},
            "accounting_notes": ["Resume wall clocks reset: invocation/session wall is summed; sampler CPU counters are cumulative and counted once using each seed's maximum.",
                                 "Progress-only active/interrupted invocation time is observed to its last published row, not extrapolated to now; startup/finalization without resource snapshots may be missing.",
                                 "Summed process wall is not calendar elapsed time when processes overlap. Evaluation resource measurements are retained separately and not added to training CPU totals.",
                                 "GPU telemetry measures the shared physical device and is descriptive; utilization/power cannot be assigned exclusively to this training process. No GPU energy estimate is invented.",
                                 "Toy NashConv/exploitability uses each toy game's own payoff units. Poker probes measure output behavior, not strength. Missing checkpoints have no invented measurements."],
            "warnings": warnings, "provenance": provenance}


def plot(ledger, output, toy_source="toy-nfsp-200k.json"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    for seed in ledger["seeds"]:
        rows = seed["progress_curve"]
        x = [r["stage"] for r in rows]
        for ax, key in ((axes[0, 0], "q_loss"), (axes[0, 1], "average_loss")):
            valid = [(r["stage"], r["loss"].get(key)) for r in rows if r.get("loss") and r["loss"].get(key) is not None]
            if valid:
                ax.plot(*zip(*valid), label=f"seed {seed['seed']}", linewidth=1)
        for key, style in (("q_updates", "-"), ("average_updates", "--")):
            axes[0, 2].plot(x, [r[key] for r in rows], style, label=f"seed {seed['seed']} {key}", linewidth=1)
        probes = []
        for probe in seed["probe_curve"]:
            cells = list(probe["by_street"].values())
            count = sum(r["states"] for r in cells)
            if count:
                probes.append((probe["stage"], sum(r["mean_normalized_entropy"]*r["states"] for r in cells if r["states"])/count))
        if probes:
            axes[1, 0].plot(*zip(*probes), "o-", label=f"seed {seed['seed']}")
    seed_colors={seed["seed"]:f"C{i}" for i,seed in enumerate(ledger["seeds"])}
    # Never overlay greedy-Q, masked policies, repeated development batches or
    # the unlearned constant control as though they were average-policy stages.
    eligible=[r for r in ledger["evaluations"] if r["ablation"]=="none" and r["completed"] and r.get("network")=="average"]
    finals=[r for r in eligible if r["phase"]=="final" and not r["diagnostic_only"]]
    selected=max(finals or eligible,key=lambda r:(len(r["points"]),r.get("hero_hands") or 0),default=None)
    ledger["plot_evaluation_path"]=selected["path"] if selected else None
    if selected:
        for seed,color in seed_colors.items():
            points=sorted((p for p in selected["points"] if p["seed"]==seed and p["original_three_vs_random_bb100"] and p["original_three_vs_random_bb100"].get("lower95") is not None),key=lambda p:p["stage"])
            if points:
                means=[p["original_three_vs_random_bb100"]["mean"] for p in points]
                low=[m-p["original_three_vs_random_bb100"]["lower95"] for p,m in zip(points,means)]
                high=[p["original_three_vs_random_bb100"]["upper95"]-m for p,m in zip(points,means)]
                axes[1,1].errorbar([p["stage"] for p in points],means,yerr=[low,high],fmt="o-",capsize=2,color=color,label=f"seed {seed}")
    toy_runs = ledger["toy_learning_curves"]
    if toy_runs:
        source = toy_source if any(run["source"]==toy_source for run in toy_runs) else max(sorted({run["source"] for run in toy_runs}), key=lambda name:max((max((p["episodes"] for p in run["curve"]),default=0) for run in toy_runs if run["source"]==name),default=0))
        ledger["toy_plot_source"] = source
        selected = [run for run in toy_runs if run["source"]==source]
        games = sorted({run["game"] for run in selected})
        colors = {game:f"C{i}" for i,game in enumerate(games)}
        labels = set()
        for run in selected:
            points = [(r["episodes"], r["nash_conv"]) for r in run["curve"] if r.get("nash_conv") is not None]
            if points:
                label = run["game"] if run["game"] not in labels else None
                axes[1, 2].plot(*zip(*points), linewidth=1, color=colors[run["game"]], label=label, alpha=.8)
                labels.add(run["game"])
        axes[1,2].text(.02,.98,source+"; individual measured seeds",transform=axes[1,2].transAxes,va="top",fontsize=7)
    titles = ["Double-DQN batch loss", "Average-network cross-entropy", "Optimizer updates (Q and average)", "Check/call-fixture entropy (diagnostic)", "Original-three-source terminal improvement", "Toy NashConv (game-specific units)"]
    ylabels = ["loss", "cross-entropy", "cumulative updates", "normalized entropy", "BB/100 vs random; nominal CI95", "NashConv; lower is better"]
    for ax, title, ylabel in zip(axes.flat, titles, ylabels):
        ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel("collected decision transitions" if ax is not axes[1, 2] else "toy episodes")
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6, loc="best")
    axes[1, 1].axhline(0, color="black", linewidth=.7)
    fig.suptitle("Neural Multiway V1 — observed learning diagnostics; no final strength claim", fontsize=15)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", type=Path, default=ROOT/"experiments/generated/neural-multiway-v1")
    parser.add_argument("--experiments", type=Path, default=ROOT/"experiments/neural-multiway-v1")
    parser.add_argument("--budget-context", type=Path, default=ROOT/"experiments/neural-multiway-v1/resource-budget.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--toy-plot-source", default="toy-nfsp-200k.json")
    args = parser.parse_args()
    if args.output.exists() or args.plot.exists():
        raise FileExistsError("Ledger and plot must be new files; existing evidence is never overwritten")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.plot.parent.mkdir(parents=True,exist_ok=True)
    ledger = collect(args.generated, args.experiments, args.budget_context)
    plot(ledger, args.plot, args.toy_plot_source)
    ledger["learning_curve_png"] = {"path": str(args.plot.resolve()), "sha256": hashlib.sha256(args.plot.read_bytes()).hexdigest()}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(ledger, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"ledger": str(args.output), "plot": str(args.plot), "seeds": len(ledger["seeds"])}))


if __name__ == "__main__":
    main()
