"""Development-only paired terminal attribution; never trains or changes a policy.

Each input is a separate complete neural-eval run with identical models, binary,
decks, populations, legal menus and policy random keys. Only neural observations
differ. Report normal minus masked payoff, including mandatory independent sources.
"""
import argparse
import hashlib
import gzip
import json
import math
from pathlib import Path


def artifact(path):
    path = Path(path)
    if not path.exists() and Path(str(path)+".gz").exists():
        path = Path(str(path)+".gz")
    stored = path.read_bytes()
    decoded = gzip.decompress(stored) if path.suffix == ".gz" else stored
    return json.loads(decoded), {"path":str(path.resolve()),"sha256":hashlib.sha256(decoded).hexdigest(),
                                 "artifact_sha256":hashlib.sha256(stored).hexdigest(),
                                 "bytes":len(decoded),"stored_bytes":len(stored),
                                 "compression":"gzip" if path.suffix==".gz" else "none"}


def sha(path):
    # Existing hashes always identify original JSON bytes, including for gzip.
    return artifact(path)[1]["sha256"]


def paired_summary(groups):
    n = sum(count for group in groups for _, count in group)
    mean = sum(net for group in groups for net, _ in group) / n if n else None
    variance = 0.0
    estimable = bool(groups) and all(len(group) >= 2 for group in groups)
    if estimable:
        for group in groups:
            residuals = [net - mean * count for net, count in group]
            k = len(group)
            variance += max(0.0, sum(x*x for x in residuals) - sum(residuals)**2/k) * k/(k-1)
    # Utilities are ticks; BB is exactly 200 ticks.
    half = 1.96 * math.sqrt(variance) / n * 0.5 if estimable and n else None
    value = mean * 0.5 if mean is not None else None
    return {"terminal_hands": n, "clusters": sum(map(len, groups)),
            "normal_minus_masked_bb100": value,
            "lower95": value-half if half is not None else None,
            "upper95": value+half if half is not None else None}


def compare(normal, masked):
    if not normal["completed"] or not masked["completed"]:
        raise ValueError("Attribution requires complete matched diagnostic runs")
    if normal.get("ablation", "none") != "none" or masked.get("ablation") not in ("cards", "history", "cards_postflop", "history_postflop"):
        raise ValueError("Expected normal and cards/history-masked reports")
    fields = ["network", "deck_domain", "deal_seed_domain", "population_seed_domain",
              "population_seeds", "deals_per_cell", "cluster_deals", "stack_bb",
              "stacks_btn_first_ticks", "arm_order", "source_order", "style_order",
              "fees", "on_menu_opponents", "teacher_sha256", "student_sha256", "blueprint_v1_sha256", "anchor_sha256", "blueprint_profile_sha256", "checkpoints", "historical_pools", "executable_sha256",
              "engine_source_sha256", "opponent_source_sha256", "benchmark_source_sha256",
              "newparams_npc_source_sha256", "neural_inference_source_sha256"]
    for field in fields:
        if field not in normal["inputs"] or normal["inputs"][field] != masked["inputs"].get(field):
            raise ValueError(f"Unmatched inputs: {field}")
    names = normal["inputs"]["arm_order"]
    source_names = normal["inputs"]["source_order"]
    left = {(r["source"], r["style"]): r for r in normal["paired_deck_clusters"]}
    right = {(r["source"], r["style"]): r for r in masked["paired_deck_clusters"]}
    if left.keys() != right.keys():
        raise ValueError("Source/style strata differ")
    groups = {name: [] for name in names}
    original = {name: [] for name in names}
    by_source = {source: {name: [] for name in names} for source in source_names}
    for key, row in left.items():
        other = right[key]
        if row["cluster_indices"] != other["cluster_indices"]:
            raise ValueError("Independent cluster indices differ")
        clusters = row["cluster_indices"]
        for name in names:
            arm = names.index(name)
            values = []
            for ci, a, b in zip(clusters, row["all_net_ticks_by_arm"], other["all_net_ticks_by_arm"]):
                aa = [o for o in row["terminal_outcomes"] if o["cluster_index"] == ci]
                bb = [o for o in other["terminal_outcomes"] if o["cluster_index"] == ci]
                ids = lambda outcomes: [(o["deck_index"], o["position"]) for o in outcomes]
                if ids(aa) != ids(bb) or len(aa) != normal["inputs"]["cluster_deals"] * 8:
                    raise ValueError("Deck/Hero pair identities differ")
                if sum(o["net_ticks_by_arm"][arm] for o in aa) != a[arm] or sum(o["net_ticks_by_arm"][arm] for o in bb) != b[arm]:
                    raise ValueError("Raw terminal utilities do not reconstruct cluster sums")
                values.append((a[arm]-b[arm], len(aa)))
            groups[name].append(values)
            by_source[key[0]][name].append(values)
            if key[0] in source_names[:3]:
                original[name].append(values)
    summarize = lambda data: {name: paired_summary(gs) for name, gs in data.items()}
    return {"ablation": masked["ablation"], "overall": summarize(groups),
            "mandatory_original_three_sources": summarize(original),
            "by_source": {source: summarize(data) for source, data in by_source.items()},
            "control_note": "Random and frozen Blueprint should match exactly; Teacher/Student may have deadline-sensitive baseline variation. Historical Teacher opponent pools remain descriptive; original-three-source inference is mandatory.",
            "interpretation": "Positive normal-minus-masked evidence attributes useful terminal performance to the removed feature channel on these held-out trajectories. A null/negative interval does not establish useful generalization from that channel. Coverage and nonuniform outputs alone are insufficient. This diagnostic is not a final feasibility exam."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", required=True)
    parser.add_argument("--masked", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    normal, normal_provenance = artifact(args.normal)
    result = {"format": "zoom8-neural-terminal-feature-attribution-v1",
              "diagnostic_only": True, "normal_sha256": normal_provenance["sha256"],
              "normal_artifact":normal_provenance,"comparisons":[]}
    for path in args.masked:
        masked, provenance = artifact(path)
        result["comparisons"].append({"masked_sha256":provenance["sha256"],"masked_artifact":provenance,**compare(normal,masked)})
    with open(args.output, "x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
