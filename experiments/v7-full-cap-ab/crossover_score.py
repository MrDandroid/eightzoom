"""Score the four frozen crossover policies on paired deck clusters."""
import argparse
import json
from pathlib import Path

import numpy as np

from score import BOOTSTRAP_SEED, REPLICATES, Tail, ci, read_span


FILES = {
    "RR": "reject",
    "RS": "old_reject_new_shared",
    "SR": "old_shared_new_reject",
    "SS": "shared",
}
FIELDS = ["rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag"]
# First letter chooses the exact-table policy; second chooses the overflow policy.
CONTRASTS = {
    "RS-RR": {"RS": 1, "RR": -1},
    "SR-RR": {"SR": 1, "RR": -1},
    "SS-RR": {"SS": 1, "RR": -1},
    "SS-SR": {"SS": 1, "SR": -1},
    "SS-RS": {"SS": 1, "RS": -1},
    "interaction": {"SS": 1, "SR": -1, "RS": -1, "RR": 1},
}


def read_paired(directory, arms, spans, expected_seed):
    templates = {}
    identities = {}
    field_data = {}
    for arm in arms:
        blocks = []
        for k in spans:
            label = FILES[arm]
            header, ids, ticks, _, _ = read_span(directory / f"{label}-{k}.jsonl", label, k)
            if header["fields"] != FIELDS or (expected_seed is not None and header["seed"] != expected_seed):
                raise ValueError("unexpected frozen field or deck seed")
            meta = {key: val for key, val in header.items() if key != "arm"}
            if templates.setdefault(k, meta) != meta or identities.setdefault(k, ids) != ids:
                raise ValueError("policies differ in deck, frame or evaluation protocol")
            blocks.append(ticks)
        field_data[arm] = np.concatenate(blocks)
    first = templates[spans[0]]
    for h in templates.values():
        constants = {k for k in first if k not in {"snapshot_index", "first_cluster"}}
        if h.keys() != first.keys() or any(h[k] != first[k] for k in constants):
            raise ValueError("mismatched span configuration")
    ids = [identity for k in spans for identity in identities[k]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate deck and stack identities across spans")
    return first, field_data, [len(identities[k]) for k in spans]


class Panel:
    def __init__(self, ticks, bb):
        n, seats = ticks.shape
        self.mean_ticks = ticks.sum(axis=1)
        self.net_factor = 100.0 / (bb * n * seats)
        self.tail = Tail(ticks)
        self.bb = bb

    def estimate(self, counts):
        return np.array([float(counts @ self.mean_ticks) * self.net_factor,
                         self.tail.value(counts) / self.bb])


def contrast(estimates, coefficients):
    return sum(k * estimates[name] for name, k in coefficients.items())


def score(mode, directory, expected_seed=None):
    if mode not in {"diagnostic", "holdout"}:
        raise ValueError("unknown crossover mode")
    arms = list(FILES) if mode == "diagnostic" else ["RR", "RS"]
    spans = [3] if mode == "diagnostic" else list(range(4))
    header, ticks, span_sizes = read_paired(Path(directory), arms, spans, expected_seed)
    contrasts = {k: c for k, c in CONTRASTS.items() if c.keys() <= set(arms)}
    n = sum(span_sizes)
    field_names = [*FIELDS, "all"]
    panels = {}
    for f, field_name in enumerate(field_names):
        panels[field_name] = {
            arm: Panel(table[:, f, :] if f < len(FIELDS) else table.reshape(n, -1), header["ticks_per_bb"])
            for arm, table in ticks.items()
        }
    ones = np.ones(n, dtype=np.int64)
    point = {field: {a: p.estimate(ones) for a, p in by_arm.items()} for field, by_arm in panels.items()}
    # Re-estimate the pooled tail for each policy on every draw before differencing.
    # A tail of paired hand differences would estimate a different quantity.
    draws = {field: {a: np.empty((REPLICATES, 2)) for a in arms} for field in field_names}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for i in range(REPLICATES):
        counts = np.concatenate([np.bincount(rng.integers(s, size=s), minlength=s) for s in span_sizes])
        for field, by_arm in panels.items():
            for a, p in by_arm.items():
                draws[field][a][i] = p.estimate(counts)

    scores = {}
    for field in field_names:
        summary = {}
        for name, coefficients in contrasts.items():
            net, tail = contrast(point[field], coefficients)
            boot = contrast(draws[field], coefficients)
            summary[name] = {
                "net_delta_bb100": float(net),
                "net_delta_ci95_bb100": ci(boot[:, 0]),
                "cvar_delta_bb_hand": float(tail),
                "cvar_delta_ci95_bb_hand": ci(boot[:, 1]),
            }
        scores[field] = {
            "hands_per_arm": n * 8 * (3 if field == "all" else 1),
            "arms": {a: {"net_bb100": float(v[0]), "cvar10_bb_hand": float(v[1])} for a, v in point[field].items()},
            "contrasts": summary,
        }
    return {
        "mode": mode, "deck_seed": header["seed"], "clusters": n, "span_sizes": span_sizes,
        "arms": {a: FILES[a] for a in arms}, "contrast_weights": contrasts,
        "bootstrap": {"unit": "paired deck cluster within span", "seed": BOOTSTRAP_SEED,
                      "replicates": REPLICATES, "interval": "pointwise paired percentile 95%"},
        "cvar_definition": "Mean of worst 10% of net hand outcomes per arm including fractional boundary; a positive difference is safer.",
        "illegal_actions": 0, "settlement_errors": 0, "scores": scores,
    }


def self_check():
    # Four cells with known non-additivity.
    synthetic = {k: np.array(v) for k, v in
                 {"RR": [10, -4], "RS": [15, -2], "SR": [12, -3], "SS": [24, -1]}.items()}
    np.testing.assert_array_equal(contrast(synthetic, CONTRASTS["interaction"]), [7, 0])
    # Thirty-two observations give fractional mass 3.2 in the tail. Repeated
    # clusters must contribute all their seats together to that tail.
    ticks = np.arange(32, dtype=np.int64).reshape(4, 8) - 20
    weights = np.array([0, 2, 1, 1], dtype=np.int64)
    expanded = np.sort(ticks[np.repeat(np.arange(4), weights)].ravel())
    truth = (expanded[:3].sum() + 0.2 * expanded[3]) / 3.2
    np.testing.assert_allclose(Panel(ticks, 1).estimate(weights), [expanded.mean()*100, truth])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["diagnostic", "holdout", "self-check"])
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--expected-seed", type=int)
    args = parser.parse_args()
    self_check()
    if args.mode != "self-check":
        if args.directory is None or args.output is None:
            parser.error("directory and output are required for scoring")
        report = score(args.mode, args.directory, args.expected_seed)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
