"""Check the eight-seat search-table entry against the frozen 2,009,000 model.

python -m verification.zoom8_selfplay.search_off_replay E:/eightzoom/outputs/NEW_DIRECTORY
"""
import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import subprocess

ROOT = Path("E:/eightzoom")
REPO = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "outputs/zoom8-result-check-1796268511081327900"
BUCKETS = ROOT / "data/eightzoom-real-v1-20261124/buckets-200"
CLUSTERS = 32
FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
DECISION_FIELDS = ("hero", "street", "pot", "to_call", "bucket", "key", "menu",
                   "probabilities", "source", "action")


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(reference, frozen_scores, requests, model, seed):
    """Bind the new action trace to preexisting per-deal outcomes, before inference."""
    baseline = {(r["field"], r["cluster"]): r for r in records(frozen_scores)
                if r["type"] == "cluster" and r["cluster"] < CLUSTERS}
    expected_keys = {(f, c, h) for f in FIELDS for c in range(CLUSTERS) for h in range(8)}
    terminals = set()
    decision_counts = [[0] * 4 for _ in range(4)]
    current_decisions = []
    protocol = integrity = summary = False
    with requests.open("x", encoding="utf-8") as out:
        for r in records(reference):
            kind = r["type"]
            if kind == "protocol":
                hashes = {Path(p): h for p, h in r["consumed_sha256"].items()}
                protocol = (r["deck_seed"] == seed and r["clusters_per_field"] == CLUSTERS
                            and hashes.get(Path(model["path"])) == model["sha256"])
            elif kind == "model_integrity":
                integrity = r["unchanged_after_evaluation"]
            elif kind == "summary":
                summary = (r["complete_hands"] == len(expected_keys) and r["counts"] == decision_counts
                           and r["illegal_count"] == 0 and r["conservation_failures"] == 0)
            elif kind == "decision":
                current_decisions.append(r)
                count = decision_counts[r["street"]]
                count[0] += 1
                count[{"matched": 1, "empty_uniform": 2, "missing_uniform": 3}[r["source"]]] += 1
                query = {k: r[k] for k in ("hero", "hole", "board", "history", "draw")}
                out.write(json.dumps(dict(type="decide", **query)) + "\n")
            elif kind == "terminal":
                key = r["field"], r["cluster"], r["hero"]
                old = baseline[key[:2]]
                require(key not in terminals and old["rake_ticks"][key[2]] == r["rake"]
                        and old["returns_ticks"][key[2]] == r["payoffs"][key[2]],
                        f"frozen hand mismatch {key}")
                last_step = 0
                for d in current_decisions:
                    step = d["step"]
                    require((d["field"], d["cluster"], d["hero"]) == key and last_step < step
                            and d["history"] + [d["action"]] == r["history"][:step],
                            f"decision disconnected from hand {key} step {step}")
                    last_step = step
                current_decisions.clear()
                terminals.add(key)
                out.write(json.dumps(dict(type="settlement", deck=r["deck"], history=r["history"])) + "\n")
    require(protocol and integrity and summary and not current_decisions and terminals == expected_keys,
            "reference is incomplete or unbound")


def compare(reference, replies):
    totals, sources, streets = Counter(), Counter(), Counter()
    rows = (r for r in records(reference) if r["type"] in ("decision", "terminal"))
    for r, actual in zip_longest(rows, records(replies)):
        require(r is not None and actual is not None, "different number of records")
        decision = r["type"] == "decision"
        for k in DECISION_FIELDS if decision else ("rake", "payoffs"):
            require(r[k] == actual[k], f"{r['field']} cluster {r['cluster']} seat {r['hero']} "
                    f"step {r.get('step')} {k}: {actual[k]} != {r[k]}")
        if decision:
            require(actual["search_enabled"] is False, "search enabled")
            streets[r["street"]] += 1
            sources[r["source"]] += 1
        totals[r["type"]] += 1
    require(set(streets) == {0, 1, 2, 3}, "missing street")
    require(set(sources) == {"matched", "empty_uniform", "missing_uniform"}, "missing policy source")
    return dict(rows=dict(totals), policy_sources=dict(sources), decisions_by_street=dict(streets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="Reuse a completed verified reference trace")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((FROZEN / "freeze.json").read_bytes())
    model = freeze["models"]["2009000"]
    seed = freeze["deck_seed"]
    require(digest(Path(model["path"])) == model["sha256"], "bad model identity")
    evaluator = ROOT / "build/zoom8-rolling-v1/release/evaluate_growth.exe"
    program = REPO / "candidate/target/release/pluribus.exe"
    ref = args.reference or out / "reference.jsonl"
    if args.reference is None:
        subprocess.run([evaluator, model["path"], BUCKETS, str(CLUSTERS), str(seed), ref,
                        "--live-checkpoint", "--decision-trace"], check=True)
    queries, replies = out / "requests.jsonl", out / "replies.jsonl"
    frozen_scores = FROZEN / "evaluate-2009000.jsonl"
    prepare(ref, frozen_scores, queries, model, seed)
    with queries.open("rb") as inp, replies.open("xb") as result:
        subprocess.run([program, "zoom8-search", "--manifest", model["path"], "--buckets", BUCKETS,
                        "--live-checkpoint"], stdin=inp, stdout=result, check=True)
    result = dict(status="PASS", checkpoint_sha256=model["sha256"], seed=seed, clusters=CLUSTERS,
                  fields=FIELDS, **compare(ref, replies),
                  sha256={p.name: digest(p) for p in (evaluator, program, frozen_scores, ref, queries, replies)})
    with (out / "result.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
