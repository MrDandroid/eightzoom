"""Score actual full-hand returns on paired deals, including marginal lower-tail losses."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from verification.zoom8_selfplay.audit_growth300k import tick_row, verify_verdict
from verification.zoom8_selfplay.growth_adjudication import audit_formal_arm, tail_decision
from verification.zoom8_selfplay.score import FIELDS, interval, tails

SEEDS = (11, 22, 33)
STAGES = (500000, 1000000)
BB_TICKS = 200


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def as_deal_rows(values):
    # The two trailing axes are always independent deals and eight correlated seats.
    return np.moveaxis(values, -2, 0).reshape(values.shape[-2], -1)


def tail_influence(bb):
    """Use the exact fractional 10% mass of individual hand outcomes (each arm separately)."""
    marginal = tails(bb)
    n = bb.size
    k = min(n-1, n//10)
    quantile = float(np.partition(bb.ravel(), k)[k])
    clipped = np.minimum(bb, quantile).mean(axis=1)
    return marginal, quantile, (clipped-clipped.mean())/.10


def paired_group(early_ticks, late_ticks):
    early = as_deal_rows(early_ticks)/BB_TICKS
    late = as_deal_rows(late_ticks)/BB_TICKS
    check(early.shape == late.shape and len(early) > 1, "paired deals and seats required")
    n = len(early)
    old, q_old, i_old = tail_influence(early)
    new, q_new, i_new = tail_influence(late)
    tail_diff = new["cvar10_bb"] - old["cvar10_bb"]
    half = 1.96*(i_new-i_old).std(ddof=1)/math.sqrt(n)
    risk = dict(delta_cvar10_bb=tail_diff, ci95=[tail_diff-half,tail_diff+half],
                early=old, late=new, early_q10_bb=q_old, late_q10_bb=q_new,
                early_floor_saturated=old["cvar10_bb"] == -200,
                late_floor_saturated=new["cvar10_bb"] == -200)
    early_bust = (early == -200).mean(axis=1)
    late_bust = (late == -200).mean(axis=1)
    diff = interval(late_bust-early_bust)
    return dict(early=interval(early.mean(axis=1)), late=interval(late.mean(axis=1)),
                delta=interval((late-early).mean(axis=1)), tail_difference=risk,
                tail_decision=tail_decision(risk), full_stack_loss_pct=dict(
                    early=float(100*early_bust.mean()), late=float(100*late_bust.mean()),
                    delta_pp=diff["net_bb100"], ci95_pp=diff["ci95"]))


def compare(early, late, fold, practical):
    check(early.shape == late.shape and early.ndim == 4 and early.shape[:2] == (3,3)
          and early.shape[-1] == 8 and fold.shape == early.shape[1:], "expected three seeds, three fields, deals and seats")
    overall = paired_group(early, late)
    by_source = {name:paired_group(early[:,j],late[:,j]) for j,name in enumerate(FIELDS)}
    by_seed = {}
    for i, seed in enumerate(SEEDS):
        row = paired_group(early[i],late[i])
        row["by_source"] = {name:paired_group(early[i,j],late[i,j]) for j,name in enumerate(FIELDS)}
        by_seed[str(seed)] = row
    positives = sum(row["delta"]["net_bb100"] > 0 for row in by_seed.values())
    adverse = [name for name,r in by_source.items() if r["delta"]["ci95"][1] < 0]
    delta = overall["delta"]
    growth = bool(delta["net_bb100"] >= practical and delta["ci95"][0] > 0 and positives >= 2)
    fold_diff = interval(as_deal_rows(late - fold).mean(axis=1)/BB_TICKS)
    fail = []
    if delta["ci95"][1] < practical:
        fail.append("practical improvement excluded")
    if adverse:
        fail.append("adverse opponent source")
    if fold_diff["ci95"][1] < 0:
        fail.append("late benchmark below fold/free check")
    if overall["tail_decision"] == "SIGNIFICANT_REGRESSION":
        fail.append("significant lower-tail decline")
    passed = bool(growth and not fail and overall["tail_decision"] == "NO_OBSERVED_REGRESSION")
    verdict = "PASS" if passed else "FAIL" if fail else "INCONCLUSIVE"
    gate = dict(conclusion=verdict, growth_evidence_pass=growth, quality_promotion_pass=passed,
                positive_seeds=positives, failing_gates=fail, adverse_sources=adverse)
    # Independent legacy adjudication consumes raw ticks and computes all four gate components afresh.
    independent = verify_verdict(early,late,fold,gate,practical)
    return dict(gate=gate, overall=overall, by_seed=by_seed, by_source=by_source,
                late_minus_fold=fold_diff, independent_gate=independent,
                fold_free_check=interval(as_deal_rows(fold).mean(axis=1)/BB_TICKS))


def learned(path, model, f):
    n = f["clusters"]
    manifest = model["manifest"]
    data = np.empty((len(FIELDS), n, 8), dtype=np.int64)
    seen = np.zeros(data.shape[:2], dtype=bool)
    summary = None
    with path.open("rb") as stream:
        header = json.loads(next(stream))
        info = read(manifest)
        check(header["type"] == "protocol" and header["version"] == "zoom8-multiseed-payoff-v1"
              and header["phase"] == "fresh" and header["fields"] == 3 and header["hero_rotations"] == 8
              and header["training_seed"] == model["seed"] and header["stage"] == model["stage"]
              and header["arm"] == manifest and header["game"] == f["config"]["game"]
              and header["sizing"] == f["config"]["sizing"], "wrong fresh model or rules")
        audit_formal_arm(info, header, seed=model["seed"], stage=model["stage"], digest=sha(manifest),
                         frozen_digest=model["sha256"],clusters=n,deck=f["deck_seed"])
        for line in stream:
            row = json.loads(line)
            check(summary is None, "data after native summary")
            if row["type"] == "summary":
                summary = row
                continue
            check(row["type"] == "cluster", "unexpected outcome record")
            field, c, ticks = tick_row(row,n,manifest)
            check(not seen[field,c] and np.all((-40000 <= ticks) & (ticks <= 280000))
                  and max(row["rake_ticks"]) <= 2000, "duplicate or invalid payoff/rake")
            seen[field,c] = True
            data[field,c] = ticks
    check(seen.all() and summary is not None and summary["complete_hands"] == n*24
          and summary["illegal_count"] == summary["conservation_failures"] == 0, "incomplete native returns")
    integrity = read(path.parent/"integrity.json")
    check(integrity["unchanged_after_evaluation"] is True and integrity["consumed_sha256"] == header["consumed_sha256"]
          and integrity["arm"] == manifest, "model integrity does not match actual policy inputs")
    return data


def read_controls(path, freeze):
    loader = importlib.util.spec_from_file_location("frozen_paired_scores",HERE.parent/"zoom8-late-paired-v1/score.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module.fold_ticks(path,freeze)


def score(freeze, directory, receipt):
    f = read(freeze)
    proof = read(receipt)
    check(f["fields"] == FIELDS and f["config"]["game"]["bb"] == BB_TICKS and f["config"]["game"]["cap_bb"] == 10
          and f["config"]["game"]["stacks"] == [40000]*8, "wrong rules or fields")
    check(proof["accepted"] is True and proof["freeze_sha256"] == sha(freeze)
          and proof["deck_seed"] == f["deck_seed"] and proof["clusters"] == f["clusters"], "incorrect technical receipt")
    models = {(m["seed"],m["stage"]):m for m in f["models"]}
    check(len(f["models"]) == len(models) == 6 and set(models) == {(s,t) for s in SEEDS for t in STAGES}, "expected six frozen arms")
    arms = {}
    for (s,t), model in models.items():
        name = f"seed-{s}-{t}/fresh.jsonl"
        path = directory/name
        check(sha(path) == proof["raw_sha256"][name], "unverified model raw")
        arms[s,t] = learned(path,model,f)
    control = directory/"controls.jsonl"
    check(sha(control) == proof["raw_sha256"]["controls.jsonl"], "unverified controls")
    fold = read_controls(control,f)
    early,late = [np.stack([arms[s,t] for s in SEEDS]) for t in STAGES]
    result = compare(early,late,fold,f["practical_bb100"])
    result.update(freeze_sha256=sha(freeze), verified_sha256=sha(receipt), raw_sha256=proof["raw_sha256"],
                  clusters=f["clusters"], full_hands_per_model=f["clusters"]*24, deck_seed=f["deck_seed"],
                  method="Three fixed training seeds, three synthetic fields and eight seat rotations per independent deck. "
                         "Net gains are original BB/100. CVaR10 is fractional 10% tail mass in original BB per hand, measured "
                         "on each arm's pooled actual hand outcomes. Deal-paired influence interval; point masses limit inference. "
                         "Full-stack loss is -200BB of net payoff, reported in percentage points. Subgroup intervals nominal.")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze","rawdir","receipt","result"):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    result = score(a.freeze,a.rawdir,a.receipt)
    with a.result.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["gate"]),flush=True)
