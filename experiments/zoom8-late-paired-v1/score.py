"""Score the frozen seed-11 1M vs 2.009M comparison from integer terminal returns."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verification.zoom8_selfplay.audit_growth300k import learned, tick_row
from verification.zoom8_selfplay.growth_adjudication import audit_formal_arm, tail_decision
from verification.zoom8_selfplay.score import FIELDS, interval, tails


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checked_rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] == "cluster":
                check(all(-40_000 <= x <= 280_000 for x in row["returns_ticks"]), "payoff exceeds stack bounds")
                check(all(0 <= x <= 2000 for x in row["rake_ticks"]), "rake outside 10 BB cap")
            yield row


def model_ticks(path, spec, protocol):
    n = protocol["clusters"]
    manifest_path = spec["manifest"]
    manifest = read(manifest_path)
    ticks, runtime = learned(path, manifest_path, n)
    audit_formal_arm(manifest, runtime, seed=11, stage=spec["stage"], digest=sha(manifest_path),
                     frozen_digest=spec["sha256"], clusters=n, deck=protocol["deck_seed"])
    check(runtime["arm"] == manifest_path and spec["seed"] == 11 and spec["clusters"] == n, "wrong frozen model")
    check(runtime["game"] == protocol["config"]["game"] and runtime["sizing"] == protocol["config"]["sizing"],
          "runtime game or menu differs from freeze")
    check(manifest["profile"]["original_bb_ticks"] == 200 and manifest["profile"]["tick_units_per_chip"] == 100,
          "incorrect original BB / Chip units")
    for item in (manifest["post_model"], manifest["storage_archive"]):
        check(runtime["consumed_sha256"].get(item["path"]) == item["sha256"], "policy file differs from manifest")
    for file, digest in manifest["bucket_sha256"].items():
        check(runtime["consumed_sha256"].get(str(Path(protocol["buckets"])/file)) == digest, "bucket hash mismatch")
    integrity_rows = 0
    for row in checked_rows(path):
        if row["type"] == "summary":
            check(row["arm"] == manifest_path, "wrong lookup summary")
            check(row["counter_order"] == ["decisions", "informed_or_matched", "empty_uniform", "missing_uniform"],
                  "unknown lookup counter layout")
            check(all(type(x) is int for street in row["counts"] for x in street), "noninteger lookup counts")
            counts = row["counts"]
        elif row["type"] == "model_integrity":
            integrity_rows += 1
            check(row["arm"] == manifest_path, "wrong integrity row")
    check(integrity_rows == 1, "expected exactly one end-of-run integrity row")
    return ticks, counts


def fold_ticks(path, protocol):
    n = protocol["clusters"]
    names = ("fold_free_check", "uniform")
    fold = np.empty((3,n,8), dtype=np.int64)
    seen = {name: np.zeros((3,n), dtype=bool) for name in names}
    rakes = dict.fromkeys(names, 0)
    summaries = set()
    rows = checked_rows(path)
    runtime = next(rows)
    check(runtime["type"] == "protocol" and runtime["configuration"] == protocol["config"]
          and runtime["deck_seed"] == protocol["deck_seed"] and runtime["clusters_per_field"] == n
          and runtime["original_bb_ticks"] == 200 and runtime["models"] == []
          and runtime["fields"] == 3 and runtime["hero_rotations"] == 8, "invalid control protocol")
    for row in rows:
        name = row.get("arm")
        check(name in names, "unexpected control")
        if row["type"] == "cluster":
            f, c, ticks = tick_row(row,n,name)
            check(not seen[name][f,c] and name not in summaries, "duplicate or out-of-order control")
            seen[name][f,c] = True
            rakes[name] += sum(row["rake_ticks"])
            if name == "fold_free_check":
                fold[f,c] = ticks
        elif row["type"] == "summary":
            check(name not in summaries and row["complete_hands"] == 24*n and row["accepted"] is True
                  and row["illegal_count"] == row["conservation_failures"] == 0 and seen[name].all()
                  and row["total_rake_ticks"] == rakes[name], "invalid control summary or incomplete control")
            summaries.add(name)
        else:
            raise ValueError("unexpected record type in control arm")
    check(summaries == set(names), "missing control summary")
    return fold


def coverage(counts):
    out = {}
    for street, (total, match, empty, missing) in zip(("preflop","flop","turn","river"), counts):
        out[street] = dict(decisions=total, matched=match, empty_uniform=empty, missing_uniform=missing,
                           matched_pct=100*match/total if total else None)
    return out


def summary(values, counts=None):
    out = dict(overall=interval(values.mean(axis=(0,2))), by_source={
        name: interval(row.mean(axis=1)) for name, row in zip(FIELDS,values)},
        full_stack_loss_pct=100*float((values == -200).mean()), **tails(values))
    if counts is not None:
        out["coverage"] = coverage(counts)
    return out


def lower_tail_change(late, early):
    # Same fractional lower-tail mass and per-deal influence interval as growth_adjudication,
    # conditional here on one training seed.
    def influence(x):
        ordered = np.sort(x.ravel())
        mass = .1 * len(ordered)
        whole = int(mass)
        q = float(ordered[whole])
        point = (ordered[:whole].sum() + (mass-whole)*q)/mass
        clipped = np.minimum(x,q)
        return float(point), (clipped-clipped.mean())/.1, q
    later, li, lq = influence(late)
    earlier, ei, eq = influence(early)
    clusters = (li-ei).mean(axis=(0,2))
    half = 1.96*clusters.std(ddof=1)/math.sqrt(len(clusters))
    change = later-earlier
    return dict(delta_cvar10_bb=change, ci95=[change-half,change+half], late_cvar10_bb=later,
                early_cvar10_bb=earlier, late_quantile=lq, early_quantile=eq,
                independent_deal_clusters=len(clusters), method="paired deck-cluster asymptotic influence interval; "
                "conditional on seed 11; point masses at the tail quantile limit regularity")


def independent_tick_interval(delta):
    # Each cluster contains 3 fields x 8 rotated seats. Scale net ticks directly to BB/100.
    deck_points = [int(x)/48 for x in delta.sum(axis=(0,2), dtype=np.int64)]
    point = statistics.mean(deck_points)
    half = 1.96*statistics.stdev(deck_points)/math.sqrt(len(deck_points))
    return dict(net_bb100=point,ci95=[point-half, point+half], independent_deal_clusters=len(deck_points))


def compare(early_ticks, late_ticks, fold_ticks_array, practical):
    early,late,fold = [v/200 for v in (early_ticks,late_ticks,fold_ticks_array)]
    delta = late-early
    paired = interval(delta.mean(axis=(0,2)))
    audit = independent_tick_interval(late_ticks-early_ticks)
    check(np.allclose([paired["net_bb100"], *paired["ci95"]], [audit["net_bb100"], *audit["ci95"]],
                      rtol=0, atol=1e-9), "independent tick-based contrast differs")
    fields = {name:interval(row.mean(axis=1)) for name,row in zip(FIELDS,delta)}
    fold_diff = interval((late-fold).mean(axis=(0,2)))
    risk = lower_tail_change(late,early)
    risk_state = tail_decision(risk)
    adverse = [name for name,entry in fields.items() if entry["ci95"][1] < 0]
    growth = paired["net_bb100"] >= practical and paired["ci95"][0] > 0
    reasons = []
    if paired["ci95"][1] < practical:
        reasons.append("practical gain excluded by the paired interval")
    if adverse:
        reasons.append("adverse source: "+", ".join(adverse))
    if fold_diff["ci95"][1] < 0:
        reasons.append("late significantly below fold/free check")
    if risk_state == "SIGNIFICANT_REGRESSION":
        reasons.append("significant CVaR10 deterioration")
    if reasons:
        verdict = "FAIL"
    elif growth and risk_state == "NO_OBSERVED_REGRESSION":
        verdict = "CALL FOR REPLICATION"
    else:
        verdict = "INCONCLUSIVE"
    loss = interval(((late == -200).astype(float)-(early == -200)).mean(axis=(0,2)))
    return dict(decision=verdict, failing_gates=reasons, single_seed_growth_gate=growth, promotion=False,
                paired_delta=paired, independent_tick_delta=audit, by_source=fields, late_minus_fold=fold_diff,
                tail_difference=risk, tail_decision=risk_state, adverse_sources=adverse,
                full_stack_loss_change=dict(percentage_points=loss["net_bb100"], ci95_pp=loss["ci95"]))


def score(freeze_path, directory):
    f = read(freeze_path)
    check(f["fields"] == list(FIELDS) and f["config"]["game"]["bb"] == 200 and f["config"]["game"]["cap_bb"] == 10
          and f["config"]["game"]["stacks"] == [40000]*8 and [m["stage"] for m in f["models"]] == [1000000,2009000],
          "unexpected protocol")
    receipts = {}
    for name in ("early","late","controls"):
        receipt = read(directory/(name+".ok.json"))
        check(sha(directory/(name+".jsonl")) == receipt["raw_sha256"], f"{name} output receipt mismatch")
        receipts[name] = receipt
    early,early_counts = model_ticks(directory/"early.jsonl",f["models"][0],f)
    late,late_counts = model_ticks(directory/"late.jsonl",f["models"][1],f)
    fold = fold_ticks(directory/"controls.jsonl",f)
    return dict(**compare(early,late,fold,f["practical_bb100"]), freeze_sha256=sha(freeze_path),
                seed=11, independent_deal_clusters=f["clusters"], complete_hands_per_arm=24*f["clusters"],
                early=summary(early/200,early_counts), late=summary(late/200,late_counts), fold=summary(fold/200),
                illegal_actions=0, conservation_errors=0, receipts=receipts,
                scope="three synthetic sources; one fixed training seed; intervals over held-out deals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze",type=Path)
    parser.add_argument("data_dir",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    result = score(args.freeze,args.data_dir)
    with args.output.open("x",encoding="utf8",newline="\n") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")
    print(result["decision"], result["paired_delta"])
