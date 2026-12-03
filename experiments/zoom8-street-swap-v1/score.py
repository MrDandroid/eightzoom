"""Score a frozen four-arm street swap. The independent deal is the inference unit."""
import argparse
import json
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from verification.zoom8_selfplay.audit_growth300k import tick_row
from verification.zoom8_selfplay.growth_adjudication import tail_decision
from verification.zoom8_selfplay.score import FIELDS, interval, tails

BASE = runpy.run_path(str(HERE.parent/"zoom8-late-paired-v1/score.py"))
read, sha, check = (BASE[k] for k in ("read", "sha", "check"))
HYBRIDS = ("late_pre", "late_post")
COUNTERS = ["decisions", "informed_or_matched", "empty_uniform", "missing_uniform"]


def read_arm(path, spec, arm, historical=False):
    """Validate all signed net returns and their paired source/cluster/seat coordinates."""
    clusters = spec["clusters"]
    ticks = np.empty((len(FIELDS),clusters,8), dtype=np.int64)
    rakes = np.empty_like(ticks)
    seen = np.zeros(ticks.shape[:2], dtype=bool)
    pre,post = [spec["models"][k] for k in spec["stages"][arm]]
    label = pre["manifest"] if historical else arm
    summary = None
    integrity = None
    with path.open(encoding="utf8") as stream:
        p = json.loads(next(stream))
        check(p["type"] == "protocol" and p["arm"] == label and p["deck_seed"] == spec["deck_seed"]
              and p["clusters_per_field"] == clusters and p["fields"] == 3 and p["hero_rotations"] == 8,
              f"{arm}: wrong arm or deal protocol")
        check(p["game"] == spec["config"]["game"] and p["sizing"] == spec["config"]["sizing"],
              f"{arm}: game or sizing mismatch")
        if not historical:
            check(p["preflop_manifest"] == pre["manifest"] and p["postflop_manifest"] == post["manifest"],
                  f"{arm}: wrong street component")
            check(p["version"] == "zoom8-street-swap-v1" and p["search"] is False, "wrong evaluator mode")
        check(p["passthrough"] is False, "passthrough evaluation")
        bound = p["consumed_sha256"]
        for record in [pre,post]:
            check(bound.get(record["manifest"]) == record["sha256"], f"{arm}: unbound manifest")
        for record in [pre["preflop_history"],post["postflop_average"]]:
            check(bound.get(record["path"]) == record["sha256"], f"{arm}: unbound strategy")
        for line in stream:
            row = json.loads(line)
            check(row["arm"] == label, "arm label changed within raw output")
            if row["type"] == "cluster":
                f,c,returns = tick_row(row,clusters,label)
                check(not seen[f,c] and summary is None, "repeated or misplaced cluster")
                check(np.all((-40000 <= returns) & (returns <= 280000)), "payoff beyond stack bounds")
                check(max(row["rake_ticks"]) <= 2000, "rake above cap")
                ticks[f,c], rakes[f,c], seen[f,c] = returns, row["rake_ticks"], True
            elif row["type"] == "summary":
                check(summary is None and seen.all(), "summary not preceded by every cluster")
                summary = row
            elif row["type"] == "model_integrity":
                check(summary is not None and integrity is None, "misplaced integrity receipt")
                integrity = row
            else:
                raise ValueError(f"unexpected record {row['type']}")
    check(integrity and integrity["unchanged_after_evaluation"] and integrity["consumed_sha256"] == bound,
          "post-run model identity check failed")
    check(summary["complete_hands"] == 24*clusters and summary["illegal_count"] == 0
          and summary["conservation_failures"] == 0 and summary["counter_order"] == COUNTERS,
          "invalid completion, rules or counter categories")
    counts = np.asarray(summary["counts"])
    check_counts(counts,(4,4))
    field_counts = None
    if not historical:
        field_counts = np.asarray(summary["field_counts"])
        check_counts(field_counts,(3,4,4))
        check(np.array_equal(field_counts.sum(axis=0),counts), "source counts differ from aggregate")
    return dict(ticks=ticks,rakes=rakes,counts=counts,field_counts=field_counts,
                low_reach=summary["low_reach"],raw_sha256=sha(path))


def check_counts(a, shape):
    check(a.shape == shape and np.issubdtype(a.dtype, np.integer) and np.all(a >= 0)
          and np.array_equal(a[...,0],a[...,1:].sum(axis=-1)), "invalid lookup counts")


def cluster_components(a,b,c,d):
    """Effects in original BB for each deal. Keeps all paired covariances."""
    pre_early = b-a
    pre_late = d-c
    post_early = c-a
    post_late = d-b
    pre = (pre_early + pre_late)/2
    post = (post_early + post_late)/2
    interaction = pre_late-pre_early
    check(np.allclose(pre+post, d-a, rtol=1e-12, atol=1e-12), "factor decomposition does not close")
    check(np.allclose(interaction, post_late-post_early, rtol=1e-12, atol=1e-12),
          "interaction differs across the two paths")
    return dict(total=d-a, pre_with_early_post=pre_early, pre_with_late_post=pre_late,
                post_with_early_pre=post_early, post_with_late_pre=post_late,
                interaction=interaction,symmetric_pre=pre,symmetric_post=post,
                symmetric_pre_minus_post=pre-post)


def effects(arms):
    decks = [arms[k]["ticks"].mean(axis=2)/200 for k in ("early","late_pre","late_post","late")]
    estimates = cluster_components(*decks)
    grouped = {"overall":{k:interval(v.mean(axis=0)) for k,v in estimates.items()}}
    for index, field in enumerate(FIELDS):
        grouped[field] = {k:interval(v[index]) for k,v in estimates.items()}
    return grouped


def direction(stat):
    lower,upper = stat["ci95"]
    return "positive" if lower > 0 else "negative" if upper < 0 else "unresolved"


def interpret(stats):
    """Signed effects, never percent-of-net when two large effects cancel."""
    total = direction(stats["total"])
    comparison = direction(stats["symmetric_pre_minus_post"])
    larger = "unresolved"
    if total != "unresolved" and comparison != "unresolved":
        larger = "preflop" if total == comparison else "postflop"
    return dict(net_direction=total, symmetric_pre_direction=direction(stats["symmetric_pre"]),
                symmetric_post_direction=direction(stats["symmetric_post"]),
                interaction_direction=direction(stats["interaction"]),
                larger_contribution_in_direction_of_net=larger)


def paired(x, y):
    delta = (x-y)/200
    return {"overall":interval(delta.mean(axis=(0,2))),
            "by_source":{f:interval(v.mean(axis=1)) for f,v in zip(FIELDS,delta)}}


def describe(arm):
    v = arm["ticks"]/200
    counts = arm["counts"].tolist()
    report = BASE["summary"](v, counts)
    report["coverage_by_source"] = {
        f:BASE["coverage"](n.tolist()) for f,n in zip(FIELDS,arm["field_counts"])
    }
    report["tails_by_source"] = {f:tails(w) for f,w in zip(FIELDS, v)}
    return report


def screen(arm, early, late, fold, practical, confirmation):
    vs_a = paired(arm,early)
    vs_d = paired(arm,late)
    vs_fold = paired(arm,fold)
    risk = BASE["lower_tail_change"](arm/200,early/200)
    risk_state = tail_decision(risk)
    rank,cat,_ = FIELDS
    cat_vs_a = vs_a["by_source"][cat]
    overall = vs_a["overall"]
    gates = {
        "overall_point_meets_practical":overall["net_bb100"] >= practical,
        "overall_lower_positive":overall["ci95"][0] > 0,
        "rank_gain_lower_positive_vs_early":vs_a["by_source"][rank]["ci95"][0] > 0,
        "categorical_point_nonnegative_vs_early":cat_vs_a["net_bb100"] >= 0,
        "categorical_lower_positive_vs_late":vs_d["by_source"][cat]["ci95"][0] > 0,
        "no_field_with_upper_below_zero_vs_early":all(s["ci95"][1] >= 0 for s in vs_a["by_source"].values()),
        "upper_nonnegative_vs_fold":vs_fold["overall"]["ci95"][1] >= 0,
        "no_observed_tail_regression_vs_early":risk_state == "NO_OBSERVED_REGRESSION",
    }
    if confirmation:
        gates["categorical_lower_nonnegative_vs_early"] = cat_vs_a["ci95"][0] >= 0
    # Rank gain retained is a paired difference vs D, reported with its CI above.
    # The fraction is descriptive and is undefined when the original gain is zero.
    rank_d_gain = (late[0]-early[0]).mean()/2
    fraction = vs_a["by_source"][rank]["net_bb100"]/rank_d_gain if rank_d_gain else None
    return dict(eligible=all(gates.values()), checks=gates, failed_checks=[k for k,v in gates.items() if not v],
                vs_early=vs_a, vs_late=vs_d, vs_fold=vs_fold, rank_gain_fraction_vs_late=fraction,
                tail_vs_early=risk,tail_rule=risk_state)


def select(screened):
    eligible = [arm for arm in HYBRIDS if screened[arm]["eligible"]]
    return max(eligible,key=lambda arm:screened[arm]["vs_early"]["overall"]["net_bb100"]) if eligible else None


def score(freeze, directory, confirmation=None, diagnostic_result=None, controls=None):
    f = read(freeze)
    check(f["fields"] == list(FIELDS) and f["seed"] == 11 and f["practical_bb100"] == 25,
          "frozen game, fields or gates differ")
    freeze_sha = sha(freeze)
    if confirmation:
        check(diagnostic_result is not None, "supply the diagnostic result used for preselection")
        diag = read(diagnostic_result)
        check(diag["freeze_sha256"] == freeze_sha and diag["selected_for_confirmation"] == confirmation
              and diag["phase"] == "diagnostic", "candidate not selected by frozen rules")
        f = {**f, **{k:f["confirmation"][k] for k in ("deck_seed","clusters")}}
        control = controls or directory/"controls.jsonl"
        labels = ("early",confirmation,"late")
    else:
        check(not diagnostic_result, "unexpected prior selection for diagnostic stage")
        labels = ("early", *HYBRIDS, "late")
        control = Path(f["previous_data"]["controls"]["file"])
        check(controls is None or controls.resolve() == control.resolve(),
              "diagnostic stage must use the frozen control")
        check(sha(control) == f["previous_data"]["controls"]["sha256"], "frozen control changed")
    arms = {arm:read_arm(directory/(arm+".jsonl"),f,arm) for arm in labels}
    if not confirmation:
        for arm in ("early","late"):
            p = f["previous_data"][arm]
            original = read_arm(Path(p["file"]),f,arm,True)
            check(original["raw_sha256"] == p["sha256"], "frozen earlier output changed")
            check(all(np.array_equal(original[k],arms[arm][k]) for k in ("ticks","rakes","counts","low_reach")),
                  f"{arm}: re-evaluation differs from prior frozen pure arm")
    for left,right in [("early","late_post"),("late","late_pre")]:
        if right in arms:
            check(np.array_equal(arms[left]["field_counts"][:,0],arms[right]["field_counts"][:,0]),
                  f"preflop path counts differ: {left}, {right}")
    fold = BASE["fold_ticks"](control,f)
    screened = {arm:screen(arms[arm]["ticks"],arms["early"]["ticks"],arms["late"]["ticks"],
                           fold,f["practical_bb100"],bool(confirmation)) for arm in HYBRIDS if arm in arms}
    common = dict(phase="confirmation" if confirmation else "diagnostic",freeze_sha256=freeze_sha,
                  deck_seed=f["deck_seed"],clusters=f["clusters"],complete_hands_per_arm=24*f["clusters"],
                  arms={k:describe(v) for k,v in arms.items()},raw_sha256={k:v["raw_sha256"] for k,v in arms.items()},
                  control_sha256=sha(control),screen=screened,illegal_count=0,conservation_failures=0,
                  training_seed=11,new_training=0,search=False,human_validation=False)
    if confirmation:
        return dict(**common, candidate=confirmation, all_confirmation_gates_pass=screened[confirmation]["eligible"],
                    diagnostic_result_sha256=sha(diagnostic_result))
    by_field = effects(arms)
    return dict(**common, effects=by_field, attribution={k:interpret(v) for k,v in by_field.items()},
                selected_for_confirmation=select(screened),
                passed_pure_endpoint_and_preflop_replay=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("freeze","data_dir","output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--confirmation",choices=HYBRIDS)
    p.add_argument("--diagnostic-result",type=Path)
    p.add_argument("--controls",type=Path)
    args = p.parse_args()
    result = score(args.freeze,args.data_dir,args.confirmation,args.diagnostic_result,args.controls)
    with args.output.open("x",encoding="utf8", newline="\n") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps({k:result[k] for k in ("phase","selected_for_confirmation","all_confirmation_gates_pass") if k in result}))
