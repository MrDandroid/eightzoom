"""Score the single frozen local migration with the prior mixed-stack gate unchanged."""
import argparse
from math import sqrt
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np

from judge import BASE, EXPS, FIELDS, FORMAL, HERE, LEGACY, SEAL, SEEDS, STRATA
from judge import check, publish, read, sha
from judge_verify import load_arm

# The legacy module supplies the exact same statistics and server criteria as V2.
sys.path.insert(0, str(LEGACY))
import score_dose as prior


def scope_result(arms, visits, fold, stacks, selected):
    controls = fold[selected]
    depths = stacks[selected]
    payoffs = {k: v[selected] for k, v in arms.items()}
    metrics = {
        k: prior.model_report(v, controls, visits[k][selected], depths)
        for k, v in payoffs.items()
    }
    increments = {}
    for a, b, name in (
        ("short", "early", "first_increment"), ("early", "late", "second_increment"),
        ("short", "late", "full_span"), ("v2", "late", "new_minus_old_at_equal_budget"),
    ):
        increments[name] = prior.disp(payoffs[a], payoffs[b], controls, depths, visits[b][selected], name)
    gain = increments["full_span"]["gain"]
    gain["ci975"] = prior.ci95_family(gain, 2)
    return dict(deals=len(depths), stages=metrics, changes=increments)


def stop_decision(scopes):
    iid = scopes["iid"]
    original = prior.adjudicate({"at4194304": iid["stages"]["late"]}, iid["changes"])
    # Its old trial didn't run the two stress strata. Those data are now available here.
    original.pop("stress_supplement")
    stress = {}
    for tag in ("interior", "boundary"):
        change = scopes[tag]["changes"]["full_span"]
        stress[tag] = dict(
            confirmed_positive=change["gain"]["ci95"][0] > 0,
            risk_ok=change["tail"]["ci95"][1] >= 0,
            no_source_with_credible_loss=all(v["gain"]["ci95"][1] >= 0 for v in change["fields"].values()),
        )
    gaps = {
        tag: row["changes"]["new_minus_old_at_equal_budget"]["gain"]["ci95"][1] < -25
        for tag, row in scopes.items()
    }
    eligible = (original["full_hardware_evidence"]["passed"]
                and all(all(v.values()) for v in stress.values()) and not any(gaps.values()))
    return dict(original_mixed_gates=original, unseen_stack_gates=stress,
                material_loss_vs_v2_by_domain=gaps, performance_eligible=eligible,
                server_authorized=False)


def planning_precision(n):
    old = read(LEGACY / "receipts/scores.json")["results"]["contrasts"]["full_span"]["gain"]
    sd = old["se_bb100"] * sqrt(old["deals"])
    se = sd * 1.15 / sqrt(n)
    # Same target and conservative SD inflation as the historic mixed holdout.
    z = NormalDist().inv_cdf(.9875)
    p = NormalDist().cdf((50 - max(25, z * se)) / se)
    return dict(source="historic V2 IID short-to-late, not evaluated V3 outcomes",
                historic_cluster_sd_bb100=sd, sd_inflation=1.15, iid_clusters=n,
                practical_gain_bb100=25, alternative_bb100=50, planned_power_at_alternative=p)


def score(base):
    f, schedule = read(base / "freeze.json"), read(base / "confirm.json")
    complete = read(base / "judge-complete.json")
    n = read(FORMAL)["evaluation"]["clusters"]
    check(sha(FORMAL) == SEAL == f["protocol_sha256"] == complete["protocol_sha256"]
          and sha(base / "freeze.json") == complete["freeze_sha256"] and complete["accepted"],
          "unexpected judge identity")
    check(n == len(schedule["stacks"]) and sha(base / "confirm.json") == f["layouts_sha256"]["confirm"],
          "unregistered deck/stack schedule")
    stages = ("short", "early", "late", "v2")
    labels = ["fold", *(f"{stage}-{seed}" for stage in stages for seed in SEEDS)]
    check(set(complete["raw_sha256"]) == set(labels), "expected exactly 13 completed policy arms")
    proofs = {}

    def load(label):
        raw_file = base / "confirm" / (label + ".jsonl")
        receipt = read(Path(str(raw_file) + ".receipt.json"))
        money, counts, audit = load_arm(base, "confirm", n, label, f, schedule)
        check(audit["raw_sha256"] == complete["raw_sha256"][label] == receipt["raw_sha256"],
              f"raw deal digest mismatch in {label}")
        proofs[label] = audit
        return money, counts

    controls = load("fold")[0][:, None, :, :]
    arms, visits = {}, {}
    for stage in stages:
        records = [load(f"{stage}-{s}") for s in SEEDS]
        arms[stage] = np.stack([r[0] for r in records], axis=1)
        visits[stage] = np.stack([r[1] for r in records], axis=1)
    stacks = np.array(schedule["stacks"])
    tags = np.array([STRATA[i % len(STRATA)] for i in range(n)])
    scopes = {tag: scope_result(arms, visits, controls, stacks, tags == tag)
              for tag in dict.fromkeys(STRATA)}
    return dict(protocol_sha256=SEAL, judge_complete_sha256=sha(base/"judge-complete.json"),
                schedule_sha256=sha(base/"confirm.json"), independent_deals=n,
                table_hands=n*8*len(FIELDS)*len(labels), lead_endpoint="IID independent seat depths",
                precision_plan=planning_precision(scopes["iid"]["deals"]), results=scopes,
                gates=stop_decision(scopes), audits=proofs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=HERE / "result.json")
    args = parser.parse_args()
    result = score(args.data)
    publish(args.output, result)
    print("full server performance gate", result["gates"]["performance_eligible"], flush=True)
