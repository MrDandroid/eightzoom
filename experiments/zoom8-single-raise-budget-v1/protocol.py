"""Preregister one fresh comparison of the first Hero fork facing one voluntary raise."""
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "zoom8-preflop-divergence-v1"
OUTPUT = HERE.parent / "generated" / HERE.name
GROUPS = ["unopened", "limped", "single_raise", "reraised"]


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, allow_nan=False, indent=2)
        f.write("\n")


def deal_inputs(seed, clusters):
    mask = (1 << 64) - 1
    def mix(i):
        x = (i + 0x9e3779b97f4a7c15) & mask
        x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
        return x ^ (x >> 31)
    return {seed ^ mix(i) for i in range(clusters)}


def prepare():
    previous_freeze = PREVIOUS/"freeze.json"
    if sha(previous_freeze) != "0214be1059f0ed25ba22b47f1abd48561be9181fbc261d38a5a26ef9460a2927":
        raise ValueError("previous protocol changed")
    prev = read(previous_freeze)
    field = "categorical_spend_budget"
    old = read(PREVIOUS/"results.json")["phases"]["discovery"]["groups"]["single_raise"]["by_source"][field]
    label = "eightzoom-single-raise-budget-v1|fresh-only|2026-12-04|seed11|one-preflop-fork"
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
    n = 65536
    fresh = deal_inputs(seed, n)
    history = {}
    for directory in ("zoom8-blueprint-learning-recheck-v1","zoom8-late-paired-v1",
                      "zoom8-street-swap-v1", PREVIOUS.name):
        spec = read(HERE.parent/directory/"freeze.json")
        for entry in (spec, spec.get("confirmation", {})):
            if "deck_seed" in entry and "clusters" in entry:
                key = entry["deck_seed"]
                history[key] = max(history.get(key, 0), entry["clusters"])
    for key, count in history.items():
        if fresh.intersection(deal_inputs(key, count)):
            raise ValueError("overlapping deal roots")
    if len(fresh) != n or prev["fields"][1] != field:
        raise ValueError("invalid fresh schedule")
    se = (old["ci95"][1]-old["ci95"][0]) / (2*1.96) * math.sqrt(prev["clusters"]/n)
    frozen = {k:prev[k] for k in ("seed","models","buckets","config","fields","groups")}
    frozen.update(version=HERE.name, clusters=n, deck_seed=seed, deck_seed_label=label, field_index=1,
        selected_group="single_raise", family_tests=25, rotations=8,
        baseline=dict(clusters=prev["clusters"], deck_seed=prev["deck_seed"], statistic=old,
            old_freeze_sha256=sha(previous_freeze), result_sha256=sha(PREVIOUS/"results.json"),
            raw_file=str(OUTPUT.parent/PREVIOUS.name/"raw/discovery.jsonl"),
            raw_sha256=read(PREVIOUS/"run.json")["raw_sha256"]["discovery"]),
        earlier_schedules=[dict(deck_seed=k, clusters=count, overlapping_roots=0) for k,count in history.items()],
        estimand="Same early and late seed-11 checkpoints. Pair the first divergent sampled Hero preflop action on a shared prefix using one uniform. Only intervene if exactly one voluntary raise precedes that fork. Else contribute zero. Both branches continue with the late model through settlement, same deals and per-actor/street/ordinal random tapes, with native missing policy handling. Use original field ID 1 for opponents and RNG.",
        inference="Positive = late minus forced-early. Measure full-hand net ticks after rake, 200 ticks per original BB. Divide by ALL 8 seat-rotations per independent deal including zeros. Two-sided 95% paired normal CI over 65,536 independent deals. Confirm prior loss only if fresh CI upper <0. If crossing zero report inconclusive; if lower >0 report opposite effect. Do not pool old and new, extend, select a new group or replace the deck.",
        actions="Signed elementary action transitions partition the total exactly. Primary attribution families ordered early->late among fold, check, call, non-all-in raise, all-in raise, with same-family different raise sizes retained. For claims about particular families use simultaneous two-sided Bonferroni intervals with fixed divisor 25. Also report plain point estimates, incremental prices/raise-to amounts in original BB, frequency, per-occurrence EV, each lane's returns and observable continuations. Sizes, positions, showdowns and response rates are descriptive.",
        interpretation="The budget opponent has frozen rules depending on its own hand and public actions. Native realized response and settlement are evidence about this one synthetic source. Subsequent streets, contributions and decisions may differ between branches. No estimates for other training seeds, humans or the total early-vs-late strategy difference.",
        planning=dict(old_cluster_based_se_projected=se, expected_halfwidth_bb100=1.96*se,
                      approx_80pct_detectable_bb100=(1.96+NormalDist().inv_cdf(.8))*se),
        safety=dict(system_available_gib_min=4,free_disk_gib_min=50,training=False,paid_api_usd=0))
    dest = HERE/"freeze.json"
    if not dest.exists():
        publish(dest, frozen)
    elif read(dest) != frozen:
        raise ValueError("existing freeze differs")
    print(sha(dest), flush=True)


if __name__ == "__main__":
    prepare()
