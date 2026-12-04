"""Independently replay both complete histories on the first 128 qualifying-cluster positions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from schedule import DATA, EXP, old

sys.path.insert(0, str(EXP / "zoom8-mixed-local-migration-v1"))
import judge_verify as verifier
import reference as ref

FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")


def replay_hand(row, arm, schedule, sizing, steps, counts):
    cluster, hero = row["cluster"], row["hero"]
    seed = schedule["deck_seed"]
    field = FIELDS.index(row["source"])
    deck = ref.deck(seed, cluster)
    st = ref.state_ref.State(deck, 7, schedule["stacks"][cluster])
    ordinals = Counter()
    n = 0
    path = row[f"audit_{arm}_path"]
    for t, i in enumerate(path):
        old.check(not st.terminal, "post-terminal action")
        street, actor = st.street, st.actor
        options = ref.menu(st, sizing)
        old.check(0 <= i < len(options), "illegal action index")
        coin = ref.draw(seed, cluster, field, hero, actor, street, ordinals[actor, street])
        ordinals[actor, street] += 1
        if actor != hero:
            old.check(ref.opponent(field, st, options, coin) == i, "opponent policy changed")
        if (actor == hero and street == 3 and len(options) > 1 and len(st.live) == 2
                and all(st.stacks[s] > 0 for s in st.live)):
            n += 1
            if arm == "b":
                d = steps[n-1]
                old.check(d["ordinal"] == n and d["chosen"] == i and d["public_path"] == path[:t],
                          "reported search differs from played action")
                old.check(d["hole"] == list(st.holes[actor]) and d["board"] == list(st.board)
                          and d["pot_ticks"] == sum(st.total) and d["call_ticks"] == st.to_call()
                          and verifier.price_key(st, options, sizing, "zoom8-mixed-depth-v3") == d["key"],
                          "visible search input differs from independent replay")
                old.check(len(d["menu"]) == len(options), "abstract menu size mismatch")
                for native, action in zip(d["menu"], options):
                    if action["kind"] == "raise":
                        old.check(native == {"RaiseTo":action["to"]}, "raise amount mismatch")
                counts["search_nodes"] += 1
        st.apply(options[i])
        counts["legal_actions_replayed"] += 1
    old.check(st.terminal and n == row[f"{arm}_count"], "terminal/river eligibility mismatch")
    if arm == "b":
        old.check(n == len(steps), "unmatched reported searches")
    settled = ref.math_ref.settle(st.total, st.folded, st.holes, deck[16:21], 7, 500, 2000, False, True)
    old.check(settled["utilities"][hero] == row[f"{arm}_ticks"] and settled["rake"] == row[f"{arm}_rake_ticks"],
              "independent terminal net/rake mismatch")
    counts["replayed_arms"] += 1
    counts["with_unmatched_refund"] += int(any(settled["refunds"]))
    counts["with_split_pot"] += int(any(len(p["winners"]) > 1 for p in settled["pots"]))


def run(phase, stage):
    schedule = old.read(DATA / f"{phase}.json")
    sizing = old.read(DATA / "control-inputs.json")["sizing"]
    counts = Counter()
    for seed in (11,22,33):
        root = DATA / stage / f"seed-{seed}"
        by_hand = {}
        with (root / "decisions.jsonl").open("rb") as stream:
            for line in stream:
                d = json.loads(line)
                if d["cluster"] < 128:
                    by_hand.setdefault((d["cluster"], d["source"], d["hero"]), []).append(d)
        with (root / "hands.jsonl").open("rb") as stream:
            for line in stream:
                item = json.loads(line)
                if item["cluster"] >= 128:
                    break
                if item["triggered"]:
                    steps = by_hand.pop((item["cluster"],item["source"],item["hero"]))
                    for arm in ("a","b"):
                        replay_hand(item, arm, schedule, sizing, steps, counts)
                    counts["natural_hand_pairs"] += 1
        old.check(not by_hand, "unmatched reported hand")
    old.check(counts["natural_hand_pairs"] > 0, "empty independent replay")
    old.publish(DATA / f"{phase}-replay.json", dict(counts))
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev","confirm"))
    parser.add_argument("stage")
    args = parser.parse_args()
    run(args.phase,args.stage)
