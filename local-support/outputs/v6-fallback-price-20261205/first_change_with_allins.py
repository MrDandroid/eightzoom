"""Descriptive counts of the first changed action on each paired hand."""
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict

p = Path(sys.argv[1])
by_hand = {}
payoffs = {}
arms = ("v6_uniform", "v6_sha_price")
def name(act, event):
    if isinstance(act, dict) and "RaiseTo" in act:
        actor = event["actor"]
        return "allin_raise" if act["RaiseTo"] == event["street_commitments"][actor] + event["stacks"][actor] else "raise"
    if act == "CheckCall":
        actor = event["actor"]
        if event["price_ticks"] >= event["stacks"][actor] > 0:
            return "allin_call"
        return "call" if event["price_ticks"] > 0 else "check"
    if act == "Fold":
        return "fold"
    raise ValueError(str(act))
with p.open("rb") as f:
    for row in f:
        if b'"type":"preflop_fallback"' in row:
            r = json.loads(row)
            if r["uniform_index"] != r["price_index"]:
                hand = (r["field"], r["cluster"], r["hero"])
                by_arm = by_hand.setdefault(hand, {})
                if r["arm"] not in by_arm:
                    by_arm[r["arm"]] = (r["step"], r["query_key"], name(r["uniform_action"],r),name(r["price_action"],r))
        elif b'"type":"cluster"' in row:
            r = json.loads(row)
            for h, ticks in enumerate(r["returns_ticks"]):
                hand = (r["field"], r["cluster"], h)
                if hand in by_hand:
                    payoffs.setdefault(hand, {})[r["arm"]] = ticks
stats = {}
for group in ["all"] + sorted({h[0] for h in by_hand}):
    totals = defaultdict(list)
    for h, pair in by_hand.items():
        if group != "all" and group != h[0]: continue
        assert set(pair) == set(arms), (h, pair)
        assert pair[arms[0]] == pair[arms[1]], (h, pair)
        _, _, old, new = pair[arms[0]]
        delta_net_bb = (payoffs[h][arms[1]] - payoffs[h][arms[0]])/200
        totals[(old,new)].append(delta_net_bb)
    stats[group] = [{"uniform":old,"price":new,"hands":len(v),"sum_paired_net_change_bb":round(sum(v),3)} for (old,new),v in sorted(totals.items())]
print(json.dumps(stats, indent=2))

