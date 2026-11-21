"""Regression checks for the closing-river counterfactual probe."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "river"))
from river_audit import query

with (ROOT / "river" / "frozen.tsv").open(encoding="utf-8") as table:
    fixtures = {row["case"]: query(row) for row in csv.DictReader(table, delimiter="\t")}
locked, uncertain = fixtures["V07"], fixtures["R09"]
out_of_scope = dict(locked, id="ordinary-bet", actions=locked["actions"][:-1] + [3])
def odd_chip(hero):
    actions = ["fold"] * 3 + [4.005, "fold", "fold", "call", 8.01, "fold", "call"] + ["check"] * 4
    if hero == 2:
        actions.append("check")
    return dict(id=f"odd-{hero}", hero=hero, stacks_bb=[50] * 8, hole=["2h", "3c"],
                board=["As", "Ks", "Qs", "Js", "Ts"], actions=actions + [41.99])

rows = [locked, uncertain, out_of_scope, odd_chip(2), odd_chip(3)]
proc = subprocess.run([str(Path(sys.argv[1]).resolve()), str(Path(sys.argv[2]).resolve()),
                       "--exact-river-guard", "--river-range-audit"],
                      input="".join(json.dumps(q) + "\n" for q in rows), text=True,
                      capture_output=True, check=True)
locked, uncertain, ordinary, bb, utg = map(json.loads, proc.stdout.splitlines())
assert locked["source"] == "ExactRiver" and locked["action"] == "call", locked
assert locked["river_range"]["call_ev_bb"] is None, locked
assert locked["river_range"]["min_possible_bb"] == locked["river_range"]["max_possible_bb"] == 26.75, locked
assert locked["river_range"]["possible_opponent_combos"] == 990, locked
assert min(uncertain["river_range"]["call_ev_bb"]) < 0 < max(uncertain["river_range"]["call_ev_bb"]), uncertain
assert uncertain["river_range"]["candidate_action"] == uncertain["action"], uncertain
assert ordinary["river_range"] is None, ordinary
assert bb["river_range"]["tie_payout_bb"] - utg["river_range"]["tie_payout_bb"] > 0.00499
assert bb["river_range"]["tie_payout_bb"] - utg["river_range"]["tie_payout_bb"] < 0.00501
print("Range audit handles exact chops, odd chips, disagreement and out-of-scope bets.")
