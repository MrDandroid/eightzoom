"""Persist the two independent verifications and the attribution tables without duplicating raw hands."""
import json
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
from run import HERE, OUT, ORIGIN, read, digest


def main():
    street = read(OUT/"score.json")
    action = read(OUT/"action-score.json")
    sv = read(OUT/"verification.json")
    av = read(OUT/"action-verification.json")
    original = read(ORIGIN/"result.json")
    pressure = original["by_source"]["initiative_pressure_mix"]
    if not sv["accepted"] or not sv["full_formal_grid"] or not av["accepted"]:
        raise ValueError("incomplete verification")
    if sv["score_sha256"] != digest(OUT/"score.json") or av["score_sha256"] != digest(OUT/"action-score.json"):
        raise ValueError("score receipt mismatch")
    if av["pairs"] != street["full_hand_pairs"] or av["pairs"] != 65536*24:
        raise ValueError("incomplete paired dataset")
    if abs(action["net_components"]["all"]["bb100"]-pressure["gain_bb100"]["estimate"]) > 1e-9:
        raise ValueError("whole-hand delta differs from archived result")
    if street["ledger_sha256"] != action["ledger_sha256"] or av["ledger_sha256"] != action["ledger_sha256"]:
        raise ValueError("mismatched ledger hashes")
    for seed,sha in action["ledger_sha256"].items():
        if digest(OUT/f"confirm-runs/seed-{seed}/hands.jsonl") != sha:
            raise ValueError("raw attribution file changed")
    members = ("score.json","action-score.json","independent-raw.json","verification.json",
               "action-verification.json","confirm-runs/run.json")
    archive = HERE/"analysis.zip"
    with ZipFile(archive,"w") as z:
        for member in members:
            info = ZipInfo(member)
            info.compress_type = ZIP_DEFLATED
            z.writestr(info,(OUT/member).read_bytes())
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("invalid archive")
    # All family/size, position-in-hand and order-specific tables are in analysis.zip.
    cells = action["by_street_and_action"]
    key_actions = ["preflop/allin->raise","preflop/allin->fold","preflop/raise->allin",
                   "flop/allin->check","flop/call->fold","turn/call->fold","river/call->fold",
                   "river/call_allin->fold","river/fold->call"]
    result = dict(scope="Post-hoc attribution on the original pressure opponent and exact original deals.",
                  design_commit="9ed94ef",seeds=[11,22,33],clusters=street["clusters"],
                  pairs=av["pairs"],training_updates=0,search=False,original_endpoint=pressure,
                  street_contribution_bb100=street["street_shapley"],
                  street_contribution_by_action_intervention=action["by_street"],
                  selected_action_contributions={k:cells[k] for k in key_actions},
                  return_components=action["net_components"],
                  lookup_coverage=street["lookup_support"],seed_gain_bb100=av["seed_gains_bb100"],
                  analysis_archive_sha256=digest(archive),raw_ledger_sha256=action["ledger_sha256"],
                  verification=sv["checks"],checked_action_cells=av["checked_cells"],
                  limitations="The comparison establishes a policy performance regression against the fixed simulated field. It does not establish a trainer defect, global exploitability, human play, or the gain from more compute. Action and street decompositions use different assignments of interactions and must not be added together.")
    (HERE/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",
                                    encoding="utf8",newline="\n")
    print(result["pairs"],result["analysis_archive_sha256"])


if __name__ == "__main__":
    main()
