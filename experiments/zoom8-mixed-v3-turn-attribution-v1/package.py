"""Package switch-level evidence and the source needed to reproduce the attribution."""
import json
from zipfile import ZIP_DEFLATED, ZipFile
from attribution import DATA, HERE, ORIGINAL, digest, read


def package():
    report=read(DATA/"attribution.json")
    variation=read(DATA/"variation.json")
    replies=read(DATA/"responses.json")["fields"]
    terminal=read(DATA/"terminal-summary.json")
    checks=terminal["checks"]
    if checks["independent_settlements_replayed"]!=2*report["total_first_changed_hands"]:
        raise ValueError("incomplete replay")
    fields={}
    for field,estimates in report["by_source"].items():
        swing=variation["fields"][field]
        moves=estimates["by_action"]
        if abs(swing["gain_bb100"] - replies[field]["gain_bb100"])>1e-10:
            raise ValueError("response groups and original ledger do not reconcile")
        fields[field]=dict(complete_pairs=swing["total_hands"], first_changes=estimates["all_first_changes"]["switched_hands"],
                gain_bb100=swing["gain_bb100"], ci95=swing["ci95"], trim_sensitivity=swing["drop_largest_absolute"],
                first_action_contributions={k:dict(hands=v["switched_hands"],**v["full_field_contribution_bb100"]) for k,v in moves.items()},
                check_to_bet_size={k:dict(hands=v["switched_hands"],**v["full_field_contribution_bb100"])
                                  for k,v in estimates["check_to_bet_by_size"].items()},
                check_to_bet_responses=replies[field]["check_to_bet_actual_replies"],
                check_to_bet_terminal_count_and_ticks=terminal["cells_count_and_full_hand_delta_ticks"][field+"/CHECK->BET"],
                conditional_forecast=terminal["conditional_selected_action_gain_bb"][field+"/all"])
    names=["all-changes.jsonl","first-divergence.jsonl","responses.json","response-witnesses.jsonl","variation.json",
           "terminal-transitions.jsonl","terminal-summary.json","attribution.json","bootstrap.json"]
    archive=DATA/"turn-attribution-evidence.zip"
    with ZipFile(archive,"w",ZIP_DEFLATED,compresslevel=6) as z:
        for name in names:
            z.write(DATA/name,"evidence/"+name)
        for f in sorted(HERE.glob("*.py")):
            z.write(f,"source/"+f.name)
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("invalid evidence archive")
    record=dict(original_experiment_commit="2d22bec", original_confirm_score_sha256=digest(ORIGINAL/"confirm-score.json"),
                inference="Retrospective, fixed synthetic policies. Effects and differences calculated per original deal/stack cluster. Switch groups attribute the entire subsequent played path to its first divergence. The selected-action forecast includes response/range assumptions and uses a different continuation approximation from the played river.",
                complete_pairs=report["total_complete_pairs"], independent_clusters=report["clusters"],
                changed_nodes=report["total_changed_nodes"], changed_hands=report["total_first_changed_hands"],
                replay_checks=checks,fields=fields,paired_budget_minus_rank=variation["paired_budget_minus_rank_interaction"],
                resampling=read(DATA/"bootstrap.json"), evidence_sha256={f:digest(DATA/f) for f in names},
                evidence_archive=archive.name,archive_sha256=digest(archive))
    (HERE/"result.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(record["changed_hands"],record["replay_checks"],record["archive_sha256"])


if __name__=="__main__":
    package()
