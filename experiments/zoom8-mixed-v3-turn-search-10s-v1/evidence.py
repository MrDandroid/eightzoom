"""Bundle the frozen executable, both hand ledgers, the schedule, independent checks and source."""
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED
from schedule import DATA, HERE, RIVER, old

def publish():
    reg = old.read(HERE/"freeze.json")
    score = old.read(DATA/"confirm-score.json")
    audit = old.read(DATA/"confirm-independent-stats.json")
    run = old.read(DATA/"confirm-runs/run.json")
    replay = old.read(DATA/"confirm-replay.json")
    exe = DATA/"turn-judge.exe"
    old.check(run["executable_sha256"]==old.sha(exe)==reg["executable_sha256"]
              and run["schedule_sha256"]==reg["schedule_sha256"]==old.sha(DATA/"confirm.json"),
              "run does not match preregistration")
    for f,h in reg["source_sha256"].items():
        old.check(old.sha(HERE/f)==h,"registered source changed")
    old.check(old.sha(RIVER/"river_search.rs")==reg["archived_river_sha256"]==run["river_sha256"],
              "frozen river changed")
    for row in score["raw"]:
        old.check(old.sha(DATA/"confirm-runs"/row["path"])==row["sha256"],"raw score input changed")
    old.check(audit["whole_hand_pairs"]==score["whole_hand_pairs"]==reg["clusters"]*72 and
              abs(audit["gain_bb100"]-score["overall"]["gain_bb100"]["estimate"])<1e-9 and
              replay["settlements_checked"]==replay["triggered_pairs"]*2,"missing independent checks")
    archive = DATA/"turn-search-evidence.zip"
    with ZipFile(archive,"x",ZIP_DEFLATED,compresslevel=4) as z:
        for folder in ("confirm-runs","dev-final-audit","legacy-control"):
            for p in sorted((DATA/folder).rglob("*")):
                if p.is_file() and p.stat().st_size:
                    z.write(p,"data/"+p.relative_to(DATA).as_posix())
        for p in sorted(DATA.glob("*.json")):
            z.write(p,"data/"+p.name)
        z.write(exe,"data/"+exe.name)
        for p in sorted(HERE.iterdir()):
            if p.suffix in (".rs",".py",".json") and p.name!="result.json":
                z.write(p,"source/"+HERE.name+"/"+p.name)
        for name in ("river_search.rs","score.py","freeze.json"):
            z.write(RIVER/name,"source/"+RIVER.name+"/"+name)
    with ZipFile(archive) as z:
        old.check(z.testzip() is None and hashlib.sha256(z.read("data/"+exe.name)).hexdigest()==old.sha(exe),
                  "archive verification failed")
    gain = score["overall"]["gain_bb100"]
    verdict = ("PASS" if score["observed_all_gates"] else "FAIL"
               if gain["ci95"][1]<3 or not score["gates"]["legal_and_settled"] else "INCONCLUSIVE")
    result=dict(decision=verdict, population="Three frozen synthetic fields with equal weight",
                baseline="V3 with frozen river search", candidate="Same backbone and river search plus natural heads-up turn search",
                training_iterations_added=0, registration_commit="29c4e6d", registration_sha256=old.sha(HERE/"freeze.json"),
                primary=score["overall"], gates=score["gates"], sources=score["by_source"], seeds=score["by_model_seed"],
                clusters=reg["clusters"], full_hand_pairs=score["whole_hand_pairs"], trigger_hands=score["trigger_hands"],
                first_support=score["first_support"], decisions=score["decisions"], rivers=score["river_search"],
                independent_ledger_check=audit, independent_action_and_settlement_check=replay,
                resources=old.read(DATA/"resources.json"), raw_evidence_archive=archive.name,
                archive_bytes=archive.stat().st_size, archive_sha256=old.sha(archive),
                formal_score_sha256=old.sha(DATA/"confirm-score.json"),
                rescore_from_repository_root=f"python experiments/{HERE.name}/score.py experiments/generated/{HERE.name}/confirm-runs --clusters {reg['clusters']}",
                independent_replay_from_repository_root=f"python experiments/{HERE.name}/replay.py confirm confirm-runs")
    with (HERE/"result.json").open("x",encoding="utf8",newline="\n") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(result["decision"],result["full_hand_pairs"],result["archive_sha256"])


if __name__ == "__main__":
    publish()
