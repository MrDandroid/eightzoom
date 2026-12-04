"""Collect the immutable formal evidence, including the Windows judge and seat-level ledgers."""
import json
from zipfile import ZipFile, ZIP_DEFLATED
from design import DATA,HERE,TURN,prior,old


def publish():
    score=old.read(DATA/"confirm-score.json")
    freeze=old.read(HERE/"freeze.json")
    run=old.read(DATA/"confirm-runs/run.json")
    audit=old.read(DATA/"confirm-independent-stats.json")
    replay=old.read(DATA/"confirm-replay.json")
    for k in ("schedule_sha256","executable_sha256","clusters"):
        old.check(freeze[k]==run[k],"execution registration mismatch")
    for f,h in freeze["source_sha256"].items():
        old.check(old.sha(HERE/f)==h,"frozen code changed")
    for f,h in score["raw_hashes"].items():
        old.check(old.sha(DATA/"confirm-runs"/f)==h,"raw ledger mismatch")
    old.check(old.sha(DATA/"transfer-judge.exe")==run["executable_sha256"] and
              old.sha(DATA/"confirm.json")==run["schedule_sha256"] and
              score["full_hand_triples"]==freeze["clusters"]*72==audit["full_hand_triples"] and
              audit["accepted"] and audit["score_sha256"]==old.sha(DATA/"confirm-score.json") and
              replay["completed_arms"]==32*72*3,"missing independent evidence")
    archive=DATA/"three-arm-evidence.zip"
    with ZipFile(archive,"x",ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
        for file in sorted((DATA/"confirm-runs").rglob("*")):
            if file.is_file() and file.stat().st_size:
                z.write(file,"data/"+file.relative_to(DATA).as_posix())
        for file in sorted(DATA.glob("*.json")):
            z.write(file,"data/"+file.name)
        z.write(DATA/"transfer-judge.exe","data/transfer-judge.exe")
        for file in sorted(HERE.iterdir()):
            if file.is_file() and file.suffix in (".rs",".py",".json") and file.name!="result.json":
                z.write(file,"source/"+HERE.name+"/"+file.name)
        for file in (TURN/"turn_search.rs",prior.RIVER/"river_search.rs",prior.RIVER/"score.py"):
            z.write(file,"source/"+file.parent.name+"/"+file.name)
    with ZipFile(archive) as z:
        old.check(z.testzip() is None,"invalid evidence archive")
    record=dict(selection=score["registered_choice"],initial_seed_for_practice=11,
                registered_at_commit="83b393e",registration_sha256=old.sha(HERE/"freeze.json"),
                independent_clusters=freeze["clusters"],full_hand_triples=score["full_hand_triples"],
                complete_arm_hands=score["arms_completed"],comparisons=score["comparisons"],
                searches=score["searches"],search_by_field=score["search_by_field"],
                original_rules=old.read(HERE/"protocol.json")["rules"],
                limitations="Three equally weighted synthetic mechanisms; fixed seeds. After-rake changes across sources are heterogeneous. No human player validation.",
                confirm_score_sha256=old.sha(DATA/"confirm-score.json"),
                independent_statistic_receipt_sha256=old.sha(DATA/"confirm-independent-stats.json"),
                independent_hand_replay=replay,independent_opponent_actions=old.read(DATA/"confirm-opponent-replay.json"),
                resources=old.read(DATA/"resources.json"),archive=archive.name,archive_bytes=archive.stat().st_size,
                archive_sha256=old.sha(archive),
                rescore_command=f"python experiments/{HERE.name}/transfer_stats.py confirm")
    (HERE/"result.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(record["selection"],record["full_hand_triples"],record["archive_bytes"],record["archive_sha256"])


if __name__=="__main__":
    publish()
