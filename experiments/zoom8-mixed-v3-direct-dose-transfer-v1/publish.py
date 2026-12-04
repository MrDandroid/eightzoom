"""Bind the formal answer to the raw hand ledgers and the two independent checks."""
import json
from zipfile import ZipFile, ZIP_DEFLATED
from experiment import bind, FROZEN
from prepare import DATA, EXP, HERE, old


def publish():
    freeze = old.read(FROZEN)["binding"]
    old.check(freeze == bind(), "frozen implementation or inputs changed")
    scored = old.read(DATA/"confirm-score.json")
    other = old.read(DATA/"confirm-independent-stats.json")
    replay = old.read(DATA/"confirm-replay.json")
    run = old.read(DATA/"confirm-runs/run.json")
    old.check(other["accepted"] and replay["accepted"] and
              other["score_sha256"] == old.sha(DATA/"confirm-score.json") and
              other["schedule_sha256"] == scored["schedule_sha256"] == replay["schedule_sha256"]
              == run["schedule_sha256"] == freeze["schedules"]["confirm"], "independent verification missing")
    n = freeze["size"]["confirm"]
    old.check(scored["full_hand_pairs"] == other["full_hand_pairs"] == n*72 and
              scored["complete_hands"] == other["complete_hands"] == n*144 and
              replay["checks"]["completed_early_hands"] == replay["checks"]["completed_late_hands"]
              == freeze["size"]["audit_clusters"]*72, "incomplete formal data")
    for relative, digest in scored["raw_hashes"].items():
        old.check(old.sha(DATA/"confirm-runs"/relative) == digest, f"unbound ledger {relative}")
    old.check(all(s["illegal"] == s["settlement_errors"] == 0 for s in scored["summaries"].values()),
              "invalid native run")
    previous = old.read(EXP/"zoom8-mixed-desktop-16m-local-baseline-v1/baseline.json")
    overall = scored["overall"]
    sources = scored["by_source"]
    seeds = scored["by_seed"]
    interpretation = {
        "positive_overall_new_fields": overall["gain_bb100"]["ci95"][0] > 0,
        "positive_point_seeds": sum(s["gain_bb100"]["estimate"] > 0 for s in seeds.values()),
        "practical_25_point_reached": overall["gain_bb100"]["estimate"] >= 25,
        "practical_25_excluded": overall["gain_bb100"]["ci95"][1] < 25,
        "new_fields_with_credible_decline": [k for k,v in sources.items() if v["gain_bb100"]["ci95"][1] < 0],
        "worst_decile_credibly_worse": overall["cvar10_gain_ci95_bb"][1] < 0,
        "historical_external_server_gate_passed":previous["external_server_gate_passed"],
        "server_decision": "WITHHOLD. Prior mixed-depth external admission did not pass; this trial does not supersede it or establish a hardware bottleneck.",
    }
    archive = DATA/"paired-evidence.zip"
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for f in sorted((DATA/"confirm-runs").rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(DATA).as_posix())
        for f in sorted(DATA.glob("*.json")):
            z.write(f, f.name)
        z.write(DATA/"dose-judge.exe", "dose-judge.exe")
        z.write(FROZEN, "registration/freeze.json")
        z.write(HERE/"protocol.json", "registration/protocol.json")
    with ZipFile(archive) as z:
        old.check(z.testzip() is None, "invalid evidence ZIP")
    result = dict(protocol_commit="7d7a4c2", frozen_tools_commit="b066b48",
                  scope="Fixed synthetic fields, three original V3 training seeds; all arms search-free.",
                  training_updates_in_experiment=0, iterations={"early":4194304,"late":16711680},
                  clusters=n,paired_hands=scored["full_hand_pairs"],complete_hands=scored["complete_hands"],
                  overall=overall,by_source=sources,by_seed=seeds,source_robustness=scored["source_robustness"],
                  engineering=dict(illegal=0,settlement_errors=0,replayed=replay["checks"]),
                  prior_evidence=previous["comparison"],interpretation=interpretation,
                  ledger_sha256=other["ledger_sha256"],resources=run,
                  archive=dict(name=archive.name,bytes=archive.stat().st_size,sha256=old.sha(archive)),
                  score_sha256=other["score_sha256"],independent_replay_sha256=old.sha(DATA/"confirm-replay.json"),
                  independent_stats_sha256=old.sha(DATA/"confirm-independent-stats.json"))
    (HERE/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({"overall_change":overall["gain_bb100"], "tail_change":overall["cvar10_gain_bb"],
                      "archive":result["archive"],"interpretation":interpretation},ensure_ascii=True))


if __name__ == "__main__":
    publish()
