"""Package primary receipts, two-arm raw ledgers and the exact Windows binary used."""
from zipfile import ZipFile, ZIP_DEFLATED
import json

from schedule import DATA, HERE, old


def make():
    score = old.read(DATA / "confirm-score.json")
    freeze = old.read(HERE / "freeze.json")
    run = old.read(DATA / "confirm-runs/run.json")
    old.check(run["executable_sha256"] == freeze["executable_sha256"] == old.sha(DATA / "river-judge.exe")
              and run["schedule_sha256"] == freeze["schedule_sha256"] == old.sha(DATA / "confirm.json")
              and freeze["clusters"] == score["deal_clusters"], "execution not tied to preregistration")
    for row in score["raw"]:
        old.check(old.sha(DATA / "confirm-runs" / row["path"]) == row["sha256"], "formal raw file changed")
    for field, digest in freeze["sources_sha256"].items():
        old.check(old.sha(HERE / field) == digest, "registered source changed")
    gain = score["overall"]["gain_bb100"]
    decision = ("PASS" if score["observed_all_gates"] else
                "FAIL" if gain["ci95"][1] < 3 else "INCONCLUSIVE")
    diagnostics = old.read(HERE / "support_probe.json")
    archive = DATA / "paired-river-final-evidence.zip"
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=4) as z:
        for path in sorted(DATA.iterdir()):
            if path.is_file() and (path.suffix == ".json" or path.name == "river-judge.exe"):
                z.write(path, "data/" + path.name)
        for name in ("legacy-control", "dev-final-audit", "confirm-runs"):
            for path in sorted((DATA / name).rglob("*")):
                if path.is_file() and path.stat().st_size:
                    z.write(path, "data/" + path.relative_to(DATA).as_posix())
        for path in sorted(HERE.iterdir()):
            if path.suffix in (".rs",".py",".json") and path.name != "result.json":
                z.write(path, "source/" + path.name)
    with ZipFile(archive) as z:
        old.check(z.testzip() is None, "evidence archive CRC mismatch")
        old.check(z.read("source/support_probe.json") == (HERE / "support_probe.json").read_bytes(),
                  "supplementary coverage receipt changed during packaging")
    record = dict(decision=decision, scope="Natural actionable heads-up river in full mixed-depth V3 games, three fixed synthetic fields",
                  protocol_commit="a685831", freeze_sha256=old.sha(HERE / "freeze.json"),
                  formal_score_sha256=old.sha(DATA / "confirm-score.json"),
                  checks=old.read(DATA / "confirm-replay.json"), exclusion=old.read(DATA / "exclusion-proof.json"),
                  supplementary_support_file="support_probe.json", supplementary_support_sha256=old.sha(HERE / "support_probe.json"),
                  supplementary_support_scope=diagnostics["scope"],
                  official_resources=old.read(DATA / "formal-resources.json"), archive=archive.name,
                  archive_bytes=archive.stat().st_size, archive_sha256=old.sha(archive),
                  rescore_from_repo_root="python experiments/zoom8-mixed-v3-river-search-5s-v1/score.py experiments/generated/zoom8-mixed-v3-river-search-5s-v1/confirm-runs --clusters 6410",
                  independent_replay_from_repo_root="python experiments/zoom8-mixed-v3-river-search-5s-v1/replay.py confirm confirm-runs",
                  registered_development_power=freeze["development_power"], score=score)
    (HERE / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(record["decision"], record["archive_bytes"], record["archive_sha256"])


if __name__ == "__main__":
    make()
