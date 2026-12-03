"""Preserve the V1 evidence files and exact evaluator source originally used for the 2026-12-04 run."""
from pathlib import Path
import json
import zipfile
from protocol import HERE, ROOT, check, publish, read, sha


def archive():
    raw=ROOT/"experiments/generated/zoom8-mixed-holdout-v1"
    dest=HERE/"receipts"
    dest.mkdir(exist_ok=True)
    manifest=dest/"archive.json"
    if manifest.exists():
        checks=read(manifest)
        for name,digest in checks["files"].items():
            check(sha(dest/name)==digest,"V1 sealed archive changed")
        return
    lock=read(raw/"version-lock.json")
    for name,field in (("protocol.py","design_code"),("reference.py","oracle"),("run.py","control"),("score.py","scorer")):
        check(sha(HERE/name)==lock[field+"_sha256"],"source differs from old V1 run")
    names=["freeze.json","version-lock.json","design.json","exclusions.json","power-freeze.json",
           "verdict.json","dev.scores.json","confirm.scores.json","dev.scoring-resources.json","confirm.scoring-resources.json"]
    check(sha(raw/"confirm.scores.json")==read(raw/"verdict.json")["confirmation_sha256"],"invalid V1 adjudication")
    for name in names:
        (dest/name).write_bytes((raw/name).read_bytes())
    source_archive="original-source.zip"
    with zipfile.ZipFile(dest/source_archive,"x",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for fname in ("Cargo.toml","Cargo.lock","src/main.rs","protocol.py","reference.py","run.py","score.py","smoke.py","test_harness.py"):
            z.writestr(fname,(HERE/fname).read_bytes())
        z.writestr("mixed.rs",(ROOT/"learning/zoom8_mccfr/src/mixed.rs").read_bytes())
        for path in sorted(raw.rglob("*.receipt.json")):
            z.writestr("native-receipts/"+path.relative_to(raw).as_posix(),path.read_bytes())
    names.append(source_archive)
    publish(manifest,dict(files={n:sha(dest/n) for n in names},raw_location=str(raw),
                          raw_sha256_by_arm={phase:{arm:v["raw_sha256"] for arm,v in read(raw/(phase+".scores.json"))["independent_audit"].items()}
                                             for phase in ("dev","confirm")}))


if __name__=="__main__":
    archive()
