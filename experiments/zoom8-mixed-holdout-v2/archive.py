"""Copy the signed small receipts locally; leave paired hand logs and model artifacts in generated."""
from zipfile import ZipFile, ZIP_DEFLATED
from design import OUT, HERE, read, publish, sha, check


def archive():
    folder=HERE/"receipts"
    folder.mkdir(exist_ok=True)
    verdict=read(OUT/"verdict.json")
    check(verdict["blind_score_sha256"]==sha(OUT/"confirm.scores.json") and
          verdict["dev_gate_sha256"]==sha(OUT/"dev-gate.json"),"V2 verdict chain changed")
    subjects=["design.json","freeze.json","version-lock.json","dev.scores.json","confirm.scores.json",
              "matched-ab.json","dev-gate.json","verdict.json","exclusions.json","dev.scoring-resources.json",
              "confirm.scoring-resources.json"]
    for name in subjects:
        path=folder/name
        if not path.exists():
            path.write_bytes((OUT/name).read_bytes())
        check(sha(path)==sha(OUT/name),"archived receipt changed")
    native=folder/"native-receipts.zip"
    if not native.exists():
        with ZipFile(native,"x",ZIP_DEFLATED,compresslevel=9) as pack:
            for receipt in sorted(OUT.rglob("*.receipt.json")):
                pack.writestr(receipt.relative_to(OUT).as_posix(),receipt.read_bytes())
    publish(folder/"archive.json",dict(receipts={s:sha(folder/s) for s in [*subjects,native.name]},
        raw_location=str(OUT),source_sha256=read(folder/"version-lock.json")["source_sha256"]))


if __name__=="__main__":
    archive()
