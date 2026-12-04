"""Copy the small reproducibility receipts without duplicating training files or full ledgers."""
from design import HERE,OUT,check,publish,read,sha


def archive():
    target=HERE/"receipts"
    target.mkdir(exist_ok=True)
    hashes={}
    for name in ("design.json","freeze.json","version-lock.json","exclusions.json",
                 "action-exclusions.json","scores.json"):
        src,dst=OUT/name,target/name
        if not dst.exists():
            with dst.open("xb") as f:
                f.write(src.read_bytes())
        check(sha(src)==sha(dst),"different archived result "+name)
        hashes[name]=sha(dst)
    native={p.relative_to(OUT).as_posix():read(p) for p in (OUT/"confirm").glob("*.receipt.json")}
    check(len(native)==13,"missing native job receipts")
    publish(target/"archive.json",dict(receipts=hashes,raw=native))
    secondary=OUT/"independent-crosscheck.json"
    if secondary.exists():
        proof=read(secondary)
        check(proof["accepted"] and proof["scores_sha256"]==hashes["scores.json"],
              "independent arithmetic receipt mismatch")
        copied=target/secondary.name
        if not copied.exists():
            with copied.open("xb") as f:
                f.write(secondary.read_bytes())
        check(sha(secondary)==sha(copied),"independent archive changed")
    return sha(target/"archive.json")


if __name__=="__main__":
    print(archive())
