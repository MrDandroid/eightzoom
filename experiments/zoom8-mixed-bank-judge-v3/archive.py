"""Seal small original outputs while leaving complete replayable trial ledgers in generated."""
from design import HERE, OUT, check, publish, read, sha
from engineering import BASE


def archive():
    deltas=read(OUT/"verdict.json")
    target=HERE/"receipts"
    target.mkdir(exist_ok=True)
    phases=["dev"]+(["confirm"] if deltas["blind_deals_played"] else [])
    names=["design.json","freeze.json","exclusions.json","version-lock.json","verdict.json"]
    names.extend(p+".scores.json" for p in phases)
    if deltas["blind_deals_played"]:
        names.append("blind-entry.json")
    else:
        check(not (OUT/"confirm").exists(),"rejected development trial has already opened blind")
    files={name:OUT/name for name in names}
    files["engineering-witness.json"]=BASE/"verified.json"
    meta={}
    for name,source in files.items():
        dest=target/name
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(source.read_bytes())
        check(sha(source)==sha(dest),"archival differing digest "+name)
        meta[name]=sha(dest)
    raw={p.relative_to(OUT).as_posix():read(p) for phase in phases for p in (OUT/phase).glob("*.receipt.json")}
    check(len(raw)==14*len(phases),"missing native raw receipts")
    publish(target/"archive.json",dict(receipts=meta,raw=raw))
    return sha(target/"archive.json")


if __name__=="__main__":
    print(archive())
