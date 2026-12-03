"""Archive small audit results, source hashes and measured resource receipts."""
from pathlib import Path

from protocol import BASE, HERE, check, publish, read, sha


def archive():
    target = HERE / "receipts"
    target.mkdir(exist_ok=True)
    names = ("freeze.json", "execution.json", "independent.scores.json", "prefix-audit.json")
    receipts = {}
    for name in names:
        src = BASE / name
        dest = target / name
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(src.read_bytes())
        check(sha(dest) == sha(src), "archive differs: " + name)
        receipts[name] = sha(dest)
    score = read(target / "independent.scores.json")
    native = {path.relative_to(BASE).as_posix(): read(path)
              for path in sorted((BASE / "raw").rglob("*.receipt.json"))}
    check(len(native) == 9 and len(score["sources"]["raw_sha256"]) == 9, "incomplete native receipts")
    report = dict(receipts=receipts, native_runs=native, layout_sha256=sha(BASE / "dev.json"),
                  source_sha256={p.name: sha(p) for p in sorted(HERE.iterdir())
                                 if p.suffix in (".py", ".rs")})
    publish(target / "archive.json", report)
    return sha(target / "archive.json")


if __name__ == "__main__":
    print(archive())
