"""Use the frozen mixed-stack judge's pure hand implementation with signed regret weights."""
import subprocess
from design import EXPS, HERE, V1, V2, check, read, sha

BUILD=EXPS/"generated/zoom8-mixed-bank-judge-v3-build"
EXE=BUILD/"target/release/mixed_bank_judge.exe"


def build():
    source=V1/"src/main.rs"
    digest=read(V2/"receipts/version-lock.json")["source_sha256"]["zoom8-mixed-holdout-v1/src/main.rs"]
    check(sha(source)==digest,"shared native inference code changed")
    original=source.read_text(encoding="utf8")
    common=original[:original.index("fn exclusions(")]
    decision=original[original.index("struct Policy<"):original.index("fn evaluate(")]
    decision=decision.replace("store: Option<Store>", "store: Option<&'a Store>").replace(
        "tables: BucketTables", "tables: &'a BucketTables")
    src=BUILD/"src"
    src.mkdir(exist_ok=True,parents=True)
    (src/"main.rs").write_text(common+(HERE/"bank.rs").read_text(encoding="utf8")+decision,encoding="utf8")
    native=EXPS.parent/"learning/zoom8_mccfr"
    toml=(V1/"Cargo.toml").read_text(encoding="utf8").replace("mixed_holdout_judge","mixed_bank_judge").replace(
        "../../learning/zoom8_mccfr", native.as_posix())
    (BUILD/"Cargo.toml").write_text(toml,encoding="utf8")
    subprocess.run(["cargo","build","--offline","--release","--manifest-path",BUILD/"Cargo.toml"],check=True)
    return EXE


if __name__=="__main__":
    print(sha(build()))
