from pathlib import Path
import subprocess
from protocol import HERE,ROOT,V1,sha,read,check

BUILD=HERE.parent/"generated"/(HERE.name+"-build")
EXE=BUILD/"target/release/mixed_street_diagnosis.exe"


def build():
    source=V1/"src/main.rs"
    expected=read(HERE.parent/"zoom8-mixed-holdout-v2/receipts/version-lock.json")["source_sha256"]["zoom8-mixed-holdout-v1/src/main.rs"]
    check(sha(source)==expected,"frozen dual-version native loader or sampler changed")
    text=source.read_text(encoding="utf8")
    shared=text[:text.index("fn exclusions(")]+text[text.index("fn learned("):text.index("struct Policy<")]
    src=BUILD/"src"
    src.mkdir(parents=True,exist_ok=True)
    (src/"main.rs").write_text(shared+(HERE/"driver.rs").read_text(encoding="utf8"),encoding="utf8")
    cargo=(V1/"Cargo.toml").read_text(encoding="utf8").replace("mixed_holdout_judge","mixed_street_diagnosis")
    cargo=cargo.replace("../../learning/zoom8_mccfr",(ROOT/"learning/zoom8_mccfr").as_posix())
    (BUILD/"Cargo.toml").write_text(cargo,encoding="utf8")
    subprocess.run(["cargo","build","--offline","--release","--manifest-path",BUILD/"Cargo.toml"],check=True)
    return EXE

if __name__=="__main__":
    print(sha(build()))
