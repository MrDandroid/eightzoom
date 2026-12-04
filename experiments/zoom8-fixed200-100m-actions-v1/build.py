"""Build a separate deterministic evaluator using the archived judge's policy choice."""
import hashlib
from pathlib import Path
import shutil
import subprocess

HERE=Path(__file__).resolve().parent
GENERATED=HERE.parent/"generated"
OLD=GENERATED/"zoom8-fixed200-compact-validation-judge-build"
BUILD=GENERATED/"zoom8-fixed200-100m-actions-build"
EXE=BUILD/"target/release/hybrid_actions.exe"
PINS={"main.rs":"3c5cb4c61bbc717443cb5300d1eae923468f34eef957508095d73bf2cccb2daa",
      "batch.rs":"b9e2a791c177288526c218f632d31efc1e645db071e8fa0f684b4f699de9e0a4",
      "interventions.rs":"afae92d51a65f037b826e4dac0bb4a1c40e417ccf071a9d8d5e6ed309b345b08"}


def build():
    src=BUILD/"src"
    src.mkdir(parents=True,exist_ok=True)
    for name,fingerprint in PINS.items():
        path=OLD/"src"/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=fingerprint:
            raise ValueError(f"Unexpected archived judge input: {name}")
        if name=="main.rs":
            code=path.read_text(encoding="utf-8")
            prefix,separator,_=code.partition("struct Outcome{")
            if not separator:
                raise ValueError("Could not isolate policy lookup")
            (src/name).write_text(prefix+(HERE/"hybrid.rs").read_text(encoding="utf-8"),encoding="utf-8")
        else:
            shutil.copyfile(path,src/name)
    manifest=BUILD/"Cargo.toml"
    manifest.write_text((OLD/"Cargo.toml").read_text().replace('name="fixed_compact_judge"',
                                                               'name="hybrid_actions"'),encoding="utf-8")
    (BUILD/"Cargo.lock").write_text((OLD/"Cargo.lock").read_text().replace('name = "fixed_compact_judge"',
                                                                         'name = "hybrid_actions"'),encoding="utf-8")
    subprocess.run(["cargo","build","--locked","--offline","--release","--manifest-path",manifest],check=True)
    return EXE


if __name__=="__main__":
    print(build())
