"""Build the exact frozen reader with a field-0 branch collector."""
from pathlib import Path
import hashlib
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "experiments/generated/zoom8-rank-loss-attribution-v1-build"


def source(path, digest):
    result = (ROOT/path).read_text(encoding="utf8")
    if hashlib.sha256(result.encode()).hexdigest() != digest:
        raise ValueError(f"changed source: {path}")
    return result


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected code near {old}")
    return text.replace(old, new)


def build():
    native = source("learning/zoom8_average_v2/src/evaluate_growth.rs",
                    "beee4ac0260afa13f2e4581894142b3517176ea3a17bc5aca79d9a95c41d9a77")
    batch = source("experiments/zoom8-late-paired-v1/adapter/batch.rs",
                   "0c2acecdd3ff4c6c3c4ca2e06e2f19a001dac8311478288cf17a47d2561f9f8a")
    # Resolve the native mean on original prefixes and those reached after one alternative.
    batch = change(batch,"for field in 0..3 {for hero in 0..8 {",
                   "for mode in 0..=5 {let field=0;for hero in 0..8 {let mut changed=false;")
    batch = change(batch,"state.apply(menu.get(pick));path.push(pick);","""let pick = if actor==hero && !changed {
                        if let Some(alt)=super::substitute(&state,menu.as_slice(),pick,mode) {
                            changed=true; alt
                        } else {pick}
                    } else {pick};
                    state.apply(menu.get(pick));path.push(pick);""")
    # Reuse the exact allowlist pinned in the previous three-seed trial.
    previous = (ROOT/"experiments/zoom8-multiseed-payoff-v1/adapter/driver.rs").read_text()
    matched = previous[previous.index("const MATCHED:"):previous.index("fn output(")]
    src = BUILD/"src"
    src.mkdir(exist_ok=True, parents=True)
    (src/"batch.rs").write_text(batch,encoding="utf8")
    (src/"main.rs").write_text(native[:native.index("fn main()")] + matched + (HERE/"driver.rs").read_text(encoding="utf8"),
                               encoding="utf8")
    deps={"zoom8_average_v2":ROOT/"learning/zoom8_average_v2", "zoom8_mccfr":ROOT/"learning/zoom8_mccfr",
          "blueprint":ROOT/"experiments/generated/sharingan-runtime-v1/upstream/sharingan-1/blueprint"}
    manifest='[package]\nname="rank_loss"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\nserde_json="1"\nrayon="1.12"\n'
    for name,path in deps.items():
        manifest+=f'{name}={{path="{path.as_posix()}"}}\n'
    (BUILD/"Cargo.toml").write_text(manifest,encoding="utf8")
    subprocess.run(["cargo","build","--offline","--release","--manifest-path",BUILD/"Cargo.toml"], check=True)


if __name__ == "__main__":
    build()
