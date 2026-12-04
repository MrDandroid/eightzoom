"""Build the fixed 200BB judge with the pinned archival average reader and native game."""
import hashlib
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=ROOT/"experiments/generated/zoom8-fixed200-compact-validation-judge-build"
EXE=BUILD/"target/release/fixed_compact_judge.exe"


def frozen(path,digest):
    src=(ROOT/path).read_text(encoding="utf8")
    if hashlib.sha256(src.encode()).hexdigest()!=digest:
        raise ValueError(f"source changed: {path}")
    return src


def once(s,needle,new):
    if s.count(needle)!=1:
        raise ValueError(needle)
    return s.replace(needle,new)


def build():
    native=frozen("learning/zoom8_average_v2/src/evaluate_growth.rs","beee4ac0260afa13f2e4581894142b3517176ea3a17bc5aca79d9a95c41d9a77")
    batch=frozen("experiments/zoom8-late-paired-v1/adapter/batch.rs","0c2acecdd3ff4c6c3c4ca2e06e2f19a001dac8311478288cf17a47d2561f9f8a")
    # An observed optional shove changes the next preflop state. Register original and
    # altered prefixes in one batch so both use the same exact accumulated archival rows.
    batch=once(batch,"fn missing(&self,c:&Checkpoint,clusters:u64,seed:u64)",
               "fn missing(&self,c:&Checkpoint,clusters:u64,seed:u64,with_branch:bool)")
    batch=once(batch,"pub fn prepare(&mut self,c:&Checkpoint,clusters:u64,seed:u64)",
               "pub fn prepare(&mut self,c:&Checkpoint,clusters:u64,seed:u64,with_branch:bool)")
    batch=once(batch,"self.missing(c,clusters,seed)","self.missing(c,clusters,seed,with_branch)")
    batch=once(batch,"for field in 0..3 {for hero in 0..8 {",
               "for (field,mode) in [(0,0),(1,0),(2,0),(0,1)] {if mode!=0 && !with_branch {continue;} for hero in 0..8 { let mut changed=false;")
    batch=once(batch,"state.apply(menu.get(pick));path.push(pick);",
               """let hand=state.hand();
                    let pick=super::interventions::decide(mode,&mut changed,0,actor==hero,pick,menu.as_slice(),
                        hand.stack(actor)+hand.street_commit(actor),hand.to_call(),true);
                    state.apply(menu.get(pick));path.push(pick);""")
    src=BUILD/"src"
    src.mkdir(exist_ok=True,parents=True)
    (src/"batch.rs").write_text(batch,encoding="utf8")
    (src/"interventions.rs").write_bytes((HERE.parent/"attribution/interventions.rs").read_bytes())
    (src/"main.rs").write_text(native[:native.index("fn main()")]+(HERE/"driver.rs").read_text(encoding="utf8"),encoding="utf8")
    deps={"zoom8_average_v2":ROOT/"learning/zoom8_average_v2","zoom8_mccfr":ROOT/"learning/zoom8_mccfr",
          "blueprint":ROOT/"experiments/generated/sharingan-runtime-v1/upstream/sharingan-1/blueprint"}
    cargo='[package]\nname="fixed_compact_judge"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\nserde_json="1"\nrayon="1.12"\nring="0.17.14"\n'
    for name,path in deps.items():
        cargo+=f'{name}={{path="{path.as_posix()}"}}\n'
    manifest=BUILD/"Cargo.toml"
    manifest.write_text(cargo,encoding="utf8")
    subprocess.run(["cargo","build","--release","--offline","--manifest-path",manifest],check=True)
    subprocess.run(["cargo","test","--release","--offline","--manifest-path",manifest],check=True)
    return EXE


if __name__=="__main__":
    print(build())
