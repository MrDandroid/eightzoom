"""Stage the hash-bound direct-dose judge with a focal-decision callback and pressure-only driver."""
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DOSE = EXP / "zoom8-mixed-v3-direct-dose-transfer-v1"
OPPONENTS = EXP / "zoom8-mixed-v3-search-transfer-v1/opponents.rs"
GEN = EXP / "generated" / HERE.name
RELEASE = EXP / "generated/zoom8-mixed-local-migration-v1-judge-build/target/release"
EXE = GEN / "pressure-judge.exe"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"frozen source does not contain one copy of {old!r}")
    return source.replace(old, new)


def stage():
    binding = json.loads((DOSE / "freeze.json").read_bytes())["binding"]
    original = DOSE / "judge.rs"
    if sha(original) != binding["source_sha256"]["judge.rs"] or sha(OPPONENTS) != binding["opponent_sha256"]:
        raise ValueError("original judge or opponent source digest mismatch")

    # Retain the registered lookup/sampling, play loop, legal/settlement checks,
    # endpoint record construction, and configuration/model validation verbatim.
    source = original.read_text(encoding="utf8")
    source = replace_once(source, '"../zoom8-mixed-v3-search-transfer-v1/opponents.rs"',
                          f'r"{OPPONENTS}"')
    source = replace_once(source,
        "fn play(&self, policy: &Policy, mut common: Option<&[usize]>) -> Result<End> {",
        "fn play_with(&self, mut common: Option<&[usize]>, mut choose: impl "
        "FnMut(&State, usize, u64, u32, &[Action], f64) -> Result<(usize, usize)>) -> Result<End> {")
    source = replace_once(source, "policy.choose(key, bucket, menu.len(), ticket)?",
                          "choose(&s, step, key, bucket, menu, ticket)?")
    source = replace_once(source, """fn pair(&self, seed: u64, early: &Policy, late: &Policy) -> Result<Pair> {
        let e = self.play(early, None)?;
        let l = self.play(late, Some(&e.path))?;""",
        "fn endpoints(&self, seed: u64, e: End, l: End) -> Result<Pair> {")
    source = replace_once(source, 'if !(7..=8).contains(&args.len())', 'if args.len() != 7')
    source = replace_once(source, "dose-judge EARLY_SPEC LATE_SPEC SCHEDULE COUNT SEED WORKERS OUTPUT_DIR [AUDIT_CLUSTERS=32]",
                          "pressure-judge EARLY_SPEC LATE_SPEC ORIGINAL_CONFIRM_SCHEDULE COUNT SEED WORKERS OUTPUT_DIR")
    source = replace_once(source, "    let audit: usize = args.get(7).map_or(Ok(32), |v| v.parse())?;\n", "")
    source = replace_once(source, '    let stacks: Vec<[u32; 8]>',
        f'    if schedule_sha256 != "{binding["schedules"]["confirm"]}" {{ return Err("wrong archived schedule".into()); }}\n'
        '    let stacks: Vec<[u32; 8]>')
    driver = source.index('    let mut hands = output(&dir.join("hands.jsonl"))?;')
    source = source[:driver] + '''    Grid { game, sizing, tables, stacks, deck_seed, early, late }
        .run(&pool, dir, count, seed, &schedule_sha256)
}
'''
    source += f'include!(r"{HERE / "attribution.rs"}");\n'
    GEN.mkdir(parents=True, exist_ok=True)
    path = GEN / "staged-judge.rs"
    path.write_text(source, encoding="utf8", newline="\n")
    return path


def build():
    source = stage()
    command = ["rustc", "--edition=2021", "--crate-name", "pressure_judge", "-C", "opt-level=3",
               "-C", "link-arg=/Brepro", source, "-o", EXE, "-L", f"dependency={RELEASE / 'deps'}"]
    for name in ("zoom8_mccfr", "serde", "serde_json", "ring", "rayon"):
        library, = (RELEASE / "deps").glob(f"lib{name}-*.rlib")
        command.extend(["--extern", f"{name}={library}"])
    for directory in sorted((RELEASE / "build").glob("*/out")):
        command.extend(["-L", f"native={directory}"])
    subprocess.run(command, check=True)
    print(EXE, sha(EXE), flush=True)


if __name__ == "__main__":
    build()
