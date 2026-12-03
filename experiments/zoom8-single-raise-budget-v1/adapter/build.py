"""Build the frozen first-fork evaluator with a single field and optional branch evidence."""
import hashlib
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "experiments/generated/zoom8-single-raise-budget-v1-build"
PARENT = ROOT / "experiments/zoom8-preflop-divergence-v1/adapter"


def frozen(path, digest):
    text = path.read_text(encoding="utf8")
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"frozen input changed: {path}")
    return text


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one source fragment: {old[:80]}")
    return text.replace(old, new)


def build():
    src = BUILD / "src"
    src.mkdir(parents=True, exist_ok=True)
    common = frozen(ROOT/"learning/zoom8_average_v2/src/evaluate_growth.rs",
                    "beee4ac0260afa13f2e4581894142b3517176ea3a17bc5aca79d9a95c41d9a77")
    reader = frozen(ROOT/"experiments/zoom8-late-paired-v1/adapter/batch.rs",
                    "0c2acecdd3ff4c6c3c4ca2e06e2f19a001dac8311478288cf17a47d2561f9f8a")
    reader_steps = reader[reader.index("            let plans:"):reader.index("            self.resolved.extend(answers);")]
    search = frozen(PARENT/"prepare.rs", "48597b98ebf834d0d508e235a2fdac1f049458f8f60a216cdd2ab34b29104816")
    search = replace_once(search, "for field in 0..3 {", "{ let field = super::FIELD;")
    search = replace_once(search, "            // ORIGINAL_BATCH_RESOLVE", reader_steps)
    (src/"batch.rs").write_text(reader[:reader.index("    /// Identify the first")]+search, encoding="utf8")

    fork = frozen(PARENT/"main.rs", "ba69ea8cde0281b45b65580bc90f08fdfd9951ae7b37cb5d3a720db56107a1bf")
    fork = fork[:fork.index("struct Phase")]
    # Only the settlement wrapper gains logging. Preserve the existing legal-menu, sampling,
    # shared RNG ordinals, first-fork choice and unchanged-lane handling byte-for-byte.
    start = fork.index("    fn finish(")
    end = fork.index("\n}\n\nfn action_name", start)
    fork = fork[:start] + (HERE/"finish.rs").read_text(encoding="utf8") + fork[end:]
    fork = replace_once(fork, "swapped.finish(id, late, deal)?", "swapped.finish(id, late, deal, true)?")
    fork = replace_once(fork, "let (late_ticks, late_rake) = node.finish(id, late, deal)?;",
                        "let ((late_ticks, late_rake), late_lane) = node.finish(id, late, deal, counterfactual.is_some())?;")
    fork = replace_once(fork, "let (early_ticks, early_rake) = counterfactual.unwrap_or((late_ticks, late_rake));",
                        "let ((early_ticks, early_rake), early_lane) = counterfactual.unwrap_or(((late_ticks, late_rake), Value::Null));")
    fork = replace_once(fork, '"divergence":divergence}', '"divergence":divergence,"early_lane":early_lane,"late_lane":late_lane}')
    (src/"main.rs").write_text('#![recursion_limit="256"]\n'+common[:common.index("fn main()")]
                               + fork + (HERE/"driver.rs").read_text(encoding="utf8"), encoding="utf8")
    deps = {"zoom8_average_v2":ROOT/"learning/zoom8_average_v2",
            "zoom8_mccfr":ROOT/"learning/zoom8_mccfr",
            "blueprint":ROOT/"experiments/generated/sharingan-runtime-v1/upstream/sharingan-1/blueprint"}
    manifest = '[package]\nname="single_raise_budget"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\nserde_json="1"\nrayon="1.12"\n'
    for name, path in deps.items():
        manifest += f'{name}={{path="{path.as_posix()}"}}\n'
    (BUILD/"Cargo.toml").write_text(manifest, encoding="utf8")
    subprocess.run(["cargo", "build", "--release", "--offline", "--manifest-path", BUILD/"Cargo.toml"], check=True)


if __name__ == "__main__":
    build()
