"""Build a read-only diagnostic with the same postflop policy and archive reader as the controls."""
import hashlib
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "experiments/generated/zoom8-preflop-divergence-v1-build"


def frozen(relative, digest):
    source = (ROOT / relative).read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != digest:
        raise ValueError(f"Frozen evaluator source changed: {relative}")
    return source


def build():
    src = BUILD / "src"
    src.mkdir(parents=True, exist_ok=True)
    native = frozen("learning/zoom8_average_v2/src/evaluate_growth.rs",
                    "beee4ac0260afa13f2e4581894142b3517176ea3a17bc5aca79d9a95c41d9a77")
    cache = frozen("experiments/zoom8-late-paired-v1/adapter/batch.rs",
                   "0c2acecdd3ff4c6c3c4ca2e06e2f19a001dac8311478288cf17a47d2561f9f8a")
    # Reuse all byte decoding, temporal integration, and query transposition unchanged.
    # Only the discovery of requested preflop queries depends on our single-action intervention.
    prepare = cache[cache.index("            let plans:"):cache.index("            self.resolved.extend(answers);")]
    cache = cache[:cache.index("    /// Identify the first")] + (HERE / "prepare.rs").read_text()
    cache = cache.replace("            // ORIGINAL_BATCH_RESOLVE", prepare)
    (src / "batch.rs").write_text(cache, encoding="utf8")
    (src / "main.rs").write_text("#![recursion_limit=\"256\"]\n" + native[:native.index("fn main()")]
                                 + (HERE / "main.rs").read_text(encoding="utf8"), encoding="utf8")
    dependencies = {
        "zoom8_average_v2": ROOT / "learning/zoom8_average_v2",
        "zoom8_mccfr": ROOT / "learning/zoom8_mccfr",
        "blueprint": ROOT / "experiments/generated/sharingan-runtime-v1/upstream/sharingan-1/blueprint",
    }
    manifest = '[package]\nname="preflop_divergence"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\nserde_json="1"\nrayon="1.12"\n'
    for name, path in dependencies.items():
        manifest += f'{name}={{path="{path.as_posix()}"}}\n'
    (BUILD / "Cargo.toml").write_text(manifest, encoding="utf8")
    subprocess.run(["cargo", "build", "--release", "--offline", "--manifest-path", BUILD / "Cargo.toml"], check=True)


if __name__ == "__main__":
    build()
