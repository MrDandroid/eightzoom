"""Reuse the frozen eight-seat evaluator loop and the previously validated preflop batch reader."""
import hashlib
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "experiments/generated/zoom8-street-swap-v1-build"
NATIVE = ROOT / "learning/zoom8_average_v2/src/evaluate_growth.rs"
BATCH = ROOT / "experiments/zoom8-late-paired-v1/adapter/batch.rs"


def replace_once(text, original, revised):
    if text.count(original) != 1:
        raise ValueError(f"unexpected source near {original!r}")
    return text.replace(original, revised)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build():
    source = BUILD / "src"
    source.mkdir(exist_ok=True, parents=True)
    if digest(NATIVE) != "beee4ac0260afa13f2e4581894142b3517176ea3a17bc5aca79d9a95c41d9a77":
        raise ValueError("native reference evaluator changed")
    if digest(BATCH) != "0c2acecdd3ff4c6c3c4ca2e06e2f19a001dac8311478288cf17a47d2561f9f8a":
        raise ValueError("validated batch policy reader changed")
    native = NATIVE.read_text(encoding="utf8")
    header = native[:native.index("fn main()")]
    game = native[native.index("    let mut counts="):native.index("    checkpoint.verify_inputs()?;")]
    game = replace_once(game, "let q=lazy.query(&path,hero,u8::try_from(bucket)?)?;",
                        "let q=preflop.get(&path,hero,u8::try_from(bucket)?)?;")
    game = game.replace('"arm":a[1]', '"arm":label')
    game = replace_once(game, "let mut counts=", "let mut field_counts=[[[0u64;4];4];3];let mut counts=")
    game = replace_once(game, "counts[street][0]+=1;", "counts[street][0]+=1;field_counts[field][street][0]+=1;")
    game = replace_once(game, "counts[street][category]+=1;", "counts[street][category]+=1;field_counts[field][street][category]+=1;")
    game = replace_once(game, '"counts":counts,', '"counts":counts,"field_counts":field_counts,')
    driver = (HERE/"driver.rs").read_text(encoding="utf8")
    (source/"main.rs").write_text(header+replace_once(driver, "    // NATIVE_GAME_LOOP", game), encoding="utf8")
    shutil.copyfile(BATCH, source/"batch.rs")
    dependencies = {
        "zoom8_average_v2":ROOT/"learning/zoom8_average_v2",
        "zoom8_mccfr":ROOT/"learning/zoom8_mccfr",
        "blueprint":ROOT/"experiments/generated/sharingan-runtime-v1/upstream/sharingan-1/blueprint",
    }
    manifest = '[package]\nname="street_swap"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\nserde_json="1"\nrayon="1.12"\n'
    for name, path in dependencies.items():
        manifest += f'{name}={{path="{path.as_posix()}"}}\n'
    (BUILD/"Cargo.toml").write_text(manifest, encoding="utf8")
    subprocess.run(["cargo","build","--release","--offline","--manifest-path",BUILD/"Cargo.toml"],check=True)


if __name__ == "__main__":
    build()
