"""Use the frozen native eight-seat game loop and its exact batched preflop reader."""
import hashlib
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "experiments/generated/zoom8-multiseed-payoff-v1-build"


def frozen(relpath, expected):
    source = (ROOT / relpath).read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != expected:
        raise ValueError(f"unexpected source {relpath}")
    return source


def build():
    src = BUILD / "src"
    src.mkdir(parents=True, exist_ok=True)
    native = frozen("learning/zoom8_average_v2/src/evaluate_growth.rs",
                    "beee4ac0260afa13f2e4581894142b3517176ea3a17bc5aca79d9a95c41d9a77")
    reader = frozen("experiments/zoom8-late-paired-v1/adapter/batch.rs",
                    "0c2acecdd3ff4c6c3c4ca2e06e2f19a001dac8311478288cf17a47d2561f9f8a")
    # Preserve the native game, opponent, draws, 24 rotations, settlement and counters.
    # The batched lookup transposes the same frozen frames for only the requested rows.
    game = native[native.index("    let mut counts="):native.index("    checkpoint.verify_inputs()?;")]
    needle = "let q=lazy.query(&path,hero,u8::try_from(bucket)?)?;"
    if game.count(needle) != 1:
        raise ValueError("expected exactly one native preflop lookup")
    game = game.replace(needle, "let q=cache.get(&path,hero,u8::try_from(bucket)?)?;")
    game = game.replace('"arm":a[1]', '"arm":manifest')
    driver = (HERE / "driver.rs").read_text(encoding="utf8").replace("    // NATIVE_GAME_LOOP", game)
    (src / "main.rs").write_text(native[:native.index("fn main()")] + driver + native[native.index("#[cfg(test)]"):],
                                 encoding="utf8")
    (src / "batch.rs").write_text(reader, encoding="utf8")
    deps = {"zoom8_average_v2": ROOT/"learning/zoom8_average_v2",
            "zoom8_mccfr": ROOT/"learning/zoom8_mccfr",
            "blueprint": ROOT/"experiments/generated/sharingan-runtime-v1/upstream/sharingan-1/blueprint"}
    cargo = '[package]\nname="multiseed_eval"\nversion="0.1.0"\nedition="2021"\n[workspace]\n[dependencies]\nserde_json="1"\nrayon="1.12"\n'
    for name,path in deps.items():
        cargo += f'{name}={{path="{path.as_posix()}"}}\n'
    (BUILD/"Cargo.toml").write_text(cargo,encoding="utf8")
    subprocess.run(["cargo","build","--release","--offline","--manifest-path",BUILD/"Cargo.toml"],check=True)


if __name__ == "__main__":
    build()
