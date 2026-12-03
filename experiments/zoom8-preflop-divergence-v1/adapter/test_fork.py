"""Exercise the exact compiled fork/replay functions with tiny deterministic mock policies."""
import subprocess
from build import BUILD, HERE


if __name__ == "__main__":
    native = (BUILD / "src/main.rs").read_text(encoding="utf8")
    fixture = (HERE / "fork_fixture.rs").read_text(encoding="utf8")
    prefix = native[:native.index("mod batch;")]
    groups = native[native.index("const POSITIONS"):native.index("struct Policy")]
    replay = native[native.index("#[derive(Clone)]\nstruct Walk"):native.index("fn create(")]
    fixture_root = BUILD / "fixture"
    test = fixture_root / "src/lib.rs"
    test.parent.mkdir(exist_ok=True, parents=True)
    test.write_text(prefix + groups + replay + fixture, encoding="utf8")
    manifest = (BUILD / "Cargo.toml").read_text(encoding="utf8").replace(
        'name="preflop_divergence"', 'name="one_fork_fixture"')
    (fixture_root / "Cargo.toml").write_text(manifest, encoding="utf8")
    subprocess.run(["cargo", "test", "--offline", "--release", "--lib", "--manifest-path",
                    fixture_root / "Cargo.toml", "--target-dir", BUILD / "target", "--", "--nocapture"], check=True)
