"""Exercise the real fork and recorded lane evidence against play starting from the original deal."""
import subprocess

from build import BUILD, HERE, PARENT, frozen


if __name__ == "__main__":
    evaluator = (BUILD/"src/main.rs").read_text(encoding="utf8")
    fixture_root = BUILD/"fixture"
    source = fixture_root/"src/lib.rs"
    source.parent.mkdir(parents=True, exist_ok=True)
    old_fixture = frozen(PARENT/"fork_fixture.rs", "7f6341ac525973bd8696957c9f4aac3ac85334f815a408cec3313ac3c58e74f1")
    source.write_text(evaluator[:evaluator.index("mod batch;")] +
                      evaluator[evaluator.index("const POSITIONS"):evaluator.index("struct Policy")] +
                      evaluator[evaluator.index("#[derive(Clone)]\nstruct Walk"):evaluator.index("fn create(")] +
                      old_fixture + (HERE/"test_branch.rs").read_text(encoding="utf8"), encoding="utf8")
    manifest = (BUILD/"Cargo.toml").read_text(encoding="utf8").replace(
        'name="single_raise_budget"', 'name="budget_trace_fixture"')
    (fixture_root/"Cargo.toml").write_text(manifest, encoding="utf8")
    subprocess.run(["cargo","test","--offline","--release","--lib","--manifest-path",fixture_root/"Cargo.toml",
                    "--target-dir",BUILD/"target","--","--nocapture"], check=True)
