"""Exercise production forks against straight-through independent complete games; no weights/training."""
from pathlib import Path
import subprocess
import tempfile
from build import HERE, BUILD, ROOT


def main():
    deps = BUILD / "target/release/deps"
    scratch = Path(tempfile.mkdtemp(prefix="rank-loss-fixture-", dir=ROOT / "experiments/generated"))
    driver = (HERE / "driver.rs").read_text()
    fixture = (HERE / "fixture.rs").read_text()
    preamble = (BUILD / "src/main.rs").read_text().split("const MATCHED:")[0]
    helpers = driver[driver.index("fn allin("):driver.index("struct Model {")]
    # Policy data and choice alone are substituted. Actual forks, turn generation, ledger,
    # full-path interventions and settlement are copied verbatim from the shipped adapter.
    walk = driver[driver.index("struct HandId {"):driver.index("fn output(")]
    walk = walk[:walk.index("    fn choose(")] + fixture.split("// CHOICE BEGIN\n")[1].split("// CHOICE END")[0] + walk[walk.index("    fn advance("):]
    misc = fixture[:fixture.index("// CHOICE BEGIN")] + fixture.split("// CHOICE END")[1]
    src = scratch / "main.rs"
    src.write_text(preamble + helpers + walk + misc)
    exe = scratch / "fixtures.exe"
    args = ["rustc","--edition=2021","-C","opt-level=2","-A","unused",str(src),"-L",f"dependency={deps}"]
    for name in ["serde_json","zoom8_mccfr"]:
        lib, = deps.glob(f"lib{name}-*.rlib")
        args += ["--extern",f"{name}={lib}"]
    subprocess.run([*args,"-o",exe],check=True)
    print(f"fixture directory: {scratch}",flush=True)
    result = subprocess.run([exe],check=True,capture_output=True,text=True)
    (scratch / "result.json").write_text(result.stdout,encoding="utf8")
    print(result.stdout,end="")


if __name__=="__main__":
    main()
