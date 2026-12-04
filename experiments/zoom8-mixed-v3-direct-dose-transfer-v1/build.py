"""Compile the direct-dose judge against the same native libraries as the transfer judge."""
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
GEN = HERE.parent / "generated"
RELEASE = GEN / "zoom8-mixed-local-migration-v1-judge-build/target/release"
TRANSFER = HERE.parent / "zoom8-mixed-v3-search-transfer-v1"
EXE = GEN / HERE.name / "dose-judge.exe"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build():
    frozen = json.loads((TRANSFER / "freeze.json").read_bytes())
    if digest(TRANSFER / "opponents.rs") != frozen["source_sha256"]["opponents.rs"]:
        raise ValueError("frozen external opponents changed")
    EXE.parent.mkdir(parents=True, exist_ok=True)
    command = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "link-arg=/Brepro",
               HERE / "judge.rs", "-o", EXE, "-L", f"dependency={RELEASE / 'deps'}"]
    for name in ("zoom8_mccfr", "serde", "serde_json", "ring", "rayon"):
        library, = (RELEASE / "deps").glob(f"lib{name}-*.rlib")
        command.extend(["--extern", f"{name}={library}"])
    for directory in sorted((RELEASE / "build").glob("*/out")):
        command.extend(["-L", f"native={directory}"])
    subprocess.run(command, check=True)
    print(EXE, digest(EXE), flush=True)


if __name__ == "__main__":
    build()
