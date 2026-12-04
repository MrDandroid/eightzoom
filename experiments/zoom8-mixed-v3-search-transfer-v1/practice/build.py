"""Compile the local worker with the registered judge's exact direct policy and river implementation."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent/"learning/zoom8_mccfr").is_dir())
EXP = ROOT/"experiments"
RIVER = EXP/"zoom8-mixed-v3-river-search-5s-v1"
BUILD = EXP/"generated/zoom8-mixed-v3-transfer-practice-build"
DEPS = EXP/"generated/zoom8-mixed-local-migration-v1-judge-build/target/release"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def build():
    BUILD.mkdir(exist_ok=True,parents=True)
    freeze = json.loads((RIVER/"freeze.json").read_bytes())
    for source,need in [(RIVER/name,freeze["sources_sha256"][name]) for name in ("judge.rs","river_search.rs")]:
        if digest(source)!=need:
            raise ValueError(f"released source digest mismatch: {source}")
    code = (RIVER/"judge.rs").read_text(encoding="utf8")
    code = code[:code.index("fn main()")]
    code = code.replace('mod river_search;',f'#[path="{(RIVER/"river_search.rs").as_posix()}"]\nmod river_search;')
    src = BUILD/"practice.rs"
    src.write_text(code+(HERE/"worker.rs").read_text(encoding="utf8"),encoding="utf8")
    # Rebuilding must also work while Windows has the delivered worker open.
    runtime=BUILD/"release-check"
    runtime.mkdir(exist_ok=True)
    exe = runtime/"V3-Practice.exe"
    cmd = ["rustc","--edition=2021","-Awarnings","-C","opt-level=3","-C","link-arg=/Brepro",src,
           "-o",exe,"-L",f"dependency={DEPS/'deps'}"]
    for name in ("zoom8_mccfr","serde","serde_json","ring","rayon"):
        item, = (DEPS/"deps").glob(f"lib{name}-*.rlib")
        cmd.extend(["--extern",f"{name}={item}"])
    for lib in (DEPS/"build").glob("*/out"):
        cmd.extend(["-L",f"native={lib}"])
    subprocess.run(cmd,check=True)
    subprocess.run(["node",HERE/"bundle.cjs",ROOT,runtime],check=True)
    reference=json.loads((HERE/"release.json").read_bytes())
    if digest(exe)!=reference["worker_sha256"] or digest(runtime/"practice.js")!=reference["frontend_sha256"]:
        raise ValueError("rebuilt release differs from the registered executable or frontend bundle")
    return exe


if __name__ == "__main__":
    print(build())
