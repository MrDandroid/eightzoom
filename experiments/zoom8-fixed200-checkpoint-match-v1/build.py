"""Build the direct checkpoint match against the sealed native policy lookup."""
import importlib.util
from pathlib import Path
import hashlib
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
GEN = HERE.parent / "generated"
BUILD = GEN / "zoom8-fixed200-checkpoint-match-build"
PREV = HERE.parent / "zoom8-fixed200-100m-actions-v1"
loader = importlib.util.spec_from_file_location("archived_build", PREV / "build.py")
archive = importlib.util.module_from_spec(loader)
loader.loader.exec_module(archive)


def build():
    src = BUILD / "src"
    src.mkdir(parents=True, exist_ok=True)
    for name, expected in archive.PINS.items():
        old = archive.OLD / "src" / name
        if hashlib.sha256(old.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Prior native judge differs: {old}")
        if name == "main.rs":
            prefix, marker, _ = old.read_text(encoding="utf8").partition("struct Outcome{")
            if not marker:
                raise ValueError("Sealed policy lookup unavailable")
            (src / name).write_text(prefix + (HERE / "match.rs").read_text(encoding="utf8"), encoding="utf8")
        else:
            shutil.copyfile(old, src / name)
    for name in ("Cargo.toml", "Cargo.lock"):
        original = (archive.OLD/name).read_text(encoding="utf8")
        (BUILD/name).write_text(original.replace("fixed_compact_judge","checkpoint_match"),encoding="utf8")
    subprocess.run(["cargo","build","--release","--locked","--offline","--manifest-path",BUILD/"Cargo.toml"],check=True)
    return BUILD / "target/release/checkpoint_match.exe"
