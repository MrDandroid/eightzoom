"""Run source-built CLI regressions without touching the frozen release files."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())

def call(*args, ok=True):
    p = subprocess.run([exe, *map(str, args)], capture_output=True,
                       encoding="utf-8", errors="replace", timeout=90)
    assert (p.returncode == 0) == ok, (args, p.returncode, p.stdout, p.stderr)
    return p.stdout

with tempfile.TemporaryDirectory(prefix="universal-cli-regression-") as tmp:
    root = Path(tmp)
    cp, out = root / "legacy.ckpt", root / "legacy.bin"
    common = ["train", "--iters", "8", "--players", "2", "--raw-buckets",
              "--threads", "1", "--checkpoint", cp, "--out", out]
    assert "vr baselines on" in call(*common, "--vr-baseline")
    assert "vr baselines on" in call(*common, "--resume", cp)

print("Saved VR mode survives CLI resume without re-specifying the flag.")
