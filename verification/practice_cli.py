"""Check a cold-start practice session and durable public evidence continuation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

exe, champion, anchor = (Path(arg).resolve() for arg in sys.argv[1:4])
prefix = [str(exe), "zoom8-fit", "--anchor", str(anchor), "practice",
          "--champion", str(champion), "--pool", "pressure", "--hero", "0"]

def run(*args, answers=None):
    result = subprocess.run([*prefix, *map(str,args)], capture_output=True,
                            encoding="utf-8", errors="replace", timeout=120, input=answers)
    assert result.returncode == 0, (result.stdout, result.stderr)
    summary = json.loads(result.stdout.splitlines()[-1])
    return summary, result.stdout

with tempfile.TemporaryDirectory(prefix="eightzoom-practice-") as temp:
    first = Path(temp) / "first.ckpt"
    second = Path(temp) / "second.ckpt"
    a, output = run("--hands", 80, "--warmup-hands", 0, "--save", first)
    assert a["completed_hands"] == 80 and 0 < a["public_observations"] < 80 * 100
    assert "profile_lookahead=0" in output
    assert first.exists()
    b, _ = run("--hands", 65, "--resume", first, "--save", second)
    assert b["completed_hands"] == 145 and b["public_observations"] > a["public_observations"]
    assert first.read_bytes() != second.read_bytes()
    uninterrupted = Path(temp) / "continuous.ckpt"
    full, _ = run("--hands", 145, "--save", uninterrupted)
    assert full == b and uninterrupted.read_bytes() == second.read_bytes()
    prepared, output = run("--hands", 160, "--warmup-hands", 1800, "--seed", 127)
    assert prepared["completed_hands"] == 160 and prepared["profile_lookahead_changes"] > 0, output[-1800:]
    abandoned, _ = run("--hands", 2, "--interactive", "--save", Path(temp) / "abandoned.ckpt", answers="q\n")
    assert abandoned["completed_hands"] == abandoned["public_observations"] == 0

print("Practice passed cold start, persistent public observations, deterministic resume and active planning.")
