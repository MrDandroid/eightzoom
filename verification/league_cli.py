"""Smoke the league through its compiled entry point using a shipped model."""
import json
from pathlib import Path
import subprocess
import sys

exe = Path(sys.argv[1]).resolve()
champion = Path(sys.argv[2]).resolve()
anchor = Path(sys.argv[3]).resolve()

def bench(split):
    run = subprocess.run(
        [str(exe), "zoom8-fit", "--anchor", str(anchor), "league",
         "--candidate", str(champion), "--champion", str(champion),
         "--split", split, "--deals", "2"],
        encoding="utf-8", errors="replace", capture_output=True, timeout=90,
    )
    assert run.returncode == 0, (run.stdout, run.stderr)
    return json.loads(run.stdout)

cal = bench("calibration")
final = bench("final")
for report in (cal, final):
    assert report["candidate_sha256"] == report["incumbent_sha256"]
    assert report["overall"]["paired_bb100"] == 0
    assert report["overall"]["paired_l95"] == 0
    assert len(report["by_pool"]) == 5
    assert report["changed_decisions"] == [0] * 4
    assert not report["promotable"]
assert cal["deck_domain"] != final["deck_domain"]
print("League CLI passed identical strategies, disjoint data splits and promotion gates.")
