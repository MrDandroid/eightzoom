"""Check the actual Fast Strategy artifact and its CLI interfaces."""
import json
from pathlib import Path
import subprocess
import sys

exe, model, dataset = (Path(v).resolve() for v in sys.argv[1:4])
prefix = [str(exe), "zoom8-fit", "--anchor", "zoom8-mix-trained.nrm", "fast"]

def run(*args):
    invocation = subprocess.run([*prefix, *map(str, args)], capture_output=True,
                                encoding="utf-8", errors="replace", timeout=120)
    assert invocation.returncode == 0, (args, invocation.stdout, invocation.stderr)
    return invocation.stdout

samples = [json.loads(line) for line in run("export", "--dataset", dataset, "--limit", 64).splitlines()]
assert len(samples) == 64
for row in samples:
    assert row["state"]["board"].__len__() == [0, 3, 4, 5][row["state"]["street"]]
    assert len(row["state"]["hero_hole"]) == 2
    assert all("hole" not in field for field in row["state"] if field != "hero_hole")
    base = row["labels"][row["base"]]
    for entry in (label for label in row["labels"] if label is not None):
        for h in range(2):
            q = entry["q_bb"][h]
            paired = entry["delta_bb"][h]
            assert q["samples"] == paired["samples"] == 32
            assert abs(q["mean_bb"] - base["q_bb"][h]["mean_bb"] - paired["mean_bb"]) < 1e-9

for student in ("a", "b"):
    args = ("play", "--load", model, "--student", student, "--hands", 24,
            "--stacks-bb", "50,75.005,100,150,200,250,299.5,300", "--explain")
    played = run(*args)
    assert played == run(*args)
    lines = [json.loads(line) for line in played.splitlines() if line.startswith("{")]
    assert lines and len(lines[0]["values"]) > 0
    assert "hands=24" in played
    for turn in lines:
        action = turn["action"]
        if action["kind"] == 2:
            low, high = turn["raised_to_min_max"]
            assert low <= action["raise_to_chips"] <= high

report = json.loads(run("compare", "--load", model, "--split", "calibration", "--deals", 24))
assert report["illegal"] == 0 and len(report["by_stack"]) == 11
assert len(report["by_pool"]) == 6 and len(report["by_street"]) == 4
assert report["combined_deck_count"] == 24 * 11 * 6
assert all(g["status"] != "PASS" for g in report["gates"])
print("Fast CLI passed data integrity, deterministic loaded play, legal sizing and paired comparison.")
