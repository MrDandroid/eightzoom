import json
from pathlib import Path
import subprocess
import sys

exe = Path(sys.argv[1]).resolve()
process = subprocess.run(
    [str(exe), "zoom8-fit", "--anchor", "zoom8-mix-trained.nrm", "fast", "profile",
     "--hands", "96", "--seed", "44951"],
    capture_output=True, encoding="utf-8", errors="replace", timeout=90,
)
assert process.returncode == 0, (process.stdout, process.stderr)
report = json.loads(process.stdout)
assert report["release"] and report["decision_count"] > 96
for stage in ("base", "profile", "settlement", "repeated_rollout", "planning", "local_decision"):
    stats = report["latency"][stage]
    assert stats["n"] > 0 and stats["p99_us"] >= stats["p50_us"] >= 0, (stage, stats)
assert report["rollouts"] > 0 and report["simulated_actions"] > 0
assert report["street_depth_players_scope"]
print("Planner profiling uses the real Release decision, rollout and settlement paths.")
