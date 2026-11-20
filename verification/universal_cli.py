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

    policy, checkpoint = root / "model.uni", root / "universal.ckpt"
    train = ["zoom8-universal", "train", "--iters", "16", "--buckets", "4",
             "--rollouts", "8", "--output", policy, "--checkpoint", checkpoint]
    call(*train)
    call(*train, "--resume", checkpoint)
    assert json.loads(call("zoom8-universal", "inspect", "--model", policy))["traversals"] == 32
    played = json.loads(call("zoom8-universal", "play", "--model", policy, "--hands", "4",
                            "--stacks-bb", "50,75.005,100,150,200,250,299.5,300"))
    assert all(sum(row) > 0 for row in played["learned_fallback"])
    report = root / "paired.json"
    call("zoom8-universal", "bench", "--model", policy, "--reference-model", policy,
         "--split", "final", "--deals", "2", "--report", report)
    result = json.loads(report.read_text())
    assert not result["promotable"] and result["overall"]["paired_bb100"] == 0
    assert len(result["positions"]) == 8
    call("zoom8-universal", "bench", "--model", policy, "--report", report, ok=False)
    call(*train, "--resume", checkpoint, "--seed", "2", ok=False)

    events, store = root / "events.jsonl", root / "learning.json"
    events.write_text(json.dumps(dict(id="hand:1:7", player="p", street=0, position=7,
                                     context="facing-open", action="call",
                                     source="fixture:public", revealed_hole=None)) + "\n")
    call("zoom8-learning", "observe", "--store", store, "--input", events)
    duplicate = json.loads(call("zoom8-learning", "observe", "--store", store, "--input", events))
    assert duplicate["new_observations"] == 0
    profile = json.loads(call("zoom8-learning", "profile", "--store", store, "--player", "p",
                             "--street", "0", "--position", "7", "--context", "facing-open"))
    assert profile["samples"] == 1 and profile["inferred_probabilities"][1] == 0

print("Compiled CLI checks passed: saved VR mode, mixed stacks, resume, paired positions, immutable reports, observation deduplication.")
