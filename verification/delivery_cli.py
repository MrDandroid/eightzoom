"""Exercise fresh/resumed MCCFR and the planning/adaptation entry points."""
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

exe, champion, anchor = (Path(arg).resolve() for arg in sys.argv[1:4])
prefix = [str(exe), "zoom8-fit", "--anchor", str(anchor)]

def run(*args, threads=2):
    result = subprocess.run(
        [*prefix, *map(str, args)],
        encoding="utf-8", errors="replace", capture_output=True, timeout=120,
        env={**os.environ, "RAYON_NUM_THREADS": str(threads)},
    )
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return json.loads(result.stdout)

with tempfile.TemporaryDirectory(prefix="zoom8-delivery-") as directory:
    root = Path(directory)
    first, second, replay = (root / name for name in ("first.ckpt", "second.ckpt", "replay.ckpt"))
    cfr = ["cfr", "--champion", champion]
    train = [*cfr, "train", "--traversals", "384", "--memory-per-street", "512", "--epochs", "1"]
    report = run(*train, "--save", first)
    assert report["traversals"] == 384
    assert all(all(count > 0 for count in row) for row in report["seen_regrets_and_averages"])
    assert run(*train, "--resume", first, "--save", second, threads=1)["traversals"] == 768
    run(*train, "--resume", first, "--save", replay, threads=4)
    assert second.read_bytes() == replay.read_bytes()
    measured = run(*cfr, "bench", "--load", second, "--deals", "2", "--percent", "20")
    assert measured["checkpoint_sha256"] == hashlib.sha256(second.read_bytes()).hexdigest()
    assert not measured["evaluation"]["promotable"]

    plan = run("plan", "--champion", champion, "--deals", "2", "--samples", "8")
    assert plan["evaluation"]["suite"] == "Lookahead"
    assert all(x > 0 for x in plan["evaluation"]["candidate_decisions"])
    assert not plan["evaluation"]["promotable"]

    forecast = run("adapt", "--champion", champion, "--forecast-only",
                   "--observation-hands", "128", "--deals", "2")
    assert forecast["evaluation"] is None
    assert len(forecast["forecast"]) == 5
    assert all(r["supported_decisions"] > 0 for r in forecast["forecast"])
    assert all(r["decisions"] >= r["supported_decisions"] for r in forecast["forecast"])

    players = [f"player-{seat}" for seat in range(8)]
    store = root / "actions.json"
    events = {}
    for position, index, personal in product(range(8), range(100), (False, True)):
        player = players[position] if personal else f"pool-{position}"
        identity = f"{player}:{index}"
        events[identity] = {
            "id": identity, "player": player, "street": 0, "position": position,
            "context": "unopened", "action": "raise" if personal or index < 3 else "call",
            "source": "synthetic-delivery-test", "revealed_hole": None,
        }
    store.write_text(json.dumps({"version": 1, "observations": events, "knowledge": {}}), encoding="utf-8")
    result = subprocess.run(
        [*prefix, "play", "--load", str(champion), "--hands", "60",
         "--profile-store", str(store), "--players", ",".join(players)],
        encoding="utf-8", errors="replace", capture_output=True, timeout=120,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "hands=60 " in result.stdout
    assert any(int(line.split("profile_lookahead=")[1]) > 0
               for line in result.stdout.splitlines() if "profile_lookahead=" in line)
    store.write_text(json.dumps({"version": 1, "observations": {}, "knowledge": {}}), encoding="utf-8")
    args = [*prefix, "play", "--load", str(champion), "--hands", "20", "--trace"]
    plain = subprocess.run(args, check=True, encoding="utf-8", capture_output=True, timeout=120)
    cold = subprocess.run(
        [*args, "--profile-store", str(store), "--players", ",".join(players)],
        check=True, encoding="utf-8", capture_output=True, timeout=120,
    )
    assert cold.stdout.replace(" profile_lookahead=0", "") == plain.stdout
    challenger = root / "unvalidated.ckpt"
    subprocess.run(
        [*prefix, "train", "--deals", "1200", "--epochs", "1", "--save", str(challenger)],
        check=True, encoding="utf-8", capture_output=True, timeout=120,
    )
    unvalidated = subprocess.run(
        [*prefix, "play", "--load", str(challenger), "--hands", "1",
         "--profile-store", str(store), "--players", ",".join(players)],
        encoding="utf-8", errors="replace", capture_output=True, timeout=120,
    )
    assert unvalidated.returncode == 2 and "requires the validated v1 checkpoint" in unvalidated.stderr

print("Delivery CLI passed MCCFR resume, rollout and forecast, active stored profiles and exact cold-start fallback.")
