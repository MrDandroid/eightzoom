"""Exercise fitted training, checkpoint integrity and the eight-seat CLI."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())
anchor = Path(sys.argv[2]).resolve()
common = ["zoom8-fit", "--anchor", anchor]


def call(*args, threads=2, expected_error=None, answers=None):
    result = subprocess.run(
        [exe, *map(str, args)],
        capture_output=True,
        input=answers,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        env={**os.environ, "RAYON_NUM_THREADS": str(threads)},
    )
    if expected_error is None:
        assert result.returncode == 0, (args, result.stdout, result.stderr)
    else:
        assert result.returncode == 2 and expected_error in result.stderr, (
            args, result.returncode, result.stdout, result.stderr
        )
    return result.stdout


with tempfile.TemporaryDirectory(prefix="fitted-cli-") as tmp:
    root = Path(tmp)
    first, second, replay = (root / f"{name}.ckpt" for name in ("first", "second", "replay"))
    train = [*common, "train", "--deals", 1200, "--epochs", 1]
    assert "rounds=1" in call(*train, "--save", first)
    assert "rounds=2" in call(*train, "--resume", first, "--save", second, threads=1)
    call(*train, "--resume", first, "--save", replay, threads=4)
    assert second.read_bytes() == replay.read_bytes()
    original = second.read_bytes()
    call(*train, "--save", second, expected_error="already exists")
    assert second.read_bytes() == original
    call(*train, "--resume", first, "--save", root / "wrong.ckpt", "--seed", 7,
         expected_error="resume seed differs")

    corrupt = root / "corrupt.ckpt"
    corrupt.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    call(*common, "play", "--load", corrupt, expected_error="checkpoint checksum mismatch")
    play = call(
        *common, "play", "--load", second, "--hands", 64,
        "--stacks-bb", "50,75.005,100,150,200,250,299.5,300",
    )
    assert all(f"street={street}" in play for street in ("preflop", "flop", "turn", "river"))
    assert "hands=64 " in play
    interactive = call(
        *common, "play", "--load", second, "--hands", 4, "--seat", 0, answers="\n" * 128,
    )
    assert "your cards" in interactive and "suggestion=" in interactive and "hands=4 " in interactive

    report = json.loads(call(*common, "bench", "--load", second, "--split", "calibration", "--deals", 2))
    assert report["anchor_sha256"] == hashlib.sha256(anchor.read_bytes()).hexdigest()
    assert report["checkpoint_sha256"] == hashlib.sha256(original).hexdigest()
    assert report["independent_deals"] == 32 and report["paired_played_hands"] == 512
    assert report["training_deals"] == [1200, 1200] and not report["final_holdout_gate"]
    assert all(sum(row) > 0 for row in report["decision_counts"])

print("Fitted CLI passed: deterministic continuation, checkpoint integrity, mixed-stack play and paired reporting.")
