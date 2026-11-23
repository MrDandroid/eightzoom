"""Stdlib-only average-policy action adapter for the Rust neural bridge.

Public observations contain own cards and public information only. A replay is
an explicitly separate simulator input; its full deck never enters the network.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time


def validate_observation(observation):
    if not isinstance(observation, dict) or set(observation) != {"cards", "seats", "global", "history"}:
        raise ValueError("observation must contain only cards, seats, global and public history")
    for name, length in (("cards", 208), ("seats", 176), ("global", 46)):
        values = observation[name]
        if not isinstance(values, list) or len(values) != length:
            raise ValueError(f"invalid {name} dimensions")
    history = observation["history"]
    if not isinstance(history, list) or len(history) > 4096 or any(not isinstance(t, list) or len(t) != 20 for t in history):
        raise ValueError("invalid complete public history dimensions")
    for values in [observation["cards"], observation["seats"], observation["global"], *history]:
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ValueError("observation has a nonfinite or nonnumeric value")
    g = observation["global"]
    if g[17] not in (0., 1.) or any(value not in (0., 1.) for value in g[20:33]):
        raise ValueError("check flag and legal mask must be binary")
    if not any(g[20:33]) or any(value < 0 for value in g[33:46]):
        raise ValueError("no legal action or negative menu amount")


def choose_action(observation, distribution, profile, seed):
    validate_observation(observation)
    bb = profile.get("bb")
    if type(bb) is not int or bb <= 0:
        raise ValueError("checkpoint.profile.bb must be positive integer ticks")
    if not isinstance(distribution, list) or not distribution:
        raise ValueError("average policy is missing")
    pairs = []
    for pair in distribution:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("invalid average-policy pair")
        action, probability = pair
        if type(action) is not int or not 0 <= action < 13 or not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("invalid average-policy ID or probability")
        pairs.append((action, probability))
    ids = [pair[0] for pair in pairs]
    legal = {i for i, value in enumerate(observation["global"][20:33]) if value == 1.}
    if len(set(ids)) != len(ids) or set(ids) != legal:
        raise ValueError("policy IDs must match every legal mask entry exactly once")
    total = math.fsum(probability for _, probability in pairs)
    if not math.isclose(total, 1., rel_tol=0., abs_tol=1e-5):
        raise ValueError("average-policy probabilities are not normalized")
    threshold = random.Random(seed).random() * total
    selected = None
    for action, probability in sorted(pairs):
        if probability > 0:
            selected = action, probability
        threshold -= probability
        if threshold < 0:
            break
    if selected is None:
        raise ValueError("policy has no positive mass")
    action, probability = selected
    g = observation["global"]
    tick_amount = g[33 + action] * 100 * bb
    if not math.isfinite(tick_amount) or tick_amount > 4294967295:
        raise ValueError("chosen menu amount exceeds engine chip domain")
    ticks = round(tick_amount)
    label = "FOLD" if action == 0 else ("CHECK" if g[17] else "CALL") if action == 1 else "RAISE_TO"
    if (label in ("FOLD", "CHECK") and ticks != 0) or (label in ("CALL", "RAISE_TO") and ticks <= 0):
        raise ValueError("chosen menu amount conflicts with action semantics")
    return {"action": label, "legal_action_id": action, "amount_ticks": ticks,
            "amount_bb": ticks / bb, "amount_chip": ticks / bb * 2,
            "amount_semantics": "total_street_raise_to" if action >= 2 else "call_cost" if label == "CALL" else "no_payment",
            "policy_probability": probability, "sampling_seed": seed}


def run(exe, checkpoint, observation=None, replay=None, seed=1):
    started = time.perf_counter()
    if (observation is None) == (replay is None):
        raise ValueError("provide exactly one public observation or simulator replay")
    checkpoint = Path(checkpoint).resolve()
    encoded = checkpoint.read_bytes()
    document = json.loads(encoded)
    if document.get("version") != 1:
        raise ValueError("unsupported neural export version")
    metadata = document.get("metadata", {})
    if metadata.get("teacher_fallback") is True or metadata.get("teacher_labels") is True:
        raise ValueError("checkpoint declares prohibited teacher fallback or labels")
    if observation is not None:
        observation = Path(observation).resolve()
        state = json.loads(observation.read_text(encoding="utf-8-sig"))
        validate_observation(state)
        arguments = ["infer", "--observation", str(observation)]
        scope = "public_observation_only: own cards, revealed board, public seat state/menu and full public action history; no opponent holes or future board"
    else:
        arguments = ["decide", "--replay", str(Path(replay).resolve())]
        scope = "simulator_replay: full deck reconstructs environment only; network receives own visible cards and public observation, excluding opponent holes and future board"
    command = [str(Path(exe).resolve()), "zoom8-neural", *arguments, "--checkpoint", str(checkpoint)]
    rust_started = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    if result.stderr.strip() or len(rows) != 1:
        raise ValueError("Rust bridge must return exactly one successful decision without errors")
    answer = rows[0]
    rust_elapsed = time.perf_counter() - rust_started
    if observation is None:
        state, probabilities = answer["observation"], answer["probabilities"]
    else:
        probabilities = answer["avg_probabilities"]
    selected = choose_action(state, probabilities, document["profile"], seed)
    checkpoint_sha = hashlib.sha256(encoded).hexdigest()
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_sha:
        raise ValueError("checkpoint changed during decision")
    return {**selected, "checkpoint_sha256": checkpoint_sha, "checkpoint_path": str(checkpoint),
            "profile_bb_ticks": document["profile"]["bb"], "chip_rule": "1 BB = 2 Chip",
            "input_scope": scope, "teacher_fallback": False, "teacher_labels": False,
            "policy": "neural_average", "rust_command": command,
            "rust_command_elapsed_seconds": rust_elapsed, "command_elapsed_seconds": time.perf_counter() - started,
            "elapsed_scope": "adapter work including checkpoint JSON import, Rust process start/import/forward/JSON return, validation and sampling; Python interpreter startup excluded"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--observation", type=Path)
    source.add_argument("--replay", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    try:
        answer = run(args.exe, args.checkpoint, args.observation, args.replay, args.seed)
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        print(f"neural decision aborted: {error}", file=sys.stderr)
        return 2
    print(json.dumps(answer, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
