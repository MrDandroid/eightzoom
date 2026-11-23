"""Forward-only audit of the six retained NFSP training states."""
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neural_multiway.model import Network, batch_observations
from neural_multiway.training import masked_double_q_target

MANIFEST = ROOT / "experiments/neural-multiway-v1/model-checkpoint-manifest.json"
OUTPUT = ROOT / "experiments/generated/action-value-oracle-v1/training-semantics-audit.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def census(pairs):
    streets = [0] * 4
    positions = [0] * 8
    actions = [0] * 13
    illegal = 0
    for state, action in pairs:
        g = state.global_features
        streets[int(np.argmax(g[:4]))] += 1
        positions[round(float(g[18]) * 7)] += 1
        if 0 <= action < 13:
            actions[action] += 1
            illegal += int(g[20 + action] <= .5)
        else:
            illegal += 1
    return dict(count=sum(streets), by_street=streets, by_relative_button_position=positions,
                by_action_id=actions, illegal_action_labels=illegal)


def forward(net, states):
    with torch.inference_mode():
        return torch.cat([net(*batch_observations(states[i:i+64], "cpu"))
                          for i in range(0, len(states), 64)])


def mask(states):
    return torch.from_numpy(np.array([s.global_features[20:33] > .5 for s in states]))


def digest_indices(indices):
    return hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest()


def random_subset(items, rng):
    idx = rng.sample(range(len(items)), min(len(items), 512))
    return [items[i] for i in idx], digest_indices(idx)


def replay_audit(saved, q, target, rng):
    items = list(saved["replay"])
    summary = census((t.state, t.action) for t in items)
    batch, selection = random_subset(items, rng)
    states = [t.state for t in batch]
    following = [t.next_state if t.next_state is not None else t.state for t in batch]
    online_next, target_next = forward(q, following), forward(target, following)
    next_mask = mask(following)
    scale = saved["config"]["reward_scale_bb"]
    terminal = torch.tensor([t.next_state is None for t in batch])
    scaled_rewards = torch.tensor([t.reward / scale for t in batch], dtype=torch.float32)
    actual = masked_double_q_target(scaled_rewards, terminal, online_next, target_next, next_mask)
    independent = scaled_rewards.clone()
    for i in torch.where(~terminal)[0].tolist():
        legal = torch.where(next_mask[i])[0].tolist()
        if not legal:
            raise ValueError("Nonterminal row with empty legal menu")
        best = max(legal, key=lambda a: float(online_next[i, a]))
        independent[i] += target_next[i, best]
    if not torch.equal(independent, actual):
        raise AssertionError("Independent masked Double DQN targets disagree")
    raw_predictions = forward(q, states) * scale
    action = torch.tensor([t.action for t in batch])
    fold = mask(states)[:, 0]
    terminal_fold = terminal & (action == 0)
    fold_reference = torch.tensor([-float(s.seats[2]) * 100 for s in states])
    fold_errors = (raw_predictions[:, 0] - fold_reference).abs()
    fold_reward_errors = (scaled_rewards * scale - fold_reference).abs()
    terminal_errors = (raw_predictions[torch.arange(len(batch)), action] - scaled_rewards * scale).abs()
    def mean(x, selected):
        return float(x[selected].mean()) if selected.any() else None
    nonterminal = [t for t in items if t.next_state is not None]
    # Position relative to button and own-hole identities must persist across a
    # same-actor transition. The sampled observation omits absolute actor IDs.
    identity_errors = sum(not (t.state.global_features[18] == t.next_state.global_features[18]
                              and np.array_equal(t.state.cards[:52], t.next_state.cards[:52]))
                          for t in nonterminal)
    summary.update(
        retained_terminal=len(items)-len(nonterminal), retained_nonterminal=len(nonterminal),
        retained_nonterminal_nonzero_reward=sum(t.reward != 0 for t in nonterminal),
        retained_nonterminal_actor_position_or_holes_changed=identity_errors,
        sample=len(batch), sample_index_sha256=selection,
        sampled_terminal=int(terminal.sum()), sampled_legal_fold=int(fold.sum()),
        sampled_terminal_fold=int(terminal_fold.sum()),
        independent_masked_double_dqn_target_exact=torch.equal(actual, independent),
        terminal_no_bootstrap_exact=torch.equal(actual[terminal], scaled_rewards[terminal]),
        sampled_double_q_target_mae_vs_implementation_bb=float((actual-independent).abs().mean()*scale),
        sampled_terminal_action_prediction_mae_vs_realized_reward_bb=mean(terminal_errors, terminal),
        sampled_legal_q_fold_mae_vs_packed_commit_bb=mean(fold_errors, fold),
        sampled_terminal_fold_reward_vs_packed_commit_max_abs_bb=(
            float(fold_reward_errors[terminal_fold].max()) if terminal_fold.any() else None),
        sampled_terminal_fold_reward_outside_fp16_allowance=int((fold_reward_errors[terminal_fold] > .05).sum()),
        packed_fold_reference="Minus 100 times the acting seat's FP16 seats[2] feature; tolerance 0.05 BB. Separate from exact integer-root references.",
    )
    return summary


def reservoir_audit(saved, q, average, rng):
    reservoir = saved["reservoir"]
    items = reservoir["items"]
    summary = census(items)
    batch, selection = random_subset(items, rng)
    states, actions = zip(*batch)
    legal = mask(states)
    labels = torch.tensor(actions)
    logits = forward(average, states).masked_fill(~legal, -torch.inf)
    greedy = forward(q, states).masked_fill(~legal, -torch.inf).argmax(1)
    logp = logits.log_softmax(1)
    summary.update(sample=len(batch), sample_index_sha256=selection, historical_br_stream_seen=reservoir["seen"],
                   stream_share_of_decisions=reservoir["seen"]/saved["samples"],
                   average_logloss_nats=float(-logp[torch.arange(len(batch)), labels].mean()),
                   uniform_legal_logloss_nats=float(legal.sum(1).float().log().mean()),
                   average_top1_accuracy=float((logits.argmax(1)==labels).float().mean()),
                   uniform_legal_expected_accuracy=float(legal.sum(1).float().reciprocal().mean()),
                   current_greedy_q_matches_retained_historical_behavior=float((greedy==labels).float().mean()))
    return summary


def audit(row):
    path = ROOT / row["path"]
    before = sha(path)
    if before != row["sha256"]:
        raise ValueError(f"Unexpected checkpoint hash: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=False)["learner"]
    if (saved["samples"], saved["seed"]) != (row["stage"], row["seed"]):
        raise ValueError("Manifest stage/seed mismatch")
    nets = {}
    for key in ("q", "target", "average"):
        net = Network().eval().requires_grad_(False)
        net.load_state_dict(saved[key])
        nets[key] = net
    config = saved["config"]
    sample_seed = 20261123 + row["seed"] + row["stage"]
    rng = random.Random(sample_seed)
    result = dict(seed=row["seed"], stage=row["stage"], path=row["path"], sample_seed=sample_seed,
                  sha256_before=before, historical_q_updates=saved["q_updates"],
                  historical_average_updates=saved["average_updates"],
                  cumulative_streets=saved["street_samples"], cumulative_positions=saved["position_samples"],
                  frozen_config={k:config[k] for k in ("reward_scale_bb","eta","epsilon_start","epsilon_end",
                                                        "epsilon_decay_samples","target_update_steps")})
    result["replay"] = replay_audit(saved, nets["q"], nets["target"], rng)
    result["reservoir"] = reservoir_audit(saved, nets["q"], nets["average"], rng)
    result["sha256_after"] = sha(path)
    if before != result["sha256_after"]:
        raise ValueError("Checkpoint hash changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start, cpu = time.perf_counter(), time.process_time()
    src = ["candidate/src/neural_multiway.rs", "candidate/src/engine.rs",
           "neural_multiway/training.py", "neural_multiway/train.py", "neural_multiway/model.py"]
    report = dict(started_utc=utc(), device="cpu", training_steps=0, optimizer_steps=0,
                  torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                  script_sha256=sha(Path(__file__)), manifest_sha256=sha(MANIFEST),
                  source_hashes={p:sha(ROOT/p) for p in src},
                  reward_evidence="candidate/src/neural_multiway.rs rollout keeps pending[seat], emits reward 0 and that seat's next decision, then flushes the final pending action per actor with utilities[seat]/profile.bb and next=None. engine.rs settle subtracts total hand commitments from winnings.",
                  target_evidence="neural_multiway/training.py Learner.update divides rewards by reward_scale_bb; masked_double_q_target uses online argmax within legal actions and the frozen target value at that action. Gamma is implicitly 1. Terminal target equals scaled reward. Target sync occurs every target_update_steps Q updates.",
                  reservoir_evidence="Rollout draws BR mode independently per seat per hand with probability eta. BR mode samples an epsilon-greedy legal action. train.py linearly interpolates epsilon over accumulated samples. Learner.add submits only BR-mode actions to Algorithm R.",
                  interpretation="Reservoir observations may have been used for supervised updates. Scores summarize historical retained BR behavior and are not independent SL validation. Current greedy Q is a comparator, not a historical ground truth action. Realized terminal rewards and TD targets are not independent action-value oracles.",
                  states=[])
    manifest = json.loads(MANIFEST.read_text())
    for row in manifest["training_states_local"]:
        report["states"].append(audit(row))
        gc.collect()
        print(f"Verified seed {row['seed']} stage {row['stage']}", flush=True)
    mem = psutil.Process().memory_info()
    report.update(finished_utc=utc(), elapsed_seconds=time.perf_counter()-start,
                  process_cpu_seconds=time.process_time()-cpu,
                  peak_working_set_bytes=getattr(mem, "peak_wset", mem.rss))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
