"""Bind the independently enumerated chance streams to both actual arm checkpoints."""
from pathlib import Path
import json
import hashlib


def get(path):
    return json.loads(path.read_bytes())


here = Path(__file__).resolve().parent
root = here.parent
protocol = get(root / "protocol.json")
records = {}
for seed in protocol["seeds"]:
    independent = get(here / f"independent-{seed}.json")
    assert independent['continuous_excluded_holdout_observations'] == 0
    assert independent['every_heldout_deck_absent_from_training']
    assert independent['heldout_distinct_decks'] == protocol['evaluation']['clusters']
    for arm_index, arm in enumerate("AB"):
        label = f"{arm}{seed}"
        path = root / label
        cfg = get(path / "profile.json")
        assert cfg['schedule']['avg_after'] == 8000 and cfg['schedule']['strategy_interval'] == 10000
        assert cfg['sizing']['formal_menu']['postflop_first_bet_pct'] == [33, 50, 75, 120]
        assert cfg["mixed_depth"]["sampler"].startswith("v7-paired-"+("continuous-" if arm=="A" else "five-"))
        assert cfg['game']['sb'] == 100 and cfg['game']['bb'] == 200
        assert cfg['game']['rake_bps'] == 500 and cfg['game']['cap_bb'] == 5 and cfg['game']['rake_preflop'] is False
        assert cfg['mixed_depth']['live_utg_straddle_ticks'] == 400
        checkpoint = get(path / 'train' / f'checkpoint-{independent["iterations"]}' / "complete.json")
        assert checkpoint["seed"] == seed and checkpoint["iteration"] == independent["iterations"]
        assert checkpoint["paired_deals_this_stage"] == independent["paired_deals_expected"]
        assert checkpoint["last_layout_ticks"] == independent["last_root_ticks"][arm_index]
        assert checkpoint["next_layout_ticks"] == independent["next_root_ticks"][arm_index]
        assert checkpoint["snapshot_count"] > 0
        assert checkpoint["config_sha256"] == hashlib.sha256((path / "profile.json").read_bytes()).hexdigest()
        records[label] = {
            'observed_deal_counts_and_fingerprints': checkpoint['paired_deals_this_stage'],
            'snapshot_count': checkpoint['snapshot_count'],
            'enumerated_starting_stacks': 8*independent['iterations'],
            'observed_final_and_next_starting_stacks_verified': True,
            'heldout_starting_stacks_seen': 0,
            'training_decks_repeated_in_holdout': 0,
            'actual_seed_checkpoint_sha256': checkpoint["checkpoint_sha256"],
        }
out = {"outcome":"PASS","models":records,"frozen_heldout_distinct_decks":independent["heldout_distinct_decks"],
       "root_auditor_selfplay_iterations":0,"frozen_heldout_deck_sha256":independent["ordered_heldout_deck_sha256"]}
(here / 'verified.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
