"""Independent read-only checks of the registered next horizon, inputs and launch state."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "v6-100m-to-150m-local-validation"
RAISER = ROOT.parent / "v6-flop-last-raiser-v1"

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def mix(x):
    x = x + np.uint64(0x9e3779b97f4a7c15)
    x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
    return x ^ (x >> 31)

def deck_stream(block):
    return mix(np.uint64(block["deck_seed"]) ^ mix(np.arange(block["clusters"], dtype=np.uint64)))

def validate(on_disk):
    plan = read(ROOT / "protocol.json")
    previous = read(PREVIOUS / "protocol.json")
    assert plan["recommend_paid_only_if"] == previous["recommend_paid_only_if"]
    ev = plan["primary_evaluation"]
    n = ev["deck_clusters"]
    assert n * ev["hero_seats"] * ev["foreign_orientations"] * ev["candidate_seeds"] * len(ev["arms"]) == ev["complete_hands"]
    new = deck_stream(dict(clusters=n,deck_seed=ev["deck_seed"]))
    old = read(RAISER / "qa/preflight_results.json")["reference_trials"]
    assert np.unique(new).size == n
    for seed,count in old.values():
        assert not np.intersect1d(new,deck_stream(dict(clusters=count,deck_seed=seed))).size
    for seed in plan["seed_order"]:
        src = PREVIOUS / "jobs" / f"seed-{seed}"
        cfg = read(src / "config.json")
        mark = src / "checkpoint-150000000/complete.json"
        assert sha(mark) == plan["parent_checkpoint_marker_sha256"][str(seed)]
        assert cfg["threads"] == 20 and cfg["mixed_depth"]["rake_cap_bb"] == 5
        assert cfg["mixed_depth"]["live_utg_straddle_ticks"] == 400
        assert read(mark)["snapshot_count"] == plan["train"]["expected_parent_snapshot_count"]
        folds = range(cfg["schedule"]["avg_after"],300000001,cfg["snapshot_every"])
        assert sum(i<=150000000 for i in folds) == 83
        assert (len(folds),folds[83],folds[-1]) == (169,151032000,298592000)
    if on_disk:
        receipt = read(ROOT / "preflight.json")
        assert receipt["ready"] and receipt["protocol_sha256"] == sha(ROOT / "protocol.json")
        assert receipt["trainer_sha256"] == sha(ROOT / "bin/zoom8_mccfr.exe")
        for seed in plan["seed_order"]:
            proof = receipt["seeds"][str(seed)]
            parent = PREVIOUS / f"jobs/seed-{seed}/checkpoint-150000000"
            job = ROOT / f"jobs/seed-{seed}"; child = job / "checkpoint-150000000"
            assert proof["matched_frozen_export"]
            assert sha(ROOT / f"exports/{seed}/150000000/policy.bin") == plan["parent_model_sha256"][str(seed)]
            assert sha(job / "config.json") == sha(parent.parent / "config.json")
            assert sha(child / "complete.json") == sha(parent / "complete.json")
            assert set(x.name for x in job.glob("checkpoint-*") if x.is_dir()) == {child.name}
            manifest = read(job / "extension.json")
            assert (manifest["from_iteration"],manifest["target_iteration"]) == (150000000,300000000)
        for case in ("qa_equal","qa_historical"):
            q = read(ROOT / "evaluation" / case / "qa.json")
            assert q["validated"] and q["protocol_sha256"] == sha(ROOT / "protocol.json")
        assert not (ROOT / "evaluation/final/verdict.json").exists()
    print(json.dumps({"frozen_thresholds_match":True,"three_parent_markers_match":True,
                      "new_independent_decks":n,"prior_deck_streams_checked":len(old),
                      "final_hands":ev["complete_hands"],"zero_step_and_evaluator_verified":on_disk}))

if __name__ == "__main__":
    validate("--ready" in sys.argv)
