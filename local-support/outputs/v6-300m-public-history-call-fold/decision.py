"""Read-only decision after the original registered training verdict is published."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAMPAIGN = ROOT.parent / "v6-150m-to-300m-local-validation"
FINAL = CAMPAIGN / "evaluation/final"
CONDITIONAL_PROTOCOL = "8f1b22d0a79b9cc88bdaf6924d6cedd685f531bf84b25dfe04144e1e7250966f"

def load(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def evaluate():
    plan = load(ROOT / "protocol.json")
    if sha(ROOT / "protocol.json") != CONDITIONAL_PROTOCOL:
        raise ValueError("changed conditional experiment protocol")
    if not (FINAL / "verdict.json").exists() or not (FINAL / "验收结果.txt").exists():
        return {"state":"waiting_for_frozen_final"}
    v = load(FINAL / "verdict.json")
    assert v["legal_and_conserved"] and v["clusters"] == 131072 and v["hands"] == 18874368
    assert plan["parent_protocol_sha256"] == sha(CAMPAIGN / "protocol.json") == v["protocol_sha256"]
    assert plan["parent_scorer_sha256"] == sha(CAMPAIGN / "evaluation/scoring.py") == v["scorer_sha256"]
    reliable = all(v[k]["ci95"][0] > 0 for k in ("whole_gain","joint_gain"))
    replicate = all(v["groups"][str(s)]["net_bb100"][endpoint]["point"] > 0
                    for s in [11,22,33] for endpoint in ["B-A","B-H"])
    assert replicate == v["requirements"]["replicates_all_three_seeds"]
    return {"state":"clear_gain_skip_history" if reliable and replicate else "run_history_check",
            "formal_verdict":v["status"],"formal_source_sha256":sha(FINAL / "verdict.json"),
            "whole_gain":v["whole_gain"],"joint_gain":v["joint_gain"],"tail":v["tail_change"],
            "all_seed_directions_positive":replicate}

def write_models(path):
    gate = evaluate()
    if gate["state"] != "run_history_check":
        raise RuntimeError(gate["state"])
    baseline = load(FINAL / "verdict.json")
    receipt = load(Path(baseline["native_receipt"]))
    models = [m for m in receipt["input"]["models"] if m["stage"] == 300000000]
    assert [m["seed"] for m in models] == [11,22,33]
    for model in models:
        file = Path(model["path"])
        validated = load(file.parent / "validated.json")
        assert model["sha256"] == sha(file) == validated["policy_sha256"]
        assert validated["snapshot_count"] == 169 and validated["iteration"] == 300000000
        assert validated["protocol_sha256"] == baseline["protocol_sha256"]
    data = {"config":receipt["input"]["config"],"buckets":receipt["input"]["buckets"],
            "models":models,"parent_verdict_sha256":gate["formal_source_sha256"]}
    if path.exists():
        assert load(path) == data
    else:
        with path.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write-models", action="store_true")
    options=p.parse_args()
    if options.write_models:
        write_models(ROOT / "input.json")
    print(json.dumps(evaluate()))
