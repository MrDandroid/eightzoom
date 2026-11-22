"""Verify the refined dataset and its separation from the registered benchmarks."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def scramble(value):
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def benchmark_keys(domain, deals):
    for lineup in range(11):
        for pool in range(6):
            key = domain ^ (lineup << 44) ^ (pool << 37)
            for deal in range(deals):
                yield scramble(key ^ deal)


exe, dataset, model, protocol_path = (Path(name).resolve() for name in sys.argv[1:5])
metadata = json.loads(protocol_path.read_text(encoding="utf-8"))
protocol = metadata.get("frozen_before_replication", {}).get("protocol", metadata)
replication = set(benchmark_keys(int(protocol["replication_domain"], 16),
                                 protocol["replication_decks_per_cell"]))
assert len(replication) == 66 * protocol["replication_decks_per_cell"]
assert replication.isdisjoint(benchmark_keys(0xB3C7D1A96229CBFE, 1200))
assert replication.isdisjoint(benchmark_keys(0x45381CD6159DEF77, 1800))

args = [str(exe), "zoom8-fit", "--anchor", "zoom8-mix-trained.nrm", "fast"]
total = 36000 + protocol["label_states"]
seen = set()
sessions = {}
hands = {}
new_labels = 0
with subprocess.Popen([*args, "export", "--dataset", str(dataset), "--limit", str(total + 1)],
                      stdout=subprocess.PIPE, encoding="utf-8") as process:
    for line in process.stdout:
        row = json.loads(line)
        group = row["group"]
        assert group["hand"] not in replication
        session = (group["campaign"], group["validation"], group["driver"])
        assert sessions.setdefault(group["session"], session) == session
        assert hands.setdefault(group["hand"], group["session"]) == group["session"]
        decision = (group["hand"], group["decision"])
        assert decision not in seen
        seen.add(decision)
        if group["campaign"] == protocol["label_seed"]:
            new_labels += 1
            assert row["state"]["street"] == 0 and row["eligible"]
            for label in filter(None, row["labels"]):
                assert all(q["samples"] == protocol["rollouts_per_action_per_continuation"]
                           for q in label["q_bb"])
    assert process.wait() == 0
assert new_labels == protocol["label_states"] and len(seen) == total

with model.open("rb") as file:
    checksum = hashlib.file_digest(file, "sha256").hexdigest()
print(json.dumps({"model_sha256": checksum, "refined_labels": new_labels,
                  "labeled_decisions": len(seen), "dataset_hands": len(hands),
                  "dataset_sessions": len(sessions), "replication_decks": len(replication),
                  "replication_deck_key_overlaps": 0}, sort_keys=True))
