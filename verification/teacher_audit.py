"""Verify the frozen Teacher audit's model, complete session partitions and deck keys."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


def mix(value):
    mask = (1 << 64) - 1
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def scramble(value):
    return mix((value + 0x9E3779B97F4A7C15) & ((1 << 64) - 1))


def decks(domain, deals, pools):
    return {scramble(domain ^ (lineup << 44) ^ (pool << 37) ^ offset)
            for lineup in range(11) for pool in range(pools) for offset in range(deals)}


def exported_sessions(exe, dataset, total, session_hands, shift):
    groups = {}
    rows = 0
    args = [str(exe), "zoom8-fit", "--anchor", "zoom8-mix-trained.nrm", "fast",
            "export", "--dataset", str(dataset), "--limit", str(total + 1)]
    with subprocess.Popen(args, stdout=subprocess.PIPE, encoding="utf-8") as child:
        for raw in child.stdout:
            group = json.loads(raw)["group"]
            session = group["session"]
            label = (group["campaign"], group["validation"], group["driver"])
            assert groups.setdefault(session, label) == label
            rows += 1
        assert child.wait() == 0
    assert rows == total
    return {scramble(session ^ (i << shift)) for session in groups for i in range(session_hands)}


def warmups(seeds, pools=7):
    return {mix(seed ^ 0x319ED7FB61AC5285 ^ (pool << 32) ^ index)
            for seed in seeds for pool in range(pools) for index in range(1200)}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def material(regrets, threshold):
    return all(r is not None and r["effective_samples"] >= 20 and
               r["mean_bb"] - 2.9 * math.sqrt(r["variance_bb2"] / (r["effective_samples"] - 1)) > threshold
               for r in regrets)


def main():
    final_dir, exe, original, candidate, old_data, new_data = (Path(s).resolve() for s in sys.argv[1:7])

    def report(name):
        return json.loads((final_dir / f"{name}.json").read_text(encoding="utf-8"))

    lock = report("frozen")
    protocol = lock["protocol"]
    matches = report("final-matches")
    states = report("final-states")
    perf = report("release-perf")
    assert digest(exe) == lock["windows_exe_sha256"]
    assert digest(original) == lock["original_sha256"] == matches["original_sha256"] == states["original_sha256"]
    assert digest(candidate) == lock["candidate_sha256"] == matches["candidate_sha256"] == states["candidate_sha256"] == perf["model_sha256"]
    assert digest(new_data) == lock["independent_labels_sha256"]
    assert matches["illegal"] == 0 and report("release-math")["mismatch_count"] == 0
    assert matches["deck_domain"] == protocol["final_deck_domain"] and states["deck_domain"] == protocol["final_state_domain"]
    assert matches["deals_per_cell"] == protocol["final_deals_per_cell"]
    final_match_decks = decks(int(matches["deck_domain"], 16), matches["deals_per_cell"], len(matches["pools"]))
    assert len(final_match_decks) == matches["deck_count"]
    finalized_sessions = set()
    counts = [0, 0]
    with (final_dir / "final-states.jsonl").open(encoding="utf-8") as details:
        for line in details:
            row = json.loads(line)
            finalized_sessions.add(row["session_key"])
            regrets = row["regret_against_model_reference_bb"]
            if material(regrets[0], protocol["major_state_regret_bb"]):
                for arm in range(2):
                    counts[arm] += material(regrets[arm + 1], protocol["major_state_regret_bb"])
    for key, value in zip(("common_material_original", "common_material_candidate"), counts):
        assert states["summary"][key] == value
    state_decks = {scramble(session ^ (i << 36)) for session in finalized_sessions for i in range(16)}
    assert final_match_decks.isdisjoint(state_decks)
    all_final = final_match_decks | state_decks
    old_build = exported_sessions(exe, old_data, 56000, 25, 33)
    training = exported_sessions(exe, new_data, protocol["independent_training_states"], 16, 36)
    assert old_build.isdisjoint(training) and all_final.isdisjoint(training | old_build)
    base_fit = {scramble(scramble(723061) ^ i) for i in range(360000)}
    assert all_final.isdisjoint(base_fit)
    assert all_final.isdisjoint(decks(0x7195F126EF6DBA84, 3600, 6))
    assert all_final.isdisjoint(decks(0x45381CD6159DEF77, 1800, 6))
    assert all_final.isdisjoint(decks(int(protocol["development_deck_domain"], 16), 360, 7))
    seed = int(protocol["training_state_domain"], 16)
    train_warmup = warmups([scramble(seed ^ 0x5EFC8A744A2A138D ^ m) for m in range(3)])
    final_warmup = warmups(matches["market_seeds"] + [m["seed"] for m in states["market_parameters"]])
    assert all_final.isdisjoint(train_warmup | final_warmup)
    print(json.dumps({"format": "teacher-audit-separation-v1", "final_match_decks": len(final_match_decks),
                      "final_state_session_decks": len(state_decks), "prior_fast_session_decks": len(old_build),
                      "training_session_decks": len(training), "fitted_v1_keys": len(base_fit),
                      "independent_warmup_decks": len(train_warmup | final_warmup),
                      "key_overlaps": 0, "shared_material_cases": counts}, sort_keys=True))


if __name__ == "__main__":
    main()
