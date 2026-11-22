"""Recheck the locked expanded-sizing release against its serialized evidence."""
import json
from pathlib import Path
import sys

from teacher_audit import decks, digest, material, scramble, warmups


def main():
    work, executable, original, candidate = (Path(p).resolve() for p in sys.argv[1:5])

    def report(name):
        return json.loads((work / (name + ".json")).read_text(encoding="utf-8"))

    seal = report("frozen")
    protocol = seal["protocol"]
    training = report("training")
    results = report("final-matches")
    states = report("final-states")
    speed = report("performance")
    assert seal["windows_exe_sha256"] == digest(executable)
    assert seal["original_sha256"] == digest(original) == results["original_sha256"] == states["original_sha256"]
    assert seal["candidate_sha256"] == digest(candidate) == results["candidate_sha256"] == states["candidate_sha256"]
    assert digest(candidate) == speed["model_sha256"] and speed["engineering_gates"][1]
    assert report("math")["mismatch_count"] == 0 and results["illegal"] == 0
    assert results["deals_per_cell"] == protocol["final_deals_per_cell"]
    assert results["deck_domain"] == protocol["final_match_domain"]
    assert states["deck_domain"] == protocol["final_state_domain"]
    assert states["summary"]["states"] == protocol["final_state_positions"]
    assert training["states"] == protocol["labeled_positions"]

    cases = []
    with (work / "final-states.jsonl").open(encoding="utf-8") as source:
        for line in source:
            cases.append(json.loads(line))
    assert len(cases) == states["summary"]["states"]
    before = set()
    after = set()
    off_menu_sizes_taken = 0
    for index, case in enumerate(cases):
        regrets = case["regret_against_model_reference_bb"]
        if material(regrets[0], 2):
            if material(regrets[1], 2):
                before.add(index)
            if material(regrets[2], 2):
                after.add(index)
        if case["candidate"]["kind"] == 2:
            low, high = case["raise_to_bounds_ticks"]
            assert low <= case["candidate"]["raise_to_chips"] <= high
        for value in case["values"]:
            if value["action"] == case["candidate"] and value["teacher_q_bb"] is None:
                off_menu_sizes_taken += 1
    assert len(before) == states["summary"]["common_material_original"]
    assert len(after) == states["summary"]["common_material_candidate"]

    final = decks(int(results["deck_domain"], 16), results["deals_per_cell"], 7)
    assert len(final) == results["deck_count"]
    sessions = {case["session_key"] for case in cases}
    case_decks = {scramble(session ^ (index << 36)) for session in sessions for index in range(16)}
    assert final.isdisjoint(case_decks)
    final |= case_decks
    training_sessions = training["labeled_session_ids"]
    assert len(set(training_sessions)) == training["sessions"]
    training_decks = {scramble(session ^ (index << 36)) for session in training_sessions for index in range(16)}
    assert final.isdisjoint(training_decks)
    for domain, count, pools in [
        (int(protocol["development_match_domain"], 16), protocol["development_deals_per_cell"], 7),
        (0xD02F5A9187E34C16, 1800, 7),
        (0x7195F126EF6DBA84, 3600, 6),
        (0x45381CD6159DEF77, 1800, 6),
    ]:
        assert final.isdisjoint(decks(domain, count, pools))
    training_source = int(protocol["training_state_domain"], 16)
    seeds = results["market_seeds"] + [item["seed"] for item in states["market_parameters"]]
    seeds += [scramble(training_source ^ 0x5EFC8A744A2A138D ^ i) for i in range(3)]
    assert final.isdisjoint(warmups(seeds))
    print(json.dumps({"format": "zoom8-sizing-verification-v1", "key_overlaps": 0,
                      "training_session_decks": len(training_decks), "final_state_decks": len(case_decks),
                      "candidate_used_expanded_size": off_menu_sizes_taken,
                      "common_material_original": len(before), "common_material_candidate": len(after),
                      "common_material_resolved": len(before - after), "common_material_added": len(after - before),
                      "candidate_sha256": digest(candidate)}, sort_keys=True))


if __name__ == "__main__":
    main()
