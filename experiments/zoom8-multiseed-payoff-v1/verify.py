"""Verify all native hand records and historical prefix results before opening the scorer."""
import argparse
import json
from pathlib import Path

from protocol import publish, read, sha


SEALED = "fffcac8e4fe4863139c9463936bd363689bdf8c62fca7130528321a5b77612d8"
CONTROL_ARMS = ("uniform", "fold_free_check")
COUNTERS = ["decisions", "informed_or_matched", "empty_uniform", "missing_uniform"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def native_inputs(freeze, model):
    path = model["manifest"]
    check(sha(path) == model["sha256"], "model manifest identity changed")
    m = read(path)
    stage = model["stage"]
    profile = m["profile"]
    check(m["completed_boundary"] == stage and profile["seed"] == m["seed"] == model["seed"]
          and m["information_mode"] == "legacy" and profile["original_bb_ticks"] == 200
          and profile["tick_units_per_chip"] == 100, "incorrect seed, stage or units")
    check(all(m[k] == profile[k] == freeze["config"][k] for k in ("game", "sizing")), "incorrect rules or menu")
    raw = m["raw_proofs"][str(stage)]
    history = m["storage_archive"]
    post = m["post_model"]
    check(history["format"] == "zoom8-lossless-temporal-f32-v1"
          and history["verified_snapshots"] == len(m["snapshots"])
          and post["verified_native_boundary"] == stage and post["scope"] == "postflop only", "wrong checkpoint format")
    hashes = {path: model["sha256"]}
    for part in (raw, history, post):
        check(Path(part["path"]).is_file(), f"missing model input {part['path']}")
        hashes[part["path"]] = part["sha256"]
    sidecar = post["path"] + ".meta.json"
    side = read(sidecar)
    check(side["iteration"] == stage and side["model_sha256"] == post["sha256"]
          and side["checkpoint_sha256"] == raw["sha256"] and side["config_sha256"] == m["native_config_sha256"],
          "postflop policy sidecar does not bind this model")
    hashes[sidecar] = sha(sidecar)
    for name, digest in m["bucket_sha256"].items():
        hashes[str(Path(freeze["buckets"])/name)] = digest
    return hashes


def check_header(r, f, phase, model, inputs):
    parity = phase == "parity"
    n = f["golden_clusters"] if parity else f["clusters"]
    deck = f["golden_deck_seed"] if parity else f["deck_seed"]
    check(r["type"] == "protocol" and r["deck_seed"] == deck and r["clusters_per_field"] == n
          and r["fields"] == len(f["fields"]) and r["hero_rotations"] == 8, "deck, sample or rotation differs")
    if model is None:
        check(r["version"] == "zoom8-independent-synthetic-v1" and r["configuration"] == f["config"]
              and r["original_bb_ticks"] == 200 and r["models"] == [] and r["model_sha256"] == {}
              and r["bucket_directory"] == f["buckets"] and r["unknown_policy"] == "uniform",
              "control runtime differs")
    else:
        check(r["version"] == f["version"] and r["phase"] == phase and r["arm"] == model["manifest"]
              and r["training_seed"] == model["seed"] and r["stage"] == model["stage"]
              and r["game"] == f["config"]["game"] and r["sizing"] == f["config"]["sizing"]
              and r["passthrough"] is False and r["search"] is False and r["consumed_sha256"] == inputs,
              "runtime model, rules, mode or underlying policy files differ")
    return n


def hand_row(r, game):
    check(r["complete_hands"] == 8 and r["illegal_count"] == r["conservation_failures"] == 0,
          "invalid action or settlement")
    bb = game["bb"]
    net, rake = r["returns_ticks"], r["rake_ticks"]
    check(len(net) == len(rake) == len(r["returns_original_bb"]) == 8, "missing seat rotation")
    for hero, (pay, house, original_bb) in enumerate(zip(net, rake, r["returns_original_bb"], strict=True)):
        stack = game["stacks"][hero]
        check(type(pay) is int and -stack <= pay <= sum(game["stacks"])-stack
              and type(house) is int and 0 <= house <= bb*game["cap_bb"]
              and original_bb == pay/bb, "invalid tick value, rake or BB conversion")
        if r["arm"] == "fold_free_check":
            forced = (game["sb"], bb, 2*bb, 0, 0, 0, 0, 0)
            check(pay >= -forced[hero], "fold/free-check control spent voluntary chips")
    return net, rake


def golden_prefix(path, digest, f, arms):
    check(sha(path) == digest, f"archived reference hash differs: {path}")
    subset = {}
    field_names = f["fields"]
    keep = f["golden_clusters"]
    with Path(path).open("rb") as stream:
        header = json.loads(next(stream))
        check(header["type"] == "protocol" and header["deck_seed"] == f["golden_deck_seed"]
              and header["clusters_per_field"] >= keep, "incorrect archived deck")
        for line in stream:
            r = json.loads(line)
            if r["type"] == "cluster" and r["cluster"] < keep:
                key = r["arm"], r["field"], r["cluster"]
                check(key[0] in arms and key[1] in field_names and key[2] >= 0 and key not in subset,
                      "duplicate or unexpected golden result")
                subset[key] = hand_row(r, f["config"]["game"])
    check(len(subset) == len(arms)*len(field_names)*keep, "incomplete golden prefix")
    return subset


def verify_file(path, f, phase, model=None, inputs=None, reference=None):
    labels = (model["manifest"],) if model else CONTROL_ARMS
    fields = {field:i for i, field in enumerate(f["fields"])}
    summaries = set()
    game = f["config"]["game"]
    with path.open("rb") as stream:
        n = check_header(json.loads(next(stream)), f, phase, model, inputs)
        seen = {arm:bytearray(n*len(fields)) for arm in labels}
        rake_total = {arm:0 for arm in labels}
        for line in stream:
            row = json.loads(line)
            arm = row["arm"]
            check(arm in labels and arm not in summaries, "unexpected arm or record after its summary")
            if row["type"] == "summary":
                check(all(seen[arm]) and row["complete_hands"] == n*len(fields)*8
                      and row["illegal_count"] == row["conservation_failures"] == 0, "invalid or incomplete arm")
                if model:
                    counters = row["counts"]
                    check(row["counter_order"] == COUNTERS and len(counters) == 4 and all(
                        len(c) == 4 and all(type(x) is int and x >= 0 for x in c) and c[0] == sum(c[1:])
                        for c in counters), "invalid street policy query counters")
                    check(type(row["low_reach"]) is int and 0 <= row["low_reach"] <= counters[0][0], "invalid preflop reach")
                else:
                    check(row["accepted"] is True and row["total_rake_ticks"] == rake_total[arm]
                          and row["shape_mismatch_by_street"] == [0]*4, "invalid control summary")
                    if arm == "fold_free_check":
                        check(all(x["source"] == "BASELINE_FOLD_FREE_CHECK" and x["actions"][2:] == [0,0]
                                  for x in row["source_actions"]), "control took a raise or all-in action")
                summaries.add(arm)
                continue
            field, c = row["field"], row["cluster"]
            check(row["type"] == "cluster" and field in fields and type(c) is int and 0 <= c < n,
                  "invalid or out-of-range deal cluster")
            key = fields[field]*n+c
            check(not seen[arm][key], "duplicate file/field/deal")
            seen[arm][key] = 1
            outcome = hand_row(row, game)
            if reference is not None:
                check(outcome == reference[(arm,field,c)], f"golden hand net or rake differs: {arm}/{field}/{c}")
            rake_total[arm] += sum(outcome[1])
    check(summaries == set(labels), "missing summary")
    return n*len(fields)*8


def verify(freeze_path, directory):
    freeze_hash = sha(freeze_path)
    check(freeze_hash == SEALED, "protocol changed")
    f = read(freeze_path)
    raw_hashes = {}
    arms = {}
    for spec in f["models"]:
        label = f"seed-{spec['seed']}-{spec['stage']}"
        base = directory/label
        expected = native_inputs(f, spec)
        integrity = read(base/"integrity.json")
        check(integrity["arm"] == spec["manifest"] and integrity["unchanged_after_evaluation"] is True
              and integrity["consumed_sha256"] == expected, "end-of-run input hashes differ")
        reference = golden_prefix(spec["golden_file"], spec["golden_sha256"], f, [spec["manifest"]])
        parity = verify_file(base/"parity.jsonl", f, "parity", spec, expected, reference)
        fresh = verify_file(base/"fresh.jsonl", f, "fresh", spec, expected)
        raw_hashes[label+"/fresh.jsonl"] = sha(base/"fresh.jsonl")
        arms[label] = dict(golden_hands_matched=parity, fresh_hands=fresh, bound_inputs=len(expected),
                           integrity_sha256=sha(base/"integrity.json"), parity_sha256=sha(base/"parity.jsonl"))
    check(sha(f["control_exe"]) == f["control_sha256"] and read(f["control_config"]) == f["config"],
          "control executable or configuration changed")
    reference = golden_prefix(f["golden_controls_file"], f["golden_controls_sha256"], f, CONTROL_ARMS)
    control_parity = verify_file(directory/"controls-parity.jsonl", f, "parity", reference=reference)
    control_fresh = verify_file(directory/"controls.jsonl", f, "fresh")
    raw_hashes["controls.jsonl"] = sha(directory/"controls.jsonl")
    return dict(accepted=True, freeze_sha256=freeze_hash, deck_seed=f["deck_seed"], clusters=f["clusters"],
                full_hands_per_arm=control_fresh, raw_sha256=raw_hashes, arms=arms,
                control_golden_hands_per_arm=control_parity, control_golden_arms=list(CONTROL_ARMS),
                control_parity_sha256=sha(directory/"controls-parity.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze","directory","receipt"):
        parser.add_argument(name, type=Path)
    args=parser.parse_args()
    result = verify(args.freeze, args.directory)
    publish(args.receipt,result)
    print(f"Verified six checkpoints and controls; {result['full_hands_per_arm']} fresh hands per arm.",flush=True)
