"""Audit full-hand mixed evaluation independently of its scoring and model reader."""
import argparse
import json
from pathlib import Path

import numpy as np

from protocol import read, sha, publish

ORDER = ["decisions", "informed_or_matched", "empty_uniform", "missing_uniform"]


def check(condition, problem):
    if not condition:
        raise ValueError(problem)


def integer_array(values, shape):
    data = np.asarray(values)
    check(data.shape == shape and data.dtype.kind in "iu", f"expected integer array {shape}")
    return data


def components(freeze, pre, post):
    before, after = [freeze["models"][k] for k in (pre, post)]
    hashes = {}
    for arm in (before, after):
        path = arm["manifest"]
        check(sha(path) == arm["sha256"], "manifest changed")
        hashes[path] = arm["sha256"]
    history = before["preflop_history"]
    frozen_average = after["postflop_average"]
    hashes[frozen_average["path"]] = frozen_average["sha256"]
    hashes[history["path"]] = history["sha256"]
    if history["format"] == "zoom8-segmented-temporal-f32-v1":
        check(sha(history["path"]) == history["sha256"], "preflop index changed")
        for item in read(history["path"])["chunks"]:
            hashes[item["path"]] = item["sha256"]
    for key in (before, after):
        model = read(key["manifest"])
        for name, digest in model["bucket_sha256"].items():
            path = str(Path(freeze["buckets"])/name)
            check(hashes.setdefault(path, digest) == digest, "bucket tables differ")
    return hashes


def parse(path, label, freeze, deck, reference=False):
    fields = freeze["fields"]
    n = freeze["clusters"]
    pre, post = freeze["stages"][label]
    expect = components(freeze, pre, post)
    rules = freeze["config"]
    game = rules["game"]
    bb = game["bb"]
    stacks = np.asarray(game["stacks"], dtype=np.int64)
    payoff = np.empty((len(fields), n, 8), dtype=np.int64)
    rake = np.empty_like(payoff)
    seen = np.zeros((len(fields), n), dtype=bool)
    packets = {}
    runtime_arm = freeze["models"][label]["manifest"] if reference else label
    with path.open(encoding="utf8") as stream:
        for raw in stream:
            r = json.loads(raw)
            kind = r["type"]
            check(r["arm"] == runtime_arm, "arm identifier mismatch")
            if kind != "cluster":
                check(kind in ("protocol", "summary", "model_integrity") and kind not in packets,
                      "unexpected or duplicate metadata")
                packets[kind] = r
                continue
            check("protocol" in packets and "summary" not in packets, "unexpected cluster ordering")
            c = r["cluster"]
            field = fields.index(r["field"])
            check(type(c) is int and 0 <= c < n and not seen[field, c], "unknown or duplicate deal")
            check(r["complete_hands"] == 8 and r["illegal_count"] == r["conservation_failures"] == 0,
                  "incomplete or invalid hand")
            net = integer_array(r["returns_ticks"], (8,))
            house = integer_array(r["rake_ticks"], (8,))
            check(np.all(net >= -stacks) and np.all(net <= stacks.sum()-stacks), "payoff outside stack bounds")
            check(np.all((house >= 0) & (house <= bb*game["cap_bb"])), "invalid rake")
            if "returns_original_bb" in r:
                check(np.array_equal(r["returns_original_bb"],net/bb), "incorrect original BB conversion")
            payoff[field,c] = net
            rake[field,c] = house
            seen[field,c] = True
    check(seen.all(), "incomplete rotations")
    p, s, integrity = [packets[k] for k in ("protocol", "summary", "model_integrity")]
    check(p["deck_seed"] == deck and p["clusters_per_field"] == n and p["hero_rotations"] == 8
          and p["fields"] == len(fields) and p["game"] == game and p["sizing"] == rules["sizing"],
          "sampling, game or action menu differs")
    if not reference:
        check(p["preflop_manifest"] == freeze["models"][pre]["manifest"]
              and p["postflop_manifest"] == freeze["models"][post]["manifest"], "wrong street binding")
    check(not p.get("passthrough",False) and not p.get("search",False), "unexpected inference mode")
    consumed = p["consumed_sha256"]
    check(all(consumed.get(k) == v for k,v in expect.items()), "wrong model file or bucket bindings")
    check(integrity["consumed_sha256"] == consumed and integrity["unchanged_after_evaluation"] is True,
          "missing model integrity proof")
    check(s["complete_hands"] == n*len(fields)*8 and s["illegal_count"] == s["conservation_failures"] == 0
          and s["counter_order"] == ORDER, "invalid native summary")
    counts = integer_array(s["counts"], (4,4))
    check(np.all(counts >= 0) and np.array_equal(counts[:,0], counts[:,1:].sum(axis=1)), "counter totals")
    field_counts = None
    if not reference:
        field_counts = integer_array(s["field_counts"],(len(fields),4,4))
        check(np.all(field_counts>=0) and np.array_equal(field_counts.sum(axis=0),counts)
              and np.array_equal(field_counts[:,:,0],field_counts[:,:,1:].sum(axis=2)), "field count totals")
    return payoff, rake, counts, s["low_reach"], field_counts


def audit(freeze_path, directory, confirmation=None):
    f = read(freeze_path)
    arms = ["early", "late", confirmation] if confirmation else list(f["stages"])
    deck = f["confirmation"]["deck_seed"] if confirmation else f["deck_seed"]
    result = dict(freeze_sha256=sha(freeze_path),deck_seed=deck,clusters=f["clusters"],
                  full_hands_per_arm=8*len(f["fields"])*f["clusters"], stage="confirmation" if confirmation else "diagnostic",
                  replays={},arm_sha256={},same_preflop_checks=[])
    field_counts = {}
    low_reach = {}
    for label in arms:
        path = directory/(label+".jsonl")
        result["arm_sha256"][label] = sha(path)
        net, rake, counts, low, field_counts[label] = parse(path,label,f,deck)
        low_reach[label] = low
        if not confirmation and label in ("early","late"):
            old = f["previous_data"][label]
            previous = Path(old["file"])
            check(sha(previous) == old["sha256"], "frozen reference differs")
            old_net,old_rake,old_counts,old_low,_ = parse(previous,label,f,deck,reference=True)
            check(np.array_equal(net,old_net) and np.array_equal(rake,old_rake), f"{label} seat outcomes differ")
            check(np.array_equal(counts,old_counts) and low == old_low, f"{label} native query counts differ")
            result["replays"][label] = dict(net_ticks_equal=True,rake_ticks_equal=True,low_reach_equal=True,
                                           four_street_counts_equal=True,previous_sha256=old["sha256"])
    for mix in (confirmation,) if confirmation else ("late_pre","late_post"):
        pre = f["stages"][mix][0]
        check(np.array_equal(field_counts[mix][:,0],field_counts[pre][:,0])
              and low_reach[mix] == low_reach[pre], f"{mix} differs from intended preflop")
        result["same_preflop_checks"].append([mix,pre])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("freeze","directory","receipt"):
        ap.add_argument(k,type=Path)
    ap.add_argument("--confirmation",choices=["late_pre","late_post"])
    a = ap.parse_args()
    output = audit(a.freeze,a.directory,a.confirmation)
    publish(a.receipt,output)
    print("Verified model bindings, every deal rotation, category totals and street routing.",flush=True)
