"""Replay both mixed-depth exports using independent policy, hand and settlement implementations."""
import argparse
from collections import Counter
import json
from itertools import permutations, product
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "generated" / HERE.name
OLD = EXP / "zoom8-mixed-local-migration-v1"
sys.path.insert(0, str(OLD))
from judge import module, check, read, sha, publish
from judge_verify import price_key, ref

decoder = module("historical_reference_decoder", EXP / "zoom8-fixed200-100m-actions-v1/verify.py")
SEEDS = (11, 22, 33)
VERSIONS = ("v2", "v3")
STRATA = ("iid", "iid", "interior", "boundary")
ITERATION = 4_194_304
SOURCE_SHA = "cb94356211a7f0e3d4d5ee9f9cffc1294a42bfbd46e78b63ef389a9bac4fcc89"
PROTOCOL_SHA = "90c768456dc8359d592cfebb5d305646594c67d4a3e6faffe20701e8a6b463f9"
Z = NormalDist().inv_cdf(.975)


def load_original_policies():
    path = OLD / "receipts/freeze.json"
    check(sha(path) == SOURCE_SHA, "archived six-model source changed")
    original = read(path)
    policies, meta = {}, {}
    for seed, version in product(SEEDS, VERSIONS):
        tag = "late" if version == "v3" else "v2"
        spec = original["models"][f"{tag}-{seed}"]
        model, config = Path(spec["file"]), Path(spec["config"])
        export = Path(str(model) + ".export.json")
        side, cfg = read(export), read(config)
        marker = Path(side["source"]) / "complete.json"
        checkpoint = read(marker)
        rules = "zoom8-mixed-depth-" + version
        check(sha(export) == spec["export_sidecar_sha256"] and spec["config_sha256"] == sha(config)
              and spec["marker_sha256"] == sha(marker) and side["policy_sha256"] == spec["sha256"]
              and side["seed"] == cfg["seed"] == spec["seed"] == seed
              and spec["rules"] == cfg["format"] == side["rules"] == rules
              and checkpoint["iteration"] == side["iteration"] == spec["stage"] == ITERATION
              and side["mode"] == "average_or_uniform" and cfg["game"] == original["game"]
              and cfg["sizing"] == original["sizing"] and cfg["bucket_hashes"] == original["bucket_hashes"],
              "seed, version, original stack rules or export identity mismatch")
        policies[seed, version] = decoder.Policy({"model": str(model), "model_sha256": spec["sha256"]})
        meta[seed, version] = spec
    folder = Path(original["buckets"])
    check(all(sha(folder/name) == value for name, value in original["bucket_hashes"].items()),
          "original card buckets changed")
    return original, policies, meta


def replay_table(deck_seed, cluster, focal, layout, sizing, players, buckets):
    deck = ref.deck(deck_seed, cluster)
    state = ref.state_ref.State(deck, 7, layout)
    ordinals, path = Counter(), []
    while not state.terminal:
        actor, street = state.actor, state.street
        model, rules = players[int(actor == focal)]
        actions = ref.menu(state, sizing)
        bucket = buckets[tuple(state.holes[actor])+tuple(state.board)]
        key = price_key(state, actions, sizing, rules)
        draw = ref.draw(deck_seed, cluster, 0, 0, actor, street, ordinals[actor, street])
        ordinals[actor, street] += 1
        action, source = model.choose(key, bucket, len(actions), draw)
        path.append([actor, street, action, source])
        state.apply(actions[action])
    value = ref.math_ref.settle(state.total, state.folded, state.holes, deck[16:21], 7, 500, 2000,
                                False, len(state.live) > 1 or path[-1][1] > 0)
    return value, path


def load_cell(raw, trace, header, layouts, n, decks, sizing, players, buckets):
    check(raw.stat().st_size == n*8*9*4, "incomplete mixed cash-game ledger")
    hands = np.memmap(raw, dtype="<i4", mode="r", shape=(n, 8, 9))
    for start in range(0, n, 4096):
        end = min(start+4096, n)
        block = hands[start:end]
        nets, rake = block[:,:,:8], block[:,:,8]
        stacks = layouts[start:end, None, :]
        check(np.all(nets >= -stacks) and np.all(nets <= stacks.sum(axis=2, keepdims=True)-stacks)
              and np.all((rake >= 0) & (rake <= 2000)) and np.all(nets.sum(axis=2, dtype=np.int64)+rake == 0),
              f"unbalanced table, excessive rake or out-of-stack payout in {raw.name}")
    checks = Counter(terminal_tables_checked=n*8)
    with trace.open("rb") as stream:
        actual_header = json.loads(next(stream))
        check(all(actual_header.get(k) == v for k,v in header.items()), f"incorrect identity on {raw.name}")
        for cluster in range(min(32,n)):
            layout = layouts[cluster].tolist()
            if cluster < 16:
                row = json.loads(next(stream))
                check(row["type"] == "cluster" and row["cluster"] == cluster and tuple(row["deck"]) == ref.deck(decks, cluster)
                      and row["stacks"] == layout and len(row["trace"]) == 8
                      and np.array_equal(row["net"], hands[cluster,:,:8]) and np.array_equal(row["rake"], hands[cluster,:,8]),
                      f"wrong traced deal, starting stacks or native ledger in {raw.name}/{cluster}")
            for focal in range(8):
                value, path = replay_table(decks, cluster, focal, layout, sizing, players, buckets)
                check(np.array_equal(hands[cluster,focal], [*value["utilities"], value["rake"]]),
                      f"independent payout mismatch in {raw.name}/{cluster}/{focal}")
                checks["independently_replayed_tables"] += 1
                checks["replayed_side_pots"] += len(value["pots"]) > 1
                checks["replayed_refunds"] += any(value["refunds"])
                checks["replayed_ties"] += any(len(p["winners"]) > 1 for p in value["pots"])
                if cluster < 16:
                    check(path == row["trace"][focal], f"independent actions or policy lookup mismatch in {raw.name}/{cluster}/{focal}")
                    checks["independently_checked_decisions"] += len(path)
        end = json.loads(next(stream))
        check(end["type"] == "summary" and end["complete_hands"] == n*8 and end["illegal"] == end["settlement_errors"] == 0
              and next(stream, None) is None, f"incorrect completion manifest on {raw.name}")
    # Physical seat r is the singleton for the r-th rotation, irrespective of model, stack or action path.
    return np.stack([hands[:,r,r] for r in range(8)], axis=1), checks


def estimate(means, quantile=Z):
    n = len(means)
    centre = float(np.sum(means, dtype=np.float64)) / n
    se = (np.dot(means-centre, means-centre) / (n*(n-1))) ** .5
    return {"bb100": centre, "paired95":[centre-quantile*se, centre+quantile*se]}


def lower_tenth(table):
    # Count integer outcomes, including the exact probability mass needed at ties.
    low = int(table.min())
    hist = np.bincount((table-low).ravel())
    cumul = hist.cumsum()
    cut_bin = int(np.searchsorted(cumul, table.size//10 + 1))
    less = int(cumul[cut_bin-1]) if cut_bin else 0
    net_below = int(hist[:cut_bin] @ (np.arange(cut_bin,dtype=np.int64)+low))
    cut = cut_bin + low
    total = net_below*10 + (table.size-10*less)*cut
    risk = total/(table.size*200)
    influences = np.minimum(table-cut, 0).mean(axis=1) / 20
    return risk, influences


def paired_report(before, after):
    n = len(before)
    a, b = before.reshape(n,-1), after.reshape(n,-1)
    early = a.sum(axis=1, dtype=np.int64) / (2*a.shape[1])
    late = b.sum(axis=1, dtype=np.int64) / (2*b.shape[1])
    ca, xa = lower_tenth(a)
    cb, xb = lower_tenth(b)
    half = np.std(xb-xa, ddof=1) * Z / np.sqrt(n)
    return dict(v2=estimate(early), v3=estimate(late), delta=estimate(late-early),
                tail={"v2":ca, "v3":cb, "delta":cb-ca, "paired95":[cb-ca-half, cb-ca+half]})


def verify(base):
    protocol = HERE / "protocol.json"
    p = read(protocol)
    registration = read(base / "judge-complete.json")
    schedule = read(base / "confirm.json")
    excluded = read(base / "exclusions.json")
    sha_protocol, sha_schedule = sha(protocol), sha(base / "confirm.json")
    n, decks = p["evaluation"]["clusters"], p["evaluation"]["deck_seed"]
    check(p["source_freeze_sha256"] == SOURCE_SHA and registration["accepted"]
          and registration["protocol_sha256"] == sha_protocol == PROTOCOL_SHA
          and registration["schedule_sha256"] == sha_schedule and schedule["deck_seed"] == decks
          and schedule["stratum_cycle"] == list(STRATA)
          and registration["source_freeze_sha256"] == SOURCE_SHA
          and registration["exclusions_sha256"] == sha(base / "exclusions.json") and excluded["accepted"]
          and excluded["layouts_sha256"]["confirm"] == sha_schedule
          and excluded["training_layouts_scanned"] == len(SEEDS)*ITERATION
          and excluded["heldout_distinct_multisets"] == excluded["heldout_distinct_vectors"] == n+1,
          "wrong completed run or missing exhaustive separation from training layouts")
    layouts = np.asarray(schedule["stacks"])
    check(n == 131072 and layouts.shape == (n,8) and layouts.dtype.kind in "iu"
          and np.all((layouts>=10000) & (layouts<=60000)), "invalid stack schedule")
    source, policies, specs = load_original_policies()
    buckets = decoder.sample_buckets(decks, Path(source["buckets"]))
    totals = np.empty((2,n,3,2,2,8), dtype=np.int32)
    labels, checks = set(), Counter()
    for focal_seed, opponent in permutations(SEEDS, 2):
        for ov, hv in product(VERSIONS, repeat=2):
            label = f"seed{focal_seed}-vs{opponent}-{ov}-{hv}"
            labels.add(label)
            raw = base / "raw" / (label+".bin")
            traced = raw.with_suffix(".trace.jsonl")
            check(sha(raw)==registration["raw_sha256"][label] and sha(traced)==registration["trace_sha256"][label],
                  f"cell fingerprint mismatch in {label}")
            hs, os = specs[focal_seed,hv], specs[opponent,ov]
            header = dict(type="header", hero_seed=focal_seed, opponent_seed=opponent, hero_version=hv, opponent_version=ov,
                          hero_sha256=hs["sha256"], opponent_sha256=os["sha256"], iteration=ITERATION, deck_seed=decks,
                          clusters=n, protocol_sha256=sha_protocol, schedule_sha256=sha_schedule, game=source["game"],
                          sizing=source["sizing"])
            pair = [(policies[opponent,ov], os["rules"]), (policies[focal_seed,hv], hs["rules"])]
            cell, counter = load_cell(raw, traced, header, layouts, n, decks, source["sizing"], pair, buckets)
            rival_index = [s for s in SEEDS if s!=focal_seed].index(opponent)
            totals[VERSIONS.index(hv), :, SEEDS.index(focal_seed), rival_index, VERSIONS.index(ov)] = cell
            checks.update(counter)
    check(labels == set(registration["raw_sha256"]) == set(registration["trace_sha256"])
          and checks["terminal_tables_checked"] == registration["complete_hands"], "unexpected cells or hand totals")
    strata = np.array(STRATA)[np.arange(n)%4]
    scopes = {}
    for group in dict.fromkeys(STRATA):
        mask = strata == group
        a, b = totals[0,mask], totals[1,mask]
        scopes[group] = {
            "independent_deal_clusters": int(mask.sum()), "overall": paired_report(a,b),
            "by_focal_seed": {str(seed):paired_report(a[:,i],b[:,i]) for i,seed in enumerate(SEEDS)},
            "by_opponent_version": {v:paired_report(a[:,:,:,i],b[:,:,:,i]) for i,v in enumerate(VERSIONS)},
        }
    return dict(accepted=True, schedule_sha256=sha_schedule, protocol_sha256=sha_protocol,
                native_receipt_sha256=sha(base/"judge-complete.json"), matched_cells=len(labels), checks=dict(checks),
                scopes=scopes)


def compare_report(report, scores):
    for group, block in report["scopes"].items():
        other = scores["scopes"][group]
        groups = [(block["overall"],other["overall"])]
        for key in ("by_focal_seed","by_opponent_version"):
            groups.extend((v,other[key][tag]) for tag,v in block[key].items())
        for mine, theirs in groups:
            for v in ("v2","v3","delta"):
                for key in ("bb100","paired95"):
                    check(np.allclose(mine[v][key],theirs[v][key],rtol=0,atol=1e-8), f"independent {v} {key} disagrees")
            for v in VERSIONS:
                check(abs(mine["tail"][v]-theirs["tail"][v]["cvar10_bb"])<1e-8, "independent CVaR disagrees")
            check(np.allclose(mine["tail"]["paired95"],theirs["tail"]["paired95"],rtol=0,atol=1e-8),
                  "independent CVaR paired interval disagrees")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE/"verification.json")
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    report = verify(args.data)
    if args.scores:
        compare_report(report, read(args.scores))
    publish(args.output, report)
    print(json.dumps(dict(accepted=report["accepted"], checks=report["checks"], primary=report["scopes"]["iid"]["overall"])))
