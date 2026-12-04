"""Decode the held-out ledgers and independently reconstruct the first 16 deck clusters."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from judge import EXPS, GAME_VERSION, check, module, read, sha
import reference as ref


@lru_cache(maxsize=2)
def buckets_for(deck_seed, directory):
    witness = module("migration_index_oracle", EXPS / "zoom8-fixed200-100m-actions-v1/verify.py")
    return witness.sample_buckets(deck_seed, Path(directory))


def price_key(state, menu, sizing, version):
    key = ref.coarse_key(state, menu, sizing)
    if version == "zoom8-mixed-depth-v2":
        return key
    check(version == GAME_VERSION, "unexpected policy abstraction")
    seat = state.actor
    cost = min(state.to_call(), state.stacks[seat])
    if not state.street or not cost:
        return key
    # Use the acting player's maximum matched contributions after a call.
    # Sum each seat independently, including folded money and excluding unmatchable excess.
    hero_ceiling = state.total[seat] + cost
    reachable = cost + sum(min(amount, hero_ceiling) for amount in state.total)
    band = (cost * 20) // reachable
    return ((key ^ band) * 0x100000001B3) & ((1 << 64) - 1)


def reconstruct(hand, schedule, cluster, field, hero, arm, freeze, net, rake, wanted, buckets):
    seed = schedule["deck_seed"]
    d = ref.deck(seed, cluster)
    st = ref.state_ref.State(d, 7, schedule["stacks"][cluster])
    decision_ordinals = Counter()
    counters = Counter()
    visits = np.zeros((4, 3), dtype=np.int64)
    evidence = {v["step"]:v for v in hand["hero"]}
    check(len(evidence) == len(hand["hero"]), "duplicate native policy observation")
    last_street = None
    for step, index in enumerate(hand["path"]):
        check(not st.terminal, "action after settlement")
        seat, last_street = st.actor, st.street
        options = ref.menu(st, freeze["sizing"])
        coin = ref.draw(seed, cluster, field, hero, seat, st.street, decision_ordinals[seat, st.street])
        decision_ordinals[seat, st.street] += 1
        if hero != seat:
            expected = ref.opponent(field, st, options, coin)
        elif arm == "fold":
            expected = 0  # Fold if facing a wager, otherwise free check.
        else:
            w = evidence.pop(step)
            key = price_key(st, options, freeze["sizing"], freeze["models"][arm]["rules"])
            b = buckets[tuple(st.holes[seat]) + tuple(st.board)]
            check((key, b) == (w["key"], w["bucket"]), "public/private abstract key differs")
            index_key = ref.public.scramble(key ^ (((b + 1) * ref.public.GOLDEN) & ref.public.MASK)) | 1
            check(index_key not in wanted or wanted[index_key] == w["weights"], "inconsistent index witness")
            wanted[index_key] = w["weights"]
            expected = ref.learned_index(w, len(options), coin)
            visits[st.street, w["source"]] += 1
            counters["independent_hero_queries"] += 1
        check(index == expected and 0 <= index < len(options), "draw or legal action mismatch")
        st.apply(options[index])
        counters["independent_actions"] += 1
    check(not evidence and st.terminal and last_street is not None, "invalid end of independent replay")
    settled = ref.math_ref.settle(st.total, st.folded, st.holes, d[16:21], 7, 500, 2000,
                                  False, len(st.live) > 1 or last_street > 0)
    check(settled["utilities"] == hand["net_all"] and settled["utilities"][hero] == net and
          settled["rake"] == rake, "independent main, side, refund or rake accounting disagrees")
    counters["independently_replayed_hands"] += 1
    counters["replayed_hands_with_side_pot"] += len(settled["pots"]) > 1
    counters["replayed_hands_with_refund"] += any(settled["refunds"])
    counters["replayed_hands_with_tied_pot"] += any(len(p["winners"]) > 1 for p in settled["pots"])
    return visits, counters


def load_arm(base, phase, n, arm, freeze, schedule):
    """Return (hero net ticks[deck,field,seat], lookup sources[deck,field,street,source], evidence)."""
    base = Path(base)
    path = base / phase / (arm + ".jsonl")
    hash_value = sha(path)
    receipt = read(path.with_suffix(".jsonl.receipt.json"))
    check(receipt["raw_sha256"] == hash_value and receipt["exe_sha256"] == freeze["judge_sha256"],
          "changed ledger or judge")
    check(sha(base / (phase + ".json")) == freeze["layouts_sha256"][phase] and n == len(schedule["stacks"]),
          "unregistered schedule or cluster count")
    net = np.empty((n, 3, 8), dtype=np.int64)
    rake = np.empty_like(net)
    visits = np.empty((n, 3, 4, 3), dtype=np.int64)
    checks, wanted = Counter(), {}
    buckets = buckets_for(schedule["deck_seed"], freeze["buckets"]) if arm != "fold" else {}
    with path.open("rb") as f:
        h = json.loads(next(f))
        check(h == dict(type="header", arm=arm, model_sha256=freeze["models"].get(arm, {}).get("sha256"),
                        phase=phase, deals=n, deck_seed=schedule["deck_seed"], schedule_sha256=freeze["layouts_sha256"][phase],
                        game=freeze["game"], sizing=freeze["sizing"]), "unregistered model, game or deck seed")
        for c, stacks in enumerate(schedule["stacks"]):
            for field in range(3):
                row = json.loads(next(f))
                check(row["type"] == "cluster" and row["cluster"] == c and row["field"] == field and
                      row["stacks"] == stacks, "missing or different paired arrangement")
                for array, values, shape in ((net, row["net"], (8,)), (rake, row["rake"], (8,)),
                                             (visits, row["support"], (4, 3))):
                    arr = np.asarray(values)
                    check(arr.shape == shape and arr.dtype.kind == "i", "non-integer or missing measurement")
                    array[c, field] = arr
                if c < 16:
                    check(tuple(row["deck"]) == ref.deck(schedule["deck_seed"], c) and len(row["audit"]) == 8,
                          "wrong deck or incomplete witness")
                    counts = np.zeros((4, 3), dtype=np.int64)
                    for hero in range(8):
                        sample, stats = reconstruct(row["audit"][hero], schedule, c, field, hero, arm, freeze,
                                                    net[c, field, hero], rake[c, field, hero], wanted, buckets)
                        counts += sample
                        checks.update(stats)
                    check(np.array_equal(counts, visits[c, field]), "source totals differ from independent traces")
        trailer = json.loads(next(f))
        check(trailer == dict(type="summary", complete_hands=n*24, illegal=0, settlement_errors=0)
              and next(f, None) is None, "incomplete hand or extra ledger data")
    layouts = np.asarray(schedule["stacks"])[:, None, :]
    check(np.all(net >= -layouts) and np.all(net <= layouts.sum(axis=2, keepdims=True)-layouts)
          and np.all((rake >= 0) & (rake <= 2000)) and visits.min() >= 0, "invalid payout or support count")
    if arm == "fold":
        check(np.all(net >= -np.array([100,200,400,0,0,0,0,0])) and not visits.any(), "invalid passive control")
    distinct = ref.disk_witnesses(freeze["models"][arm]["file"], wanted) if arm != "fold" else 0
    return net, visits, dict(**checks, raw_sha256=hash_value, independent_export_keys=distinct,
                             terminal_net_rows=n*24, illegal=0, settlement_errors=0)
