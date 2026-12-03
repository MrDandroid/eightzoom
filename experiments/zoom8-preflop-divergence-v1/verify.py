"""Independently replay public betting prefixes and audit paired raw hand outcomes."""
import argparse
import json
import math
import struct
from collections import Counter
from functools import lru_cache
from pathlib import Path

from protocol import publish, read, sha


MASK = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
ROOT_HISTORY = 0x243F6A8885A308D3
POSITIONS = ("SB", "BB", "UTG_STRADDLE", "UTG+1", "LJ", "HJ", "CO", "BTN")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def rotate(x, bits):
    return ((x << bits) | (x >> (64 - bits))) & MASK


def scramble(x):
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def mix(x):
    return scramble((x + GOLDEN) & MASK)


def action_draw(seed, cluster, field, hero, ordinal):
    key = seed ^ mix(cluster) ^ mix(field + 100) ^ mix(hero + 200)
    key ^= mix(hero + 300) ^ mix(400) ^ mix(ordinal + 500)
    return (mix(key) >> 11) / (1 << 53)


@lru_cache(maxsize=20000)
def deal_classes(seed, cluster):
    """Native deck's specified xoshiro256++ and Fisher-Yates, independently expressed."""
    deck = list(range(52))
    start = mix(seed ^ mix(cluster))
    a, b, c, d = (mix((start + i * GOLDEN) & MASK) for i in range(4))
    for end in range(51, 0, -1):
        value = (rotate((a + d) & MASK, 23) + a) & MASK
        j = ((value >> 32) * (end + 1)) >> 32
        deck[j], deck[end] = deck[end], deck[j]
        c, d = c ^ a, d ^ b
        a, b, c, d = a ^ d, b ^ c, c ^ ((b << 17) & MASK), rotate(d, 45)
    result = []
    for first, second in zip(deck[:16:2], deck[1:16:2]):
        low, high = sorted((first // 4, second // 4))
        base = 13 if first % 4 == second % 4 else 91
        bucket = high if low == high else base + high * (high - 1) // 2 + low
        result.append((first, second, bucket))
    return tuple(result)


class Preflop:
    """Separate public-state reconstruction; initial stacks and original BB come from the freeze."""
    def __init__(self, config):
        game = config["game"]
        self.sizing = config["sizing"]
        self.bb = game["bb"]
        self.stacks = game["stacks"]
        self.paid = [game["sb"], self.bb, self.bb * 2, 0, 0, 0, 0, 0]
        self.current = self.increment = self.bb * 2
        self.actor = 3
        self.folded = set()
        self.acted = set()
        self.calls = self.raises = 0
        self.hist = ROOT_HISTORY

    def bounds(self):
        seat = self.actor
        maximum = self.stacks[seat]
        has_opponent = any(q != seat and q not in self.folded and self.paid[q] < chips
                           for q, chips in enumerate(self.stacks))
        if (maximum <= self.current or not has_opponent or
                seat in self.acted and self.current - self.paid[seat] < self.increment):
            return None, None
        return min(self.current + self.increment, maximum), maximum

    def menu(self):
        price = self.current - self.paid[self.actor]
        menu = ["fold", "call"] if price else ["check"]
        minimum, maximum = self.bounds()
        if minimum is None or self.raises >= self.sizing["max_raises"][0]:
            return menu
        if self.raises == 0:
            sizes = [self.bb * units for units in self.sizing["preflop_open_bb"]]
        else:
            pot_after_call = sum(self.paid) + min(price, self.stacks[self.actor] - self.paid[self.actor])
            sizes = [self.current + pot_after_call * num // den for num, den in self.sizing["fractions"]]
        sizes = sorted({max(minimum, min(size, maximum)) for size in [*sizes, maximum]})
        return menu + [f"raise_to_{size}" for size in sizes]

    def group(self):
        if self.raises >= 2:
            return "reraised"
        if self.raises:
            return "single_raise"
        return "limped" if self.calls else "unopened"

    def advance(self, entry):
        seat = self.actor
        check(seat is not None and entry["seat"] == seat, "out of turn or preflop already complete")
        check(entry["to_call_ticks"] == self.current - self.paid[seat], "incorrect price in public history")
        menu = self.menu()
        index = entry["index"]
        check(type(index) is int and 0 <= index < len(menu) and menu[index] == entry["action"],
              "history action or raise size is not in its legal menu")
        action = menu[index]
        h = ((rotate(self.hist, 23) ^ (index + 1)) * GOLDEN) & MASK
        self.hist = h ^ (h >> 29)
        if action == "fold":
            self.folded.add(seat)
        elif action == "call":
            self.paid[seat] = min(self.current, self.stacks[seat])
            self.calls += 1
        elif action != "check":
            amount = int(action.removeprefix("raise_to_"))
            if amount - self.current >= self.increment:
                self.acted.clear()
                self.increment = amount - self.current
            self.paid[seat] = self.current = amount
            self.raises += 1
        self.acted.add(seat)
        self.actor = None
        if len(self.folded) == len(self.stacks) - 1:
            return
        for step in range(1, 9):
            next_seat = (seat + step) % 8
            if (next_seat not in self.folded and self.paid[next_seat] < self.stacks[next_seat]
                    and (next_seat not in self.acted or self.paid[next_seat] != self.current)):
                self.actor = next_seat
                break


def sample(probs, u):
    check(all(isinstance(p, (float, int)) and math.isfinite(p) and p >= 0 for p in probs)
          and abs(sum(probs) - 1) < 1e-5, "invalid policy distribution")
    weights = [struct.unpack("f", struct.pack("f", p))[0] for p in probs]
    target = u * sum(weights)
    for i, weight in enumerate(weights):
        target -= weight
        if target < 0:
            return i
    return len(weights) - 1


def verify_fork(fork, group, hero, field, cluster, seed, config):
    state = Preflop(config)
    ordinal = 0
    prior = iter(fork["prior_hero"])
    for step, entry in enumerate(fork["history"]):
        if state.actor == hero:
            prior_pick = next(prior, None)
            check(prior_pick is not None and prior_pick["step"] == step, "missing earlier Hero comparison")
            u = action_draw(seed, cluster, field, hero, ordinal)
            check(prior_pick["u"] == u, "earlier choices received different random draw")
            for arm in ("early", "late"):
                probs = prior_pick[arm + "_probs"]
                check(len(probs) == len(state.menu()) and sample(probs, u) == prior_pick[arm + "_index"]
                      == entry["index"], "earlier Hero choices already diverged")
            ordinal += 1
        state.advance(entry)
    check(next(prior, None) is None, "extra earlier comparisons")
    menu = state.menu() if state.actor is not None else []
    check(state.actor == hero and fork["position"] == POSITIONS[hero], "wrong Hero rotation or position")
    check(group == state.group(), "incorrect voluntary open/limp/raise classification")
    check(fork["menu"] == menu, "fork menu differs from independent action abstraction")
    minimum, maximum = state.bounds()
    expected = dict(to_call_ticks=state.current-state.paid[hero], pot_ticks=sum(state.paid),
                    current_bet_ticks=state.current, forced_straddle_ticks=2*state.bb,
                    stack_ticks=state.stacks[hero]-state.paid[hero], hero_contributed_ticks=state.paid[hero],
                    min_raise_to_ticks=minimum, max_raise_to_ticks=maximum)
    for key, value in expected.items():
        check(fork[key] == value, f"incorrect public fork field {key}")
    first, second, bucket = deal_classes(seed, cluster)[hero]
    info = scramble(state.hist ^ (((bucket + 1) * GOLDEN) & MASK)) | 1
    check(fork["hero_hole"] == [first, second], "incorrect Hero private observation")
    check(fork["preflop_bucket"] == bucket and fork["hist_key"] == state.hist and fork["infoset_key"] == info,
          "deal bucket, public history or infoset key differs")
    u = action_draw(seed, cluster, field, hero, ordinal)
    check(fork["u"] == u, "incorrect shared action draw")
    for arm in ("early", "late"):
        probs = fork[arm + "_probs"]
        check(len(probs) == len(menu), "policy/menu action count mismatch")
        index = sample(probs, u)
        check(fork[arm + "_index"] == index and fork[arm + "_action"] == menu[index],
              f"{arm} probability sampling or amount differs")
        action = menu[index]
        if action == "call":
            paid = min(expected["stack_ticks"], expected["to_call_ticks"])
        elif action.startswith("raise_to_"):
            paid = int(action.removeprefix("raise_to_")) - state.paid[hero]
        else:
            paid = 0
        check(fork[arm + "_paid_ticks"] == paid, "wrong branch contribution")
    check(fork["early_index"] != fork["late_index"], "recorded fork did not change action")


def expected_files(f):
    files = {}
    for arm in ("early", "late"):
        model = f["models"][arm]
        path = model["manifest"]
        check(sha(path) == model["sha256"], "frozen model manifest changed")
        files[path] = model["sha256"]
        manifest = read(path)
        check(manifest["game"] == f["config"]["game"] and manifest["sizing"] == f["config"]["sizing"],
              "frozen checkpoint rules or action menu differ")
        raw = manifest["raw_proofs"][str(manifest["completed_boundary"])]
        files[raw["path"]] = raw["sha256"]
        post = model["postflop_average"]
        files[post["path"]] = post["sha256"]
        sidecar = post["path"] + ".meta.json"
        metadata = read(sidecar)
        check(metadata["iteration"] == model["stage"] and metadata["checkpoint_sha256"] == raw["sha256"]
              and metadata["model_sha256"] == post["sha256"], "average sidecar binding differs")
        files[sidecar] = sha(sidecar)
        history = model["preflop_history"]
        files[history["path"]] = history["sha256"]
        if history["format"] == "zoom8-segmented-temporal-f32-v1":
            check(sha(history["path"]) == history["sha256"], "temporal archive index changed")
            for part in read(history["path"])["chunks"]:
                files[part["path"]] = part["sha256"]
        for name, digest in manifest["bucket_sha256"].items():
            path_in_table = str(Path(f["buckets"]) / name)
            check(files.setdefault(path_in_table, digest) == digest, "model bucket tables differ")
    return files


def previous_outcomes(f):
    ref = f["previous_data"]["late"]
    check(sha(ref["file"]) == ref["sha256"], "prior independent late-arm file changed")
    table = {}
    with Path(ref["file"]).open("rb") as stream:
        for line in stream:
            r = json.loads(line)
            if r["type"] == "cluster":
                key = (f["fields"].index(r["field"]), r["cluster"])
                check(key not in table and r["complete_hands"] == 8
                      and r["illegal_count"] == r["conservation_failures"] == 0, "invalid reference cluster")
                table[key] = (r["returns_ticks"], r["rake_ticks"])
    check(len(table) == len(f["fields"]) * f["clusters"], "incomplete reference")
    return table


def selection_lock(path, freeze_sha, groups):
    lock = read(path)
    check(lock["freeze_sha256"] == freeze_sha and lock["selected"] in groups, "invalid discovery selection")
    files = {"discovery_raw_sha256": path.parent / "discovery.jsonl",
             "discovery_verified_sha256": path.parent.parent / "discovery.verified.json",
             "discovery_result_sha256": path.parent.parent / "discovery.result.json"}
    for key, locked_path in files.items():
        check(sha(locked_path) == lock[key], f"changed discovery lock {key}")
    result = read(files["discovery_result_sha256"])
    check(result["selected_for_confirmation"] == lock["selected"] and result["freeze_sha256"] == freeze_sha,
          "confirmation choice differs from frozen discovery result")
    return lock["selected"]


def verify(freeze_path, raw, phase, selection=None, integrity=None):
    f = read(freeze_path)
    freeze_sha = sha(freeze_path)
    discovery = phase == "discovery"
    previous = previous_outcomes(f) if discovery else {}
    check(discovery == (selection is None), "supply a selection lock only for confirmation")
    selected = None if discovery else selection_lock(selection, freeze_sha, f["groups"])
    plan = f if discovery else f["confirmation"]
    n, seed = plan["clusters"], plan["deck_seed"]
    fields = f["fields"]
    seen = set()
    counts = Counter()
    applied = hands = 0
    protocol = summary = None
    config = f["config"]
    stacks = config["game"]["stacks"]
    max_rake = config["game"]["bb"] * config["game"]["cap_bb"]
    required = expected_files(f)
    with raw.open("rb") as stream:
        for line in stream:
            r = json.loads(line)
            tag = r.get("type")
            if protocol is None:
                check(tag == "protocol", "missing initial protocol")
                protocol = r
                check(r["deck_seed"] == seed and r["clusters"] == n and r["selected_group"] == selected,
                      "wrong deck, cluster count or group")
                check(r["version"] == "zoom8-preflop-divergence-v1" and r["phase"] == phase
                      and r["fields"] == fields and r["hero_rotations"] == 8
                      and r["game"] == config["game"] and r["sizing"] == config["sizing"],
                      "wrong experiment version, phase, rotations, field order, rules or menu")
                check(all(r[arm + "_manifest"] == f["models"][arm]["manifest"] for arm in ("early","late")),
                      "wrong model bindings")
                check(r["consumed_sha256"] == required, "model inputs differ")
                continue
            check(summary is None, "data after summary")
            if tag == "summary":
                summary = r
                continue
            check(tag == "cluster", "unknown raw packet")
            field, cluster = r["field"], r["cluster"]
            key = (field, cluster)
            check(type(field) is int and type(cluster) is int and 0 <= field < len(fields)
                  and 0 <= cluster < n and key not in seen, "invalid or duplicate field/cluster")
            seen.add(key)
            rotations = r["hands"]
            check(len(rotations) == 8 and {h["hero"] for h in rotations} == set(range(8)), "incomplete rotation")
            for hand in rotations:
                hero = hand["hero"]
                late, old = hand["late_ticks"], hand["early_ticks"]
                late_rake, old_rake = hand["late_rake_ticks"], hand["early_rake_ticks"]
                check(type(hero) is int and all(type(x) is int for x in (late, old, late_rake, old_rake)),
                      "non-integer seat, return or rake")
                check(all(-stacks[hero] <= v <= sum(stacks) - stacks[hero] for v in (late, old))
                      and all(0 <= v <= max_rake for v in (late_rake, old_rake)), "return/rake bounds exceeded")
                if discovery:
                    prior_late, prior_rake = previous[key]
                    check((late, late_rake) == (prior_late[hero], prior_rake[hero]),
                          f"late baseline differs at field={field} cluster={cluster} hero={hero}")
                group = hand["group"]
                fork = hand["divergence"]
                check((fork is None) == (group is None), "group without fork or fork without group")
                active = group is not None and (discovery or group == selected)
                check(hand["applied"] is active, "conditional old-action switch applied outside its scope")
                if not active:
                    check((late, late_rake) == (old, old_rake), "unmodified lanes have different outcomes")
                if fork is not None:
                    check(group in f["groups"], "unknown betting class")
                    try:
                        verify_fork(fork, group, hero, field, cluster, seed, config)
                    except (ValueError, KeyError) as exc:
                        raise ValueError(f"field={field} cluster={cluster} hero={hero}: {exc}") from exc
                    if fork["late_action"] == "fold":
                        check(late == -fork["hero_contributed_ticks"], "fold did not realize sunk commitment")
                    if active and fork["early_action"] == "fold":
                        check(old == -fork["hero_contributed_ticks"], "counterfactual fold returned wrong net")
                    counts[group] += 1
                applied += active
                hands += 1
    check(len(seen) == n * len(fields) and hands == n * len(fields) * 8, "incomplete paired experiment")
    check(summary is not None and summary["clusters"] == n and summary["fields"] == len(fields)
          and summary["hands"] == hands and summary["divergences"] == sum(counts.values())
          and summary["applied"] == applied, "invalid native totals")
    check(summary["illegal_count"] == summary["conservation_failures"] == 0, "invalid native settlement")
    if not discovery:
        check(integrity is not None, "verification requires final native integrity receipt")
    if integrity is not None:
        final = read(integrity)
        check(final["unchanged_after_evaluation"] is True
              and final["consumed_sha256"] == protocol["consumed_sha256"], "changed model inputs")
    return dict(phase=phase, raw_sha256=sha(raw), freeze_sha256=freeze_sha,
                clusters=n, deck_seed=seed, full_hands=hands, selected_group=selected,
                groups={g: counts[g] for g in f["groups"]}, applied=applied, native_summary=summary,
                prior_net_and_rake_matches=hands if discovery else None,
                prior_late_sha256=f["previous_data"]["late"]["sha256"] if discovery else None,
                integrity_sha256=sha(integrity) if integrity is not None else None,
                selection_sha256=sha(selection) if selection is not None else None,
                fork_checks="public prefix, turn, amounts, legal menu, prior Hero picks, deck bucket, keys, shared draw and sampled actions",
                scope="one preflop sampled action changed under late continuation; paired synthetic opponents, one model seed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "raw", "receipt"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--phase", required=True, choices=("discovery", "confirmation"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--integrity", type=Path)
    args = parser.parse_args()
    result = verify(args.freeze, args.raw, args.phase, args.selection, args.integrity)
    publish(args.receipt, result)
    print(f"Verified {result['full_hands']} hand rotations and {sum(result['groups'].values())} fork traces.", flush=True)
