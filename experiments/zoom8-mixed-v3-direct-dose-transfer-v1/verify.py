"""Replay locked pure early/late tables and compare the late arm to the archived native judge."""
import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import islice
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "generated" / HERE.name
MODELS = EXP / "generated/mixed-v3-desktop-16m-review-v1/selfmatch"
TRANSFER = EXP / "zoom8-mixed-v3-search-transfer-v1"
sys.path.insert(0, str(EXP / "zoom8-mixed-holdout-v1"))
import reference as ref
from protocol import GAME, SIZING, check, publish, read, sha

opponents = ref.external("frozen_python_transfer_opponents", TRANSFER / "verify_opponent_actions.py")
decoder = ref.external("frozen_plbp4_decoder", EXP / "zoom8-fixed200-100m-actions-v1/verify.py")
SEEDS = (11, 22, 33)
DOSES = {"early": 4_194_304, "late": 16_711_680}
SOURCES = ("sampled_equity_utility", "draw_potential_ladder", "initiative_pressure_mix")
AUDIT = 32
OPPONENT_AUDIT = 4
PRIOR_LOCK = "563a6e1f0d3fef451042612555198ebc5bcbbf7c4fdb842b697b486965283c8f"
BUCKET_HELPER = "f1bf51a272ea83a27d06f2b90d71a9df98c47a6546144563a84a0e3a83bf342a"


def buckets_for(deck_seed, count, spec):
    """Ask the archived card-only ISO indexer for offsets, then read the frozen bucket files."""
    directory = Path(spec["buckets"])
    check(all(sha(directory / name) == digest for name, digest in spec["bucket_hashes"].items()),
          "frozen canonical bucket table changed")
    helper = MODELS / "bucket-witness.exe"
    check(sha(helper) == BUCKET_HELPER, "independent canonical card indexer changed")
    buckets, cards = {}, set()
    for cluster in range(count):
        deck = ref.deck(deck_seed, cluster)
        for a, b, preflop in ref.public.deal_classes(deck_seed, cluster):
            buckets[a, b] = preflop
            cards.update((a, b, *deck[16:16 + size]) for size in (3, 4, 5))
    cards = sorted(cards)
    request = "".join(" ".join(map(str, hand)) + "\n" for hand in cards)
    run = subprocess.run([helper], input=request, capture_output=True, text=True, check=True)
    with ExitStack() as stack:
        tables = {size: stack.enter_context((directory / file).open("rb")) for size, file in
                  ((5, "flop.u16"), (6, "turn.u16"), (7, "river.u16"))}
        for hand, offset in zip(cards, run.stdout.splitlines(), strict=True):
            table = tables[len(hand)]
            table.seek(2 * int(offset))
            buckets[hand], = struct.unpack("<H", table.read(2))
    return buckets


def public_key(state, actions):
    key = ref.coarse_key(state, actions, SIZING)
    actor = state.actor
    to_call = min(state.stacks[actor], state.to_call())
    if state.street and to_call:
        ceiling = state.total[actor] + to_call
        eligible_after_call = to_call + sum(min(ceiling, total) for total in state.total)
        price_band = 20 * to_call // eligible_after_call
        key = ((key ^ price_band) * 0x100000001B3) & ref.public.MASK
    return key


def checked_model(seed, dose, spec, summary):
    model, cfg = Path(spec["file"]), Path(spec["config"])
    sidecar = Path(str(model) + ".export.json")
    side, config = read(sidecar), read(cfg)
    check(sha(sidecar) == spec["export_sidecar_sha256"] == summary[dose + "_export_sidecar_sha256"]
          and sha(cfg) == spec["config_sha256"] == side["config_sha256"]
          and sha(Path(side["source"]) / "complete.json") == spec["marker_sha256"]
          and side["mode"] == "average_or_uniform"
          and side["rules"] == spec["rules"] == config["format"] == "zoom8-mixed-depth-v3"
          and spec["seed"] == side["seed"] == config["seed"] == seed
          and spec["stage"] == side["iteration"] == DOSES[dose]
          and spec["game"] == config["game"] == GAME and spec["sizing"] == config["sizing"] == SIZING
          and spec["bucket_hashes"] == side["bucket_hashes"] == config["bucket_hashes"]
          and spec["sha256"] == side["policy_sha256"] == summary[dose + "_model_sha256"],
          f"wrong frozen {dose} export, model seed or game")
    # Policy checks SHA-256 before decoding its independent PLBP4 index and raw integer weights.
    return decoder.Policy({"model": str(model), "model_sha256": spec["sha256"]})


def opposing_choice(field, state, menu, ticket):
    actor = state.actor
    others = [seat for seat in state.live if seat != actor]
    first = (state.button + (1 if state.street else 4)) % 8
    behind = sum(state.stacks[s] > 0 and (s - first) % 8 > (actor - first) % 8 for s in others)
    effective = min(state.stacks[actor], max(0, max(state.paid[s] + state.stacks[s] for s in others)
                                               - state.paid[actor]))
    return opponents.decide(field, tuple(state.holes[actor]), tuple(state.board), behind, len(state.live),
                            state.raises, min(state.stacks[actor], state.to_call()), sum(state.total),
                            state.paid[actor], effective, menu, ticket)


def replay_arm(hand, dose, field, schedule, model, buckets, checks):
    cluster, hero = hand["cluster"], hand["hero"]
    deck_seed = schedule["deck_seed"]
    deck = ref.deck(deck_seed, cluster)
    state = ref.state_ref.State(deck, 7, schedule["stacks"][cluster])
    tickets, observations = Counter(), []
    support = [[0] * 3 for _ in range(4)]
    last_street = None
    for step, index in enumerate(hand["audit_" + dose + "_path"]):
        check(not state.terminal, "native action after terminal")
        actor, street = state.actor, state.street
        menu = ref.menu(state, SIZING)
        check(type(index) is int and 0 <= index < len(menu), "illegal native action")
        ticket = ref.draw(deck_seed, cluster, field, hero, actor, street, tickets[actor, street])
        tickets[actor, street] += 1
        if actor == hero:
            bucket = buckets[tuple(state.holes[hero]) + tuple(state.board)]
            key = public_key(state, menu)
            chosen, source = model.choose(key, bucket, len(menu), ticket)
            check(chosen == index, "native choice differs from direct average-or-uniform policy")
            support[street][source] += 1
            observations.append([step, key, bucket, source])
            checks["direct_policy_actions"] += 1
        elif cluster < OPPONENT_AUDIT:
            check(opposing_choice(field, state, menu, ticket) == index, "opponent decision mismatch")
            checks["opponent_actions_" + SOURCES[field]] += 1
        state.apply(menu[index])
        checks["legal_actions"] += 1
        last_street = street
    check(state.terminal and last_street is not None, "truncated hand")
    check(observations == hand["audit_" + dose + "_hero"] and support == hand[dose + "_support"],
          "native hero public/private keys, lookup sources or visit totals differ")
    paid = ref.math_ref.settle(state.total, state.folded, state.holes, deck[16:21], 7, 500, 2000,
                               False, len(state.live) > 1 or last_street > 0)
    check(sum(paid["utilities"]) + paid["rake"] == 0
          and paid["utilities"] == hand["audit_" + dose + "_net_all"] and paid["utilities"][hero] == hand[dose + "_ticks"]
          and paid["rake"] == hand[dose + "_rake_ticks"], "independent net or rake differs")
    checks["completed_" + dose + "_hands"] += 1
    checks["side_pot_hands"] += len(paid["pots"]) > 1
    checks["split_pot_hands"] += any(len(p["winners"]) > 1 for p in paid["pots"])
    checks["uncalled_return_hands"] += any(paid["refunds"])


def audit(phase):
    schedule_file = DATA / (phase + ".json")
    schedule = read(schedule_file)
    n, stage = len(schedule["stacks"]), DATA / (phase + "-runs")
    audit_n = min(AUDIT, n)
    old_lock = MODELS / "lock.json"
    check(sha(old_lock) == PRIOR_LOCK, "historical six-export identities changed")
    specs = read(old_lock)["specs"]
    archive = read(TRANSFER / "freeze.json")
    check(sha(TRANSFER / "verify_opponent_actions.py") == archive["source_sha256"]["verify_opponent_actions.py"]
          and opponents.SOURCES == SOURCES, "independent opposition reference changed")
    original = read(MODELS / "early-11.json")
    buckets = buckets_for(schedule["deck_seed"], audit_n, original)
    expected_exe = sha(DATA / "dose-judge.exe")
    schedule_hash = sha(schedule_file)
    protocol = read(HERE / "protocol.json")
    check(n == protocol["sample"][phase] and protocol["sample"]["audit_clusters"] == AUDIT
          and protocol["sample"]["opponent_replay_clusters"] == OPPONENT_AUDIT
          and protocol["iterations"] == DOSES and tuple(protocol["sources"]) == SOURCES
          and tuple(protocol["seeds"]) == SEEDS, "sampling or checkpoint registration differs")
    if phase == "confirm":
        binding = read(HERE / "freeze.json")["binding"]
        check(binding["schedules"][phase] == schedule_hash and binding["judge_sha256"] == expected_exe
              and binding["size"] == protocol["sample"]
              and all(sha(HERE / name) == fingerprint for name, fingerprint in binding["source_sha256"].items())
              and binding["opponent_sha256"] == sha(TRANSFER / "opponents.rs"),
              "formal receipt or frozen source changed")
    counts, seeds = Counter(), {}
    for seed in SEEDS:
        folder = stage / f"seed-{seed}"
        summary = read(folder / "summary.json")
        check(summary["seed"] == seed and summary["clusters"] == n and summary["hands"] == n * 24
              and summary["completed_arms"] == n * 48 and summary["audit_clusters"] == audit_n
              and summary["illegal"] == summary["settlement_errors"] == 0
              and summary["schedule_sha256"] == schedule_hash
              and summary["executable_sha256"] == expected_exe, "native run identity or completion differs")
        models = {}
        for dose in DOSES:
            name = f"{dose}-{seed}.json"
            check(sha(MODELS / name) == specs[name] == summary[dose + "_model_spec_sha256"],
                  f"changed original {name} spec")
            spec = read(MODELS / name)
            check(spec["buckets"] == original["buckets"] and spec["bucket_hashes"] == original["bucket_hashes"],
                  "different canonical card tables across models")
            models[dose] = checked_model(seed, dose, spec, summary)
        ledger = folder / "hands.jsonl"
        with ledger.open("rb") as stream:
            for cluster in range(audit_n):
                for field, source in enumerate(SOURCES):
                    for hero in range(8):
                        hand = json.loads(next(stream))
                        row_id = (seed, cluster, source, hero)
                        check(tuple(hand[k] for k in ("seed", "cluster", "source", "hero")) == row_id,
                              f"missing paired observation {row_id}")
                        for dose in DOSES:
                            try:
                                replay_arm(hand, dose, field, schedule, models[dose], buckets, counts)
                            except Exception as error:
                                raise ValueError(f"{row_id} {dose}: {error}") from error
        seeds[str(seed)] = dict(summary_sha256=sha(folder / "summary.json"), hands_sha256=sha(ledger),
                                models={dose: summary[dose + "_model_sha256"] for dose in DOSES})
    check(all(counts["completed_" + dose + "_hands"] == audit_n * 72 for dose in DOSES)
          and all(counts["opponent_actions_" + name] > 0 for name in SOURCES), "incomplete replay")
    report = dict(accepted=True, phase=phase, audit_clusters=audit_n,
                  opponent_audit_clusters=min(OPPONENT_AUDIT, n), checks=dict(counts), seeds=seeds,
                  schedule_sha256=schedule_hash, executable_sha256=expected_exe,
                  original_export_iterations=DOSES, rules="zoom8-mixed-depth-v3", mode="average_or_uniform",
                  model_lock_sha256=PRIOR_LOCK, independent_bucket_indexer_sha256=BUCKET_HELPER)
    publish(DATA / (phase + "-replay.json"), report)
    return report["checks"]


def golden():
    """Run the previously frozen three-arm binary on the same four development clusters."""
    prior_exe = EXP / "generated" / TRANSFER.name / "transfer-judge.exe"
    previous_hash = sha(prior_exe)
    check(previous_hash == read(TRANSFER / "freeze.json")["executable_sha256"], "archived judge changed")
    schedule = DATA / "dev.json"
    n = min(OPPONENT_AUDIT, len(read(schedule)["stacks"]))
    checked = 0
    with tempfile.TemporaryDirectory(prefix="zoom8-prior-judge-") as tmp:
        for seed in SEEDS:
            folder = Path(tmp) / f"seed-{seed}"
            subprocess.run([prior_exe, MODELS / f"late-{seed}.json", schedule, str(n), str(seed), "2", folder,
                            "transfer"], check=True, capture_output=True)
            prior = read(folder / "summary.json")
            current = DATA / "dev-runs" / f"seed-{seed}"
            summary = read(current / "summary.json")
            check(prior["executable_sha256"] == previous_hash and prior["schedule_sha256"] == sha(schedule)
                  == summary["schedule_sha256"] and prior["model_sha256"] == summary["late_model_sha256"]
                  and prior["model_spec_sha256"] == summary["late_model_spec_sha256"]
                  and prior["hands"] == n * 24 and prior["illegal"] == prior["settlement_errors"] == 0,
                  "wrong matched prior executable, development schedule or model")
            with (folder / "hands.jsonl").open("rb") as old, (current / "hands.jsonl").open("rb") as new:
                for a, b in zip(old, islice(new, n * 24), strict=True):
                    a, b = json.loads(a), json.loads(b)
                    check(all(a[k] == b[k] for k in ("cluster", "hero", "seed", "source"))
                          and all(a["a_" + k] == b["late_" + k] for k in ("ticks", "rake_ticks", "support"))
                          and a["audit_a_path"] == b["audit_late_path"], "archived direct arm differs")
                    checked += 1
    check(checked == n * 72, "incomplete archived direct control")
    report = dict(accepted=True, clusters=n, compared_complete_hands=checked, schedule_sha256=sha(schedule),
                  prior_executable_sha256=previous_hash, direct_executable_sha256=sha(DATA / "dose-judge.exe"))
    publish(DATA / "dev-golden.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("dev", "confirm", "golden"))
    args = p.parse_args()
    print(json.dumps(golden() if args.mode == "golden" else audit(args.mode)), flush=True)
