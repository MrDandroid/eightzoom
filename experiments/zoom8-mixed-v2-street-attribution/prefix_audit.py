"""Verify first preflop disagreement against both native endpoint traces and disk rows."""
from collections import Counter
from contextlib import ExitStack
import json
import sys

from protocol import BASE, V1, check, publish, read, sha

sys.path.append(str(V1))
import reference


def action(state, choice):
    actor = state.actor
    available, committed = state.stacks[actor], state.paid[actor]
    if choice["kind"] == "fold":
        return "fold", 0
    if choice["kind"] == "call":
        call = min(state.to_call(), available)
        if call == 0:
            return "check", call
        return ("allin_call" if call == available else "call"), call
    paid = choice["to"] - committed
    return ("shove" if paid == available else "raise"), paid


def first_change(early, late, stacks, hero, deal, sizing):
    state = reference.state_ref.State(deal, 7, stacks)
    lookups = [{w["step"]: w for w in h["hero"]} for h in (early, late)]
    posted = sum(state.total)
    for step, (idx1, idx2) in enumerate(zip(early["path"], late["path"])):
        if state.street != 0:
            break
        choices = reference.menu(state, sizing)
        if idx1 == idx2:
            state.apply(choices[idx1])
            continue
        check(state.actor == hero, "endpoint opponents changed before Hero's first move change")
        src1, src2 = (m[step]["source"] for m in lookups)
        before, paid1 = action(state, choices[idx1])
        after, paid2 = action(state, choices[idx2])
        both = {before, after}
        factor = (0 if both == {"shove", "raise"} else 1 if "shove" in both
                  else 2 if src1 == src2 == 0 else 3)
        context = ("facing_raise" if state.bet > 400 else
                   "limped" if sum(state.total) > posted else "unopened")
        return dict(factor=factor, context=context, **{"from": before, "to": after},
                    from_paid=paid1, to_paid=paid2, price=state.to_call(), pot=sum(state.total),
                    current_bet=state.bet, hero_stack=state.stacks[hero], initial_stack=stacks[hero],
                    early_source=src1, late_source=src2)
    check(state.street != 0 or state.terminal, "incomplete native preflop prefix")
    return None


def audit(base=BASE):
    freeze = read(base / "freeze.json")
    raw = base / "raw"
    counts = Counter()
    rows = {}
    for seed in freeze["seeds"]:
        models = [f"{stage}-{seed}" for stage in ("early", "late")]
        wanted = [{}, {}]
        with ExitStack() as stack:
            endpoints = [stack.enter_context((raw / "official" / (name + ".jsonl")).open("rb"))
                         for name in models]
            intervention = stack.enter_context((raw / f"seed-{seed}.jsonl").open("rb"))
            for file in [*endpoints, intervention]:
                check(json.loads(next(file))["type"] == "header", "native header absent")
            for cluster in range(16):
                deal = reference.deck(freeze["deck_seed"], cluster)
                for field in range(3):
                    pure = [json.loads(next(file)) for file in endpoints]
                    swaps = json.loads(next(intervention))
                    check(all((r["cluster"], r["field"]) == (cluster, field) for r in [*pure, swaps])
                          and all(tuple(r["deck"]) == deal and r["stacks"] == swaps["stacks"] for r in pure),
                          "paired public traces disagree")
                    for seat in range(8):
                        for k, r in enumerate(pure):
                            reference.trace(r["audit"][seat], freeze["deck_seed"], cluster, field, seat, models[k],
                                            swaps["stacks"], freeze["sizing"], r["net"][seat], r["rake"][seat],
                                            wanted[k], version="zoom8-mixed-depth-v2")
                        expected = first_change(pure[0]["audit"][seat], pure[1]["audit"][seat],
                                                swaps["stacks"], seat, deal, freeze["sizing"])
                        check(expected == swaps["first_context"][seat], "wrong first disagreement attribution")
                        counts["histories"] += 1
                        counts["first_disagreement" if expected else "no_preflop_disagreement"] += 1
                        if expected:
                            counts[expected["context"]] += 1
        for name, witnesses in zip(models, wanted, strict=True):
            rows[name] = reference.disk_witnesses(freeze["models"][name]["file"], witnesses)
    check(counts["histories"] == 1152 and counts["first_disagreement"] > 0, "incomplete audit sample")
    result = dict(freeze_sha256=sha(base / "freeze.json"), counts=dict(counts), verified_disk_rows=rows,
                  version="independent-first-preflop-disagreement-v1", complete_pure_paths_replayed=2304)
    publish(base / "prefix-audit.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(audit()))
