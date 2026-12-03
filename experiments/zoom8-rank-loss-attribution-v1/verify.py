"""Check saved-model identity, every baseline hand, fork legality and independent terminal payoffs."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path

from protocol import publish, read, sha

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


previous = module("rank_payoff_check", HERE.parent / "zoom8-multiseed-payoff-v1/verify.py")
public = module("rank_public_check", HERE.parent / "zoom8-preflop-divergence-v1/verify.py")
math_ref = module("rank_terminal_oracle", HERE.parents[1] / "verification/action_oracle/math_ref.py")
public_state = module("rank_betting_oracle", HERE.parents[1] / "verification/action_oracle/state_ref.py")
check = previous.check
streets = range(4)
SEALED = "d1a12cf759313f021c887e32993858c9e356ba8e2173d0b40814b8b7e78dd1c9"


@lru_cache(maxsize=64)
def draw_deck(seed, cluster):
    deck = list(range(52))
    start = public.mix(seed ^ public.mix(cluster))
    a, b, c, d = (public.mix(start+i*public.GOLDEN) for i in range(4))
    for end in range(51, 0, -1):
        raw = (public.rotate((a+d) & public.MASK, 23)+a) & public.MASK
        pick = ((raw >> 32)*(end+1)) >> 32
        deck[end], deck[pick] = deck[pick], deck[end]
        c, d = c ^ a, d ^ b
        a, b, c, d = a ^ d, b ^ c, c ^ ((b << 17) & public.MASK), public.rotate(d, 45)
    return tuple(deck)


def legal_menu(state, sizing, bb):
    menu = [{"kind":"fold"}] if state.to_call() else []
    menu.append({"kind":"call"})
    bounds = state.bounds()
    if bounds is None or state.raises >= sizing["max_raises"][state.street]:
        return menu
    low,high = bounds
    pot_after_call = sum(state.total)+min(state.to_call(),state.stacks[state.actor])
    sizes = ([bb*units for units in sizing["preflop_open_bb"]] if state.street == 0 and state.raises == 0
             else [state.bet+pot_after_call*num//den for num,den in sizing["fractions"]])
    for amount in sorted({min(high,max(low,x)) for x in [*sizes,high]}):
        menu.append({"kind":"raise","to":amount})
    return menu


def opponent_index(state, menu):
    a,b = state.holes[state.actor]
    if state.street:
        category = math_ref.rank_cards([a,b,*state.board])[0]
        strength = (0.18,0.43,0.62,0.76,0.85,0.90,0.96,0.99,1.)[category]
    else:
        lo,hi = sorted((a//4,b//4))
        strength = (0.48+hi/24 if lo == hi else
                    min(.95,.10+hi/36+lo/60+.08*(a%4 == b%4)+.07*(hi-lo <= 2)))
    price = state.to_call() / max(1,sum(state.total)+state.to_call())
    if state.to_call() and strength < .30+price*.60+max(0,len(state.live)-2)*.018:
        return 0
    return next((i for i,act in enumerate(menu) if strength>.78 and act["kind"]=="raise"),
                next(i for i,act in enumerate(menu) if act["kind"]=="call"))


def independent_path(row,hero,game,deck,sizing):
    state = public_state.State(deck,7,game["stacks"])
    hero_steps = []
    history = public.ROOT_HISTORY
    for ordinal,index in enumerate(row["audit_path"]):
        check(not state.terminal, "public path contains an action after terminal")
        menu = legal_menu(state,sizing,game["bb"])
        check(type(index) is int and 0 <= index < len(menu), "out-of-menu action in path")
        if state.actor != hero:
            check(index == opponent_index(state,menu), "opponent action differs from independently evaluated rank/price")
        else:
            before = state.total[hero]
            hero_steps.append((ordinal,state.street,state.to_call(),sum(state.total),state.stacks[hero],
                               index,menu,before,history))
        last_street = state.street
        history = ((public.rotate(history,23) ^ (index+1))*public.GOLDEN) & public.MASK
        history ^= history >> 29
        state.apply(menu[index])
    check(state.terminal and state.total == row["audit_committed"] and state.folded == row["audit_folded"]
          and last_street == row["last_street"] and len(state.board) == row["audit_board_count"],
          "independent public betting replay differs")
    return hero_steps


def independent_terminal(row, hero, game, deck, baseline):
    committed = row["audit_committed"]
    folded = row["audit_folded"]
    check(len(committed) == len(folded) == len(game["stacks"]) == 8
          and all(type(x) is bool for x in folded)
          and all(type(x) is int and 0 <= x <= cap for x, cap in zip(committed, game["stacks"])),
          "bad independent terminal arrays")
    check(8-sum(folded) == row["live"], "live seat count differs")
    flop_seen = row["audit_board_count"] >= 3
    check(flop_seen == (row["live"] > 1 or row["last_street"] > 0), "inconsistent dealt-board count")
    outcome = math_ref.settle(committed, folded, [deck[i:i+2] for i in range(0,16,2)],
                              deck[16:21], 7, game["rake_bps"], game["cap_bb"]*game["bb"],
                              game["rake_preflop"], flop_seen)
    check((outcome["utilities"][hero], outcome["rake"]) == (row["net"], row["rake"]),
          "independent net or rake disagrees")
    if baseline:
        check((committed[hero],outcome["refunds"][hero],outcome["payouts"][hero],folded[hero]) ==
              (row["committed"],row["refund"],row["pot_award"],row["fold_street"] is not None),
              "independent refund, winnings or commitment disagrees")
    else:
        check(folded[hero] == row["hero_folded"], "fork hero_folded disagrees")


def validate_branch(branch, expected_action, event, invested, game, hero, minimum_loss, deck,
                    sizing, baseline_path, fork_step, eligible_indices):
    action = branch["action"]
    paid = branch["paid"]
    price, stack = event["price"], event["stack"]
    check(action == expected_action, "incorrect counterfactual action")
    if action == "call":
        check(price > 0 and paid == min(price,stack), "incorrect call fork")
    elif action in ("check","fold"):
        check(paid == 0 and (action == "check") == (price == 0), "incorrect passive fork")
    else:
        check(price < paid < stack, "expected a non-all-in raise fork")
    check(minimum_loss <= branch["net"] <= sum(game["stacks"])-game["stacks"][hero]
          and 0 <= branch["rake"] <= game["cap_bb"]*game["bb"] and 1 <= branch["live"] <= 8,
          "invalid fork payoff, rake or surviving seats")
    if action == "fold":
        check(branch["net"] == -invested and branch["hero_folded"], "fork fold payoff differs from sunk chips")
    if deck is not None:
        altered = branch["audit_path"]
        check(baseline_path[:fork_step] == altered[:fork_step] and len(altered) > fork_step
              and branch["index"] == altered[fork_step] and altered[fork_step] in eligible_indices
              and altered[fork_step] != baseline_path[fork_step],
              "fork prefix or intervention differs")
        independent_path(branch,hero,game,deck,sizing)
        independent_terminal(branch,hero,game,deck,False)


def validate_hand(h, game, hero, deck, tally, sizing, draw_key=None):
    seat_stack = game["stacks"][hero]
    forced = (game["sb"],game["bb"],2*game["bb"],0,0,0,0,0)[hero]
    check(h["hero"] == hero and h["forced"] == forced, "seat or forced commitment changed")
    net, committed = h["net"], h["committed"]
    check(0 <= committed <= seat_stack and 0 <= h["refund"] <= committed and h["pot_award"] >= 0
          and net == h["award"]-committed and h["award"] == h["refund"]+h["pot_award"]
          and 0 <= h["rake"] <= game["bb"]*game["cap_bb"], "terminal ledger does not balance")
    full_path = h.get("audit_path")
    hero_steps = []
    if deck is not None:
        check(tuple(h["audit_deck"]) == deck, "saved deal differs from independently shuffled cards")
        hero_steps = independent_path(h,hero,game,deck,sizing)
        check(len(hero_steps) == len(h["events"]), "native Hero decision count differs from independent path")
        independent_terminal(h,hero,game,deck,True)
        tally["oracle_baselines"] += 1
    invested = forced
    on_street = forced
    last = None
    folded = None
    alternatives = set()
    sized = set()
    potential = [False]*3
    street_ordinal = [0]*4
    for order,event in enumerate(h["events"]):
        street,action,paid,stack = event["street"],event["family"],event["paid"],event["stack"]
        price,source = event["price"],event["source"]
        check(street in streets and (last is None or street >= last) and folded is None
              and stack == seat_stack-invested and stack > 0 and price >= 0 and event["pot"] >= invested
              and source in ("matched","missing_uniform","empty_uniform"), "invalid decision state")
        if street != (last if last is not None else 0):
            on_street = 0
        if action in ("fold","check"):
            check(paid == 0 and (action == "fold") == (price > 0), "invalid check or fold")
            if action == "fold":
                folded = street
        elif action == "call":
            check(price > 0 and paid == min(price,stack), "incorrect call amount")
        else:
            check(action in ("raise","allin_raise") and price < paid <= stack
                  and (action == "allin_raise") == (paid == stack)
                  and event["raise_to"] == paid + on_street, "incorrect raise amount")
        family = "raise" if action == "allin_raise" else action
        step = None
        indices = []
        small_raise = []
        if deck is not None:
            step,ind_street,ind_price,ind_pot,ind_stack,index,menu,prior,history = hero_steps[order]
            check((street,price,event["pot"],stack,invested) == (ind_street,ind_price,ind_pot,ind_stack,prior),
                  "decision state differs from independent history")
            chosen = menu[index]
            predicted = "check" if chosen["kind"] == "call" and not price else chosen["kind"]
            check(family == predicted and event["raise_to"] == chosen.get("to"), "baseline action differs from path")
            raw_menu = [{"RaiseTo":a["to"]} if a["kind"] == "raise" else
                        ("CheckCall" if a["kind"] == "call" else "Fold") for a in menu]
            deck_seed,cluster = draw_key
            key = deck_seed ^ public.mix(cluster) ^ public.mix(100) ^ public.mix(hero+200) ^ public.mix(hero+300)
            key ^= public.mix(street+400) ^ public.mix(street_ordinal[street]+500)
            u = (public.mix(key) >> 11)/(1<<53)
            probs = event["probs"]
            check(event["step"] == step and event["hist_key"] == history and event["index"] == index
                  and event["menu"] == raw_menu and event["draw"] == u and len(probs) == len(menu)
                  and public.sample(probs,u) == index, "native history, menu, draw or policy sampling differs")
            if source != "matched":
                check(all(abs(p-1/len(menu))<1e-6 for p in probs), "unsupported row was not uniform")
            if not street:
                check(event["bucket"] == public.deal_classes(deck_seed,cluster)[hero][2], "incorrect preflop bucket")
            else:
                check(type(event["bucket"]) is int and 0 <= event["bucket"] < 200, "incorrect postflop bucket")
            street_ordinal[street] += 1
            small_raise = [i for i,a in enumerate(menu) if a["kind"] == "raise" and a["to"] < on_street+stack][:1]
            if family == "check":
                indices = small_raise
            else:
                alt_kind = "fold" if family == "call" else "call"
                indices = [i for i,a in enumerate(menu) if a["kind"]==alt_kind]
        if family != "raise":
            check(event["raise_to"] is None, "raise amount on passive action")
        if street:
            passive = "fold" if price else "check"
            potential[int(source == "matched")] |= action != passive
            potential[2] |= source != "matched" and action != ("call" if price else "check")
        tally[f"{street}/{source}"] += 1
        alt = event["alt"]
        key = street, family
        if alt is not None:
            check(key not in alternatives, "second intervention of same family and street")
            alternatives.add(key)
            expected = {"fold":"call","check":"raise","call":"fold","raise":"call" if price else "check"}[family]
            validate_branch(alt,expected,event,invested,game,hero,-seat_stack,deck,sizing,full_path,step,indices)
            tally["forks"] += 1
            tally["oracle_forks"] += int(deck is not None)
        elif family != "check" or small_raise:
            check(key in alternatives, "first eligible intervention omitted")
        if event["size_alt"] is not None:
            check(street not in sized and action == "allin_raise", "unexpected or duplicate all-in sizing fork")
            validate_branch(event["size_alt"],"raise",event,invested,game,hero,-seat_stack,deck,
                            sizing,full_path,step,small_raise)
            sized.add(street)
            tally["size_forks"] += 1
            tally["oracle_forks"] += int(deck is not None)
        elif deck is not None and action == "allin_raise" and small_raise:
            check(street in sized, "omitted first eligible all-in sizing test")
        tally[f"{street}/paid_ticks"] += paid
        invested += paid
        on_street += paid
        last = street
    check(invested == committed and h["fold_street"] == folded and h["last_hero_street"] == last
          and h["last_street"] in streets and (last is None or h["last_street"] >= last)
          and (folded is None or net == -invested), "decision path does not reconcile with terminal")
    for flag, result in zip(potential,h["fallback"],strict=True):
        check(-seat_stack <= result <= sum(game["stacks"])-seat_stack and (flag or result == net),
              "control payoff changed without an eligible decision")
    tally["hands"] += 1
    for key in ("forced","award","refund","pot_award","net","committed","rake"):
        tally[key+"_ticks"] += h[key]


def gold(model, freeze):
    path = Path(model["reference_file"])
    check(sha(path) == model["reference_sha256"], "historical reference hash differs")
    n = freeze["replay_clusters"]
    ref = [None]*n
    with path.open("rb") as stream:
        header = json.loads(next(stream))
        check(header["deck_seed"] == freeze["replay_deck_seed"] and header["clusters_per_field"] == n
              and header["arm"] == model["manifest"], "historical reference header disagrees")
        for line in stream:
            r = json.loads(line)
            if r["type"] == "cluster" and r["field"] == "rank_price_tree":
                c = r["cluster"]
                check(0 <= c < n and ref[c] is None and r["illegal_count"] == r["conservation_failures"] == 0
                      and r["complete_hands"] == 8, "invalid or duplicate reference")
                ref[c] = tuple(zip(r["returns_ticks"], r["rake_ticks"],strict=True))
    check(all(r and len(r) == 8 for r in ref), "incomplete historical reference")
    return ref


def verify_file(path, freeze, model, phase, inputs, ref):
    n = freeze[phase+"_clusters"]
    deck_seed = freeze[phase+"_deck_seed"]
    tally = Counter()
    seen = bytearray(n)
    finished = False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        first = next(stream)
        header = json.loads(first)
        digest.update(first)
        check(header["type"] == "protocol" and header["version"] == freeze["version"]
              and header["phase"] == phase and header["field_index"] == 0 and header["field_name"] == "rank_price_tree"
              and header["deck_seed"] == deck_seed
              and header["clusters"] == n and header["hero_rotations"] == 8 and header["arm"] == model["manifest"]
              and header["training_seed"] == model["seed"] and header["stage"] == model["stage"]
              and header["game"] == freeze["config"]["game"] and header["sizing"] == freeze["config"]["sizing"]
              and header["consumed_sha256"] == inputs, "runtime configuration or input changed")
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            check(not finished, "trailing data after native summary")
            if row["type"] == "summary":
                check(all(seen) and row["illegal_count"] == row["conservation_failures"] == 0
                      and row["hands"] == n*8 and row["clusters"] == n,
                      "missing clusters or invalid terminal")
                finished = True
                continue
            c = row["cluster"]
            check(row["type"] == "cluster" and row["field"] == 0 and 0 <= c < n and not seen[c]
                  and len(row["hands"]) == 8, "bad cluster or rotations")
            seen[c] = 1
            deck = draw_deck(deck_seed,c) if c < 32 else None
            for seat,hand in enumerate(row["hands"]):
                validate_hand(hand,freeze["config"]["game"],seat,deck,tally,freeze["config"]["sizing"],(deck_seed,c))
                if ref is not None:
                    check((hand["net"],hand["rake"]) == ref[c][seat],
                          f"historical parity failure at deal {c} seat {seat}")
                    tally["identical_archived_hand_payoffs"] += 1
    check(finished and tally["hands"] == 8*n, "incomplete native file")
    return dict(tally),digest.hexdigest()


def verify(freeze_path, directory):
    f = read(freeze_path)
    digest = sha(freeze_path)
    check(digest == SEALED and f["version"] == HERE.name and f["replay_deck_seed"] != f["fresh_deck_seed"]
          and [(m["seed"],m["stage"]) for m in f["models"]] ==
          [(s,t) for s in (11,22,33) for t in (500000,1000000)], "unexpected design")
    previous_freeze = read(HERE.parent/"zoom8-multiseed-payoff-v1/freeze.json")
    previous_receipt = read(HERE.parent/"zoom8-multiseed-payoff-v1/verified.json")
    check(previous_receipt["accepted"] and sha(HERE.parent/"zoom8-multiseed-payoff-v1/freeze.json") ==
          previous_receipt["freeze_sha256"] == previous.SEALED and
          f["replay_deck_seed"] == previous_freeze["deck_seed"] and f["replay_clusters"] == previous_freeze["clusters"],
          "previous validation or replay deck changed")
    raw, arms = {}, {}
    for m in f["models"]:
        label = f"seed-{m['seed']}-{m['stage']}"
        check(m["reference_sha256"] == previous_receipt["raw_sha256"][label+"/fresh.jsonl"], "reference is unsealed")
        inputs = previous.native_inputs(f,m)
        integrity = read(directory/label/"integrity.json")
        check(integrity["arm"] == m["manifest"] and integrity["unchanged_after_evaluation"] is True
              and integrity["consumed_sha256"] == inputs, "model input integrity changed")
        reference = gold(m,f)
        arms[label] = {}
        for phase in ("replay","fresh"):
            relative = label+"/"+phase+".jsonl"
            result, fingerprint = verify_file(directory/relative,f,m,phase,inputs,reference if phase=="replay" else None)
            raw[relative] = fingerprint
            arms[label][phase] = result
    return dict(accepted=True,freeze_sha256=digest,raw_sha256=raw,arms=arms,
                replay_clusters=f["replay_clusters"],fresh_clusters=f["fresh_clusters"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("freeze","directory","receipt"):
        parser.add_argument(item,type=Path)
    args = parser.parse_args()
    result = verify(args.freeze,args.directory)
    publish(args.receipt,result)
    print("Reconciled all archived rank/price hands and audited all fresh traces.",flush=True)
