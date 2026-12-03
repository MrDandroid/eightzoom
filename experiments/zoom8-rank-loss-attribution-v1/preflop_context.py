"""Descriptive partitions of the two already executed 1M preflop forks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from protocol import external, publish, read, sha

HERE = Path(__file__).resolve().parent
history = external(HERE.parent/"zoom8-preflop-divergence-v1/verify.py","preflop_context_history")
ARMS = ("preflop_allin_to_small_raise","preflop_call_to_fold")
GROUPS = ("forced_posts_only","limped_no_raise","facing_prior_raise","ambiguous")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def group(event, before, bb, forced_pot):
    current = event["price"]+before
    if current < 2*bb or event["pot"] < forced_pot:
        return "ambiguous"
    if current > 2*bb:
        return "facing_prior_raise" if event["price"] > 0 else "ambiguous"
    return "forced_posts_only" if event["pot"] == forced_pot else "limped_no_raise"


def audit_groups(hand, config):
    """Count actual prior calls and raises using an independently implemented betting engine."""
    state = history.Preflop(config)
    found = []
    for index in hand["audit_path"]:
        if state.actor is None:
            break
        actor = state.actor
        price = state.current-state.paid[actor]
        if actor == hand["hero"]:
            labels = dict(unopened="forced_posts_only",limped="limped_no_raise",
                          single_raise="facing_prior_raise",reraised="facing_prior_raise")
            label = labels[state.group()]
            if state.raises and price==0:
                label = "ambiguous"
            found.append((label, price, sum(state.paid), state.paid[actor]))
        action = state.menu()[index]
        state.advance(dict(seat=actor,to_call_ticks=price,index=index,action=action))
    return found


def compact(counter, bb, hands):
    events, delta = counter["events"],counter["delta"]
    return dict(events=events, delta_ticks=delta, contribution_bb100=100*delta/(bb*hands),
                delta_bb_per_trigger=delta/(bb*events) if events else None)


def phase(freeze, root, phase_name, official=None):
    cfg = freeze["config"]
    bb = cfg["game"]["bb"]
    forced_pot = cfg["game"]["sb"]+3*bb
    n = freeze[phase_name+"_clusters"]
    hands = 8*n*len(freeze["seeds"])
    groups = defaultdict(Counter)
    prices = defaultdict(Counter)
    sizes = defaultdict(Counter)
    totals = defaultdict(Counter)
    hashes = {}
    audited = Counter()
    for seed in freeze["seeds"]:
        relative = f"seed-{seed}-1000000/{phase_name}.jsonl"
        path = root/relative
        digest = hashlib.sha256()
        seen = set()
        finished = False
        with path.open("rb") as stream:
            header = next(stream)
            digest.update(header)
            head = json.loads(header)
            check((head["game"],head["training_seed"],head["stage"],head["deck_seed"],head["field_index"]) ==
                  (cfg["game"],seed,1000000,freeze[phase_name+"_deck_seed"],0),"wrong raw cohort")
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                check(not finished,"raw rows after terminal summary")
                if row["type"]=="summary":
                    check(row["clusters"]==n and row["hands"]==8*n and
                          row["illegal_count"]==row["conservation_failures"]==0,"bad native summary")
                    finished = True
                    continue
                deal = row["cluster"]
                check(row["type"]=="cluster" and 0<=deal<n and deal not in seen and
                      [h["hero"] for h in row["hands"]] == list(range(8)), "invalid rotations")
                seen.add(deal)
                for hand in row["hands"]:
                    before = hand["forced"]
                    events = [e for e in hand["events"] if e["street"]==0]
                    reference = audit_groups(hand,cfg) if deal<32 else None
                    if reference is not None:
                        check(len(reference)==len(events),"audit decision count differs")
                    for idx,e in enumerate(events):
                        label = group(e,before,bb,forced_pot)
                        check(before+e["stack"]==cfg["game"]["stacks"][hand["hero"]],"stack plus invested differs")
                        if reference is not None:
                            check((label,e["price"],e["pot"],before)==reference[idx],"preflop context differs from action path")
                            audited[label]+=1
                        alt = e["size_alt"] if e["family"]=="allin_raise" else e["alt"] if e["family"]=="call" else None
                        if alt is not None:
                            arm = ARMS[0] if e["family"]=="allin_raise" else ARMS[1]
                            check(alt["action"] == ("raise" if arm==ARMS[0] else "fold"),"wrong action fork")
                            delta = alt["net"]-hand["net"]
                            change = dict(events=1,delta=delta)
                            totals[arm].update(change)
                            groups[arm,label].update(change)
                            if label=="facing_prior_raise":
                                paid = e["price"]
                                band = "under_10BB" if paid<10*bb else "10_to_under_50BB" if paid<50*bb else "50BB_or_more"
                                prices[arm,band].update(change)
                            if arm==ARMS[0]:
                                to = alt["raise_to"]
                                check(to==before+alt["paid"] and to<40000,"invalid alternative raise target")
                                sizes[label,to].update(change)
                        before += e["paid"]
        check(finished and len(seen)==n,"raw file incomplete")
        hashes[relative] = digest.hexdigest()
    result = {}
    for arm in ARMS:
        bins = {label:compact(groups[arm,label],bb,hands) for label in GROUPS}
        all_events = compact(totals[arm],bb,hands)
        check(sum(v["delta_ticks"] for v in bins.values())==all_events["delta_ticks"] and
              sum(v["events"] for v in bins.values())==all_events["events"],"context sums differ")
        if official:
            main = official["phases"][phase_name]["stages"]["1000000"]["pooled"]["effects"][arm]
            check(main["changed_hands"]==all_events["events"] and
                  abs(main["bb100"]-all_events["contribution_bb100"])<1e-8,"disagrees with frozen effect")
        result[arm] = dict(all=all_events,by_prior_action=bins,
             price_to_continue_in_raised_pots={k:compact(v,bb,hands) for (a,k),v in sorted(prices.items()) if a==arm})
    # Show the most frequently substituted total raise amounts, with complete
    # totals retained even when a raised pot generates many distinct menu sizes.
    by_size = {}
    for label in GROUPS:
        rows = sorted(((to,v) for (l,to),v in sizes.items() if l==label),key=lambda pair:(-pair[1]["events"],pair[0]))
        check(sum(v["delta"] for _,v in rows)==groups[ARMS[0],label]["delta"] and
              sum(v["events"] for _,v in rows)==groups[ARMS[0],label]["events"],"size sums differ")
        by_size[label] = dict(distinct=len(rows),top=[dict(raise_to_bb=to/bb,**compact(v,bb,hands)) for to,v in rows[:8]])
    if official:
        check(all(official["raw_sha256"][k]==v for k,v in hashes.items()),"raw hashes differ from main score")
    return dict(hands=hands,clusters=n,arms=result,substitute_raise_to=by_size,
                action_path_context_crosschecks=dict(audited),raw_sha256=hashes)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze","rawdir","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--score",type=Path,help="cross-check against complete primary scorer")
    a = p.parse_args()
    f = read(a.freeze)
    primary = read(a.score) if a.score else None
    check(f["config"]["game"]["stacks"]==[40000]*8 and f["config"]["game"]["bb"]==200,"unexpected stack/BB profile")
    out = {k:phase(f,a.rawdir,k,primary) for k in ("replay","fresh")}
    publish(a.output,dict(phases=out,freeze_sha256=sha(a.freeze),score_sha256=sha(a.score) if a.score else None,
            method="Descriptive partitions of existing single-action forks, averaged across the same three fixed seeds and eight seats. Groups within one arm add to that arm. Facing a raise includes reraises. Price bands refer to the extra amount to continue. Raise-to sizes are total preflop commitments."))
