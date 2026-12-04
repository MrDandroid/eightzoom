"""Decode recorded turn actions, preserve the first divergence, and reconcile whole-hand gains."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OLD = EXP / "zoom8-mixed-v3-turn-search-10s-v1"
DATA = EXP / "generated" / OLD.name
OUT = EXP / "generated" / HERE.name
sys.path.insert(0,str(EXP / "zoom8-mixed-holdout-v1"))
import reference as ref

HAND_CLASSES = ("HIGH_CARD","ONE_PAIR","TWO_PAIR","TRIPS","STRAIGHT","FLUSH","FULL_HOUSE","QUADS","STRAIGHT_FLUSH")
BB = 200


def read(path):
    return json.loads(path.read_bytes())


def require(condition, why):
    if not condition:
        raise ValueError(why)


def rows(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def key(row):
    return tuple(row[k] for k in ("cluster","seed","source","hero"))


def reconstruct(d,schedule,sizing):
    """Independent archived integer betting engine. Hidden cards never enter the action features."""
    cluster, hero = d["cluster"],d["hero"]
    require(schedule["stacks"][cluster] == d["stacks"],"stack schedule mismatch")
    deck = ref.deck(schedule["deck_seed"],cluster)
    st = ref.state_ref.State(deck,7,d["stacks"])
    for index in d["public_path"]:
        options = ref.menu(st,sizing)
        require(not st.terminal and 0 <= index < len(options),"invalid public history")
        st.apply(options[index])
    require(st.street==2 and st.actor==hero and len(st.live)==2 and all(st.stacks[s]>0 for s in st.live),
            "ineligible turn")
    require(list(st.board)==d["board"] and st.holes[hero]==d["hole"] and sum(st.total)==d["pot_ticks"]
            and st.to_call()==d["call_ticks"],"visible observation mismatch")
    options = ref.menu(st,sizing)
    actual = [{"RaiseTo":m["to"]} if m["kind"]=="raise" else ("CheckCall" if m["kind"]=="call" else "Fold")
              for m in options]
    require(actual==d["menu"],"decoded menu differs from intervention")
    return st,options


def action(option,s):
    hero = s.actor
    opponent, = [p for p in s.live if p!=hero]
    price = min(s.to_call(),s.stacks[hero])
    kind = option["kind"]
    size, fraction, covers = None,None,False
    if kind == "raise":
        name = "RAISE" if s.to_call() else "BET"
        incremental = option["to"] - s.paid[hero]
        raise_increment = option["to"] - s.bet
        matched_pot = sum(s.total)+price
        fraction = raise_increment/matched_pot
        covers = option["to"] >= s.paid[opponent]+s.stacks[opponent]
        if incremental == s.stacks[hero]:
            size = "ALL_IN"
        elif raise_increment == matched_pot//2:
            size = "HALF_POT"
        elif raise_increment == matched_pot:
            size = "POT"
        else:
            size = "LEGAL_BOUND"
    elif kind=="call":
        name = "CALL" if price else "CHECK"
        incremental = price
    elif kind=="fold":
        name,incremental = "FOLD",0
    else:
        raise ValueError("unknown action")
    return dict(action=name,size=size,paid_bb=incremental/BB,all_in=incremental==s.stacks[hero],
                covers_opponent=covers,raise_fraction=fraction)


def describe(d,schedule,sizing):
    st,options = reconstruct(d,schedule,sizing)
    hero=d["hero"]
    opponent,=[p for p in st.live if p!=hero]
    direct, chosen = d["direct"], d["chosen"]
    require(direct!=chosen and d["status"]=="ROBUST_SWITCH","inconsistent switch")
    a,b = action(options[direct],st),action(options[chosen],st)
    gains = [q[chosen]-q[direct] for q in d["paired_ev_bb"]]
    ses = [e[chosen] for e in d["paired_se_bb"]]
    price,pot = st.to_call(),sum(st.total)
    require(min(g-3*e for g,e in zip(gains,ses)) >= max(.05,.01*pot/BB)-1.e-8,
            "switch failed registered margin")
    rank = ref.math_ref.rank_cards((*st.holes[hero],*st.board))
    result = {k:d[k] for k in ("seed","cluster","source","hero","ordinal","public_path","board","hole",
                               "key","bucket","ess","direct","chosen")}
    result.update(pot_bb=pot/BB,call_bb=price/BB,hero_behind_bb=st.stacks[hero]/BB,
                  opponent_behind_bb=st.stacks[opponent]/BB,
                  hand_class=HAND_CLASSES[rank[0]],min_model_gain_bb=min(gains),model_gain_bb=gains,
                  paired_se_bb=ses,direct_source=d["base_source"],opponent=opponent)
    result.update({"direct_"+k:v for k,v in a.items()})
    result.update({"search_"+k:v for k,v in b.items()})
    return result


def collect():
    official = read(OLD/"result.json")
    formal = read(DATA/"confirm-score.json")
    require(official["formal_score_sha256"]==hashlib.sha256((DATA/"confirm-score.json").read_bytes()).hexdigest(),
            "formal score changed")
    raw = DATA/"confirm-runs"
    for entry in formal["raw"]:
        with (raw/entry["path"]).open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==entry["sha256"],"recorded ledger changed")
    schedule = read(DATA/"confirm.json")
    sizing = read(EXP/"generated/mixed-v3-desktop-16m-review-v1/selfmatch/late-11.json")["sizing"]
    first,all_changes = [],[]
    counters = Counter()
    for s in (11,22,33):
        folder = raw/f"seed-{s}"
        observed = defaultdict(list)
        for d in rows(folder/"decisions.jsonl"):
            observed[key(d)].append(d)
        for h in rows(folder/"hands.jsonl"):
            records = sorted(observed.pop(key(h),[]),key=lambda v:v["ordinal"])
            require(len(records)==h["b_count"] and list(range(1,len(records)+1))==[r["ordinal"] for r in records],
                    "missing turn decision")
            changed = [r for r in records if r["chosen"]!=r["direct"]]
            counters["hands"] += 1
            counters["turn_decisions"] += len(records)
            counters["whole_delta_ticks"] += h["b_ticks"]-h["a_ticks"]
            if not changed:
                require(h["a_ticks"]==h["b_ticks"] and h["a_rake_ticks"]==h["b_rake_ticks"],"unexplained outcome change")
                continue
            for order,r in enumerate(changed):
                f = describe(r,schedule,sizing)
                f.update(is_first_divergence=order==0,changed_nodes_in_hand=len(changed))
                all_changes.append(f.copy())
                if order==0:
                    if "audit_a_path" in h:
                        p = r["public_path"]
                        t = len(p)
                        require(h["audit_a_path"][:t] == h["audit_b_path"][:t] == p
                                and h["audit_a_path"][t]==r["direct"] and h["audit_b_path"][t]==r["chosen"],
                                "factual A and B prefixes differ before first change")
                        counters["full_trace_first_divergences_checked"]+=1
                    f.update({k:h[k] for k in ("a_ticks","b_ticks","a_rake_ticks","b_rake_ticks",
                                                "a_river_count","b_river_count")})
                    first.append(f)
        require(not observed,"orphan decision")
    require(counters["hands"]==formal["whole_hand_pairs"] and len(first)==formal["decisions"]["changed_hands"]
            and len(all_changes)==formal["decisions"]["status"]["ROBUST_SWITCH"]
            and sum(f["b_ticks"]-f["a_ticks"] for f in first)==counters["whole_delta_ticks"],
            "switch ledger does not reconcile to formal result")
    return first,all_changes,counters


def main():
    parsed=argparse.ArgumentParser(description=__doc__)
    parsed.add_argument("--output",type=Path,default=OUT)
    dest=parsed.parse_args().output
    dest.mkdir(parents=True,exist_ok=True)
    first,changes,counts=collect()
    for name,data in (("first-divergence",first),("all-changes",changes)):
        with (dest/f"{name}.jsonl").open("w",encoding="utf8",newline="\n") as stream:
            for line in data:
                stream.write(json.dumps(line,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps(dict(**counts,first_divergences=len(first),all_changed_decisions=len(changes))))


if __name__=="__main__":
    main()
