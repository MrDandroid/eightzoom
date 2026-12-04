"""Independent actions, terminal pot settlement, eligibility and frozen-river checks on a fixed schedule prefix."""
import argparse
from collections import Counter, defaultdict
import json
import sys
from schedule import DATA, EXP, SPECS, old

sys.path.insert(0,str(EXP / "zoom8-mixed-local-migration-v1"))
import judge_verify as verifier
import reference as ref

FIELDS = ("rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag")


def check_node(d, path, i, st, options, sizing):
    hero = st.actor
    old.check(d["chosen"] == i and d["public_path"] == path and d["board"] == list(st.board)
              and d["hole"] == list(st.holes[hero]), "search input or played action mismatch")
    old.check(d["key"] == verifier.price_key(st,options,sizing,"zoom8-mixed-depth-v3"), "public V3 key mismatch")
    expected = [{"RaiseTo":a["to"]} if a["kind"] == "raise" else
                ("Fold" if a["kind"] == "fold" else "CheckCall") for a in options]
    old.check(d["menu"] == expected, "legal action or amount mismatch")


def hand(row, arm, schedule, sizing, turns, counts):
    cluster, hero = row["cluster"], row["hero"]
    seed = schedule["deck_seed"]
    field = FIELDS.index(row["source"])
    deck = ref.deck(seed,cluster)
    st = ref.state_ref.State(deck,7,schedule["stacks"][cluster])
    path = row[f"audit_{arm}_path"]
    rivers = row[f"audit_{arm}_river"]
    ordinals = Counter()
    nt, nr = 0, 0
    for t, i in enumerate(path):
        old.check(not st.terminal, "action after settlement")
        actor, street = st.actor, st.street
        options = ref.menu(st,sizing)
        old.check(0 <= i < len(options), "illegal action index")
        coin = ref.draw(seed,cluster,field,hero,actor,street,ordinals[actor,street])
        ordinals[actor,street] += 1
        if actor != hero:
            old.check(i == ref.opponent(field,st,options,coin), "frozen opposing action mismatch")
        elif len(options)>1 and len(st.live)==2 and all(st.stacks[s]>0 for s in st.live):
            if street==2:
                if arm=="b":
                    d = turns[nt]
                    check_node(d,path[:t],i,st,options,sizing)
                    old.check(d["ordinal"] == nt+1 and d["pot_ticks"] == sum(st.total)
                              and d["call_ticks"] == st.to_call(), "turn observation mismatch")
                    counts["turn_nodes"] += 1
                nt += 1
            elif street==3:
                check_node(rivers[nr],path[:t],i,st,options,sizing)
                nr += 1
                counts[f"{arm}_river_nodes"] += 1
        st.apply(options[i])
        counts["actions_checked"] += 1
    old.check(st.terminal and nt==row[f"{arm}_count"] and nr==row[f"{arm}_river_count"]==len(rivers),
              "eligibility or terminal state mismatch")
    if arm == "b":
        old.check(nt == len(turns), "missing or extra search log")
    terminal = ref.math_ref.settle(st.total,st.folded,st.holes,deck[16:21],7,500,2000,False,True)
    old.check(terminal["utilities"][hero]==row[f"{arm}_ticks"] and terminal["rake"]==row[f"{arm}_rake_ticks"],
              "independent after-rake utility mismatch")
    counts["settlements_checked"] += 1
    counts["with_uncalled_return"] += int(any(terminal["refunds"]))
    counts["with_tied_pot"] += int(any(len(p["winners"])>1 for p in terminal["pots"]))


def run(phase,stage):
    schedule = old.read(DATA / f"{phase}.json")
    sizing = old.read(SPECS/"late-11.json")["sizing"]
    counts = Counter()
    for s in (11,22,33):
        root = DATA / stage / f"seed-{s}"
        turns = defaultdict(list)
        with (root/"decisions.jsonl").open("rb") as f:
            for line in f:
                d = json.loads(line)
                if d["cluster"]<128:
                    turns[d["cluster"],d["source"],d["hero"]].append(d)
        with (root/"hands.jsonl").open("rb") as f:
            for line in f:
                row = json.loads(line)
                if row["cluster"] >=128:
                    break
                if row["triggered"]:
                    nodes = turns.pop((row["cluster"],row["source"],row["hero"]))
                    path = nodes[0]["public_path"]
                    old.check(row["audit_a_path"][:len(path)] == row["audit_b_path"][:len(path)] == path,
                              "arms differ before eligibility")
                    for arm in ("a","b"):
                        hand(row,arm,schedule,sizing,nodes,counts)
                    counts["triggered_pairs"] += 1
        old.check(not turns,"extra decision histories")
    old.check(counts["turn_nodes"]>0 and counts["a_river_nodes"]>0 and counts["b_river_nodes"]>0, "empty search audit")
    old.publish(DATA / f"{phase}-replay.json", dict(counts))
    print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","confirm"))
    p.add_argument("stage")
    a=p.parse_args()
    run(a.phase,a.stage)
