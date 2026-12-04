"""Read-only independent replay of the first 32 complete deal clusters in all three arms."""
import argparse
from collections import Counter,defaultdict
import json
import sys
from design import DATA, EXP, SEEDS, old

sys.path.insert(0,str(EXP/"zoom8-mixed-local-migration-v1"))
import judge_verify as verifier
import reference as ref


def lines(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def replay(phase,stage):
    schedule=old.read(DATA/f"{phase}.json")
    sizing=old.read(EXP/"generated/mixed-v3-desktop-16m-review-v1/selfmatch/late-11.json")["sizing"]
    counts=Counter()
    for seed in SEEDS:
        root=DATA/stage/f"seed-{seed}"
        observations=defaultdict(list)
        for d in lines(root/"decisions.jsonl"):
            if d["cluster"]>=32:
                break
            observations[d["cluster"],d["source"],d["hero"],d["arm"]].append(d)
        for hand in lines(root/"hands.jsonl"):
            i,hero=hand["cluster"],hand["hero"]
            if i>=32:
                break
            deck=ref.deck(schedule["deck_seed"],i)
            for arm in ("a","b","c"):
                st=ref.state_ref.State(deck,7,schedule["stacks"][i])
                nodes=observations.pop((i,hand["source"],hero,arm),[])
                path=hand[f"audit_{arm}_path"]
                queries=0
                last_street=0
                for t,index in enumerate(path):
                    old.check(not st.terminal,"action after terminal")
                    options=ref.menu(st,sizing)
                    old.check(0<=index<len(options),"illegal recorded action")
                    last_street=st.street
                    if (st.actor==hero and len(options)>1 and len(st.live)==2 and all(st.stacks[s]>0 for s in st.live)
                        and ((arm=="c" and st.street==2) or (arm!="a" and st.street==3))):
                        d=nodes[queries]
                        queries+=1
                        street="turn" if st.street==2 else "river"
                        expected_menu=[{"RaiseTo":a["to"]} if a["kind"]=="raise" else
                                       ("Fold" if a["kind"]=="fold" else "CheckCall") for a in options]
                        old.check(d["street"]==street and d["chosen"]==index and d["public_path"]==path[:t]
                                  and d["hole"]==list(st.holes[hero]) and d["board"]==list(st.board)
                                  and d["menu"]==expected_menu
                                  and d["key"]==verifier.price_key(st,options,sizing,"zoom8-mixed-depth-v3"),
                                  "public search query or selected action differs")
                        counts[f"{arm}_{street}_search_nodes"]+=1
                    st.apply(options[index])
                    counts["legal_actions"]+=1
                old.check(st.terminal and queries==len(nodes),"terminal or search count disagreement")
                paid=ref.math_ref.settle(st.total,st.folded,st.holes,deck[16:21],7,500,2000,False,
                                         len(st.live)>1 or last_street>0)
                old.check(paid["utilities"][hero]==hand[f"{arm}_ticks"] and paid["rake"]==hand[f"{arm}_rake_ticks"],
                          "independent payoff or rake mismatch")
                counts["completed_arms"]+=1
                counts["with_uncalled_return"]+=int(any(paid["refunds"]))
                counts["with_split_pot"]+=int(any(len(p["winners"])>1 for p in paid["pots"]))
        old.check(not observations,"search logs without matching complete hand")
    old.check(counts["completed_arms"]==min(32,len(schedule["stacks"]))*72*3,"incomplete audit")
    old.publish(DATA/f"{phase}-replay.json",dict(counts))
    print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","confirm"))
    p.add_argument("stage")
    a=p.parse_args()
    replay(a.phase,a.stage)
