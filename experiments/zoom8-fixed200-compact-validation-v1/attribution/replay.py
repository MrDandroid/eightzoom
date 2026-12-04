"""Replay the first sixteen sealed rank clusters, including both counterfactuals."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import struct
import sys
from independent import LOCK, SEEDS, TRIAL, need, read, sha, write
from provenance import mix

ARCHIVE = TRIAL.parent / "zoom8-rank-loss-attribution-v1"
sys.path.insert(0,str(ARCHIVE))
spec = importlib.util.spec_from_file_location("fixed_rank_public_rules",ARCHIVE/"verify.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)


def f32(x):
    return struct.unpack("f",struct.pack("f",x))[0]


def replay(path,deck,game,sizing,cluster,seed,hero,witness,mode):
    state = rules.public_state.State(deck,7,game["stacks"])
    records = {w["step"]:w for w in witness}
    seen = [0]*4
    changes = 0
    for step,action in enumerate(path):
        need(not state.terminal,"spurious action after terminal")
        street = state.street
        menu = rules.legal_menu(state,sizing,200)
        if state.actor!=hero:
            want = rules.opponent_index(state,menu)
        else:
            trace = records.pop(step)
            key = seed ^ mix(cluster) ^ mix(100) ^ mix(200+hero) ^ mix(300+hero) ^ mix(400+street) ^ mix(500+seen[street])
            u = (mix(key)>>11)/(1<<53)
            seen[street]+=1
            src = trace["source"]
            if "probs" in trace:
                need(street==0 and src==int(trace["own_reach_sum"]<=0 or trace["informed_weight_sum"]<=0),
                     "historical own-reach support mismatch")
                weights = list(map(f32,trace["probs"]))
            else:
                raw = trace["weights"]
                if raw is None:
                    need(src==2,"missing row mislabeled")
                    weights = [1.]*len(menu)
                else:
                    need(len(raw)==len(menu) and all(type(n) is int and n>=0 for n in raw) and
                         src==int(not any(raw)),"wrong row shape, sign or source")
                    total = f32(sum(raw))
                    weights = [f32(x/total) for x in raw] if total>0 else [1.]*len(menu)
            need(len(weights)==len(menu) and all(x>=0 for x in weights) and sum(weights)>0,"bad distribution")
            target = sum(weights)*u
            pick = len(menu)-1
            for i,w in enumerate(weights):
                target -= w
                if target<0:
                    pick = i
                    break
            need(trace["raw"]==pick,"raw action differs at shared draw")
            want = pick
            cap = state.stacks[hero]+state.paid[hero]
            if mode==1 and changes==0 and street==0 and menu[pick].get("to")==cap:
                smaller = [(act["to"],i) for i,act in enumerate(menu) if act["kind"]=="raise" and act["to"]<cap]
                if smaller:
                    want = min(smaller)[1]
            elif mode==2 and street>0 and src in (1,2):
                kind = "fold" if state.to_call() else "call"
                want = next(i for i,act in enumerate(menu) if act["kind"]==kind)
            changes+=int(want!=pick)
        need(action==want,"public path does not apply registered intervention / frozen rank opponent")
        state.apply(menu[action])
    need(not records and state.terminal,"unused trace decision or unterminated hand")
    settled = rules.math_ref.settle(state.total,state.folded,state.holes,deck[16:21],7,
                game["rake_bps"],game["cap_bb"]*200,game["rake_preflop"],bool(state.board))
    return settled["utilities"],settled["rake"],changes,sum(seen)


def audit_file(path):
    counts = Counter()
    with path.open("rb") as stream:
        h = json.loads(next(stream))
        need(h["protocol_sha256"]==LOCK and h["game"]["stacks"]==[40000]*8 and h["stage"]==1000000,"arm binding")
        for line in stream:
            r = json.loads(line)
            if r.get("cluster",16)>=16:
                break
            if r.get("field")!=0:
                continue
            c = r["cluster"]
            deck = r["deck"]
            need(tuple(deck)==rules.draw_deck(h["deck_seed"],c),"deal generation differs")
            counts["deals"]+=1
            for hero in range(8):
                for mode in (0,1,2):
                    details = r["audit"][hero] if mode==0 else r["rank_audit"][mode-1][hero]
                    net = r["net"][hero] if mode==0 else r["rank_arms"][mode-1][hero]
                    rake = r["rake"][hero] if mode==0 else r["rank_rakes"][mode-1][hero]
                    changed = 0 if mode==0 else r["rank_changed"][mode-1][hero]
                    pay,fee,changes,decisions = replay(details["path"],deck,h["game"],h["sizing"],c,
                        h["deck_seed"],hero,details["hero"],mode)
                    need((pay,fee,changes,pay[hero])==(details["net_all"],rake,changed,net),"terminal/change mismatch")
                    counts[("baseline","preflop","postflop")[mode]+"_hands"]+=1
                    counts["audited_hero_decisions"]+=decisions
                    counts[("baseline","preflop","postflop")[mode]+"_changed_actions"]+=changes
    need(counts["deals"]==16,"incomplete audited deal prefix")
    return dict(counts)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    out = {}
    for family in ("old","new"):
        for s in SEEDS:
            name = f"{family}-1000000-{s}"
            out[name] = audit_file(args.raw / f"{name}.jsonl")
    write(args.output,{"accepted":True,"protocol_sha256":LOCK,"models":out})
