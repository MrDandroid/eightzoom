"""Compare seeded mixed-stack hands to two Rust engine entry points and an independent oracle."""
import argparse
from collections import Counter
import hashlib
from itertools import chain
import json
from pathlib import Path
import random
import subprocess
import time

from verification.action_oracle.math_ref import settle
from verification.action_oracle.state_ref import State

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BB = 200
MASTER = 0x23008AC4817
GAMES = 8192
FULL_INPUT_SHA256 = "5f7b45994847de335afc46289f0bedcb1e77b37224f45f084aee4d7105ebfbe3"
SMALL, LARGE = 50*BB, 300*BB


def require(ok, message):
    if not ok:
        raise ValueError(message)


def native_action(a):
    return {"RaiseTo":a["to"]} if a["kind"]=="raise" else ("Fold" if a["kind"]=="fold" else "CheckCall")


def action(a):
    return {"kind":"raise","to":a["RaiseTo"]} if isinstance(a,dict) else {"kind":"fold" if a=="Fold" else "call"}


def shuffled(rng, royal=False):
    cards = list(range(52))
    rng.shuffle(cards)
    if royal:
        board = [32,36,40,44,48]
        rest = [c for c in cards if c not in board]
        cards = rest[:16]+board+rest[16:]
    return cards


def complete(name, deck, button, stacks, initial, choose=None):
    s = State(deck,button,stacks)
    actions = []
    for a in initial:
        a = action(a)
        require(a["kind"]!="fold" or s.to_call()>0, "fold for free")
        s.apply(a)
        actions.append(native_action(a))
    while not s.terminal:
        a = choose(s) if choose else {"kind":"call"}
        actions.append(native_action(a))
        s.apply(a)
    return dict(id=name,deck=deck,stacks=stacks,button=button,actions=actions)


def random_case(i):
    # Separate deterministic streams keep per-seat starting stacks and chance cards independent.
    rng = random.Random(f"{MASTER}:{i}:actions")
    stack_rng = random.Random(f"{MASTER}:{i}:stacks")
    stacks = [stack_rng.randint(SMALL,LARGE) for _ in range(8)]
    deck = shuffled(random.Random(f"{MASTER}:{i}:cards"))
    def pick(s):
        u = rng.random()
        if s.to_call() and u < (.10,.35,.17,.02)[i%4]:
            return {"kind":"fold"}
        bounds = s.bounds()
        if bounds and u > (.85,.68,.25,.92)[i%4]:
            lo,hi = bounds
            pot = sum(s.total)+min(s.to_call(),s.stacks[s.actor])
            raw = rng.choice((lo, hi, rng.randint(lo,hi), s.bet+pot//3, s.bet+pot))
            return {"kind":"raise","to":min(hi,max(lo,raw))}
        return {"kind":"call"}
    return complete(f"random-{i}",deck,i%8,stacks,[],pick)


def targeted_cases():
    deck = shuffled(random.Random(MASTER))
    for cap,tag in ((23599,"below_reopen"),(23600,"at_reopen")):
        stacks = [30001,34421,22001,48000,16200,cap,60000,10000]
        actions = [{"RaiseTo":12000},{"RaiseTo":16200},{"RaiseTo":cap},"CheckCall",*(["Fold"]*4)]
        if tag=="at_reopen":
            actions.append({"RaiseTo":35200})
        yield complete(tag,deck,7,stacks,actions)
    stacks = [10000,15731,22000,60000,45631,15639,43319,31387]
    yield complete("preflop_uncalled",deck,7,stacks,[{"RaiseTo":60000},*(["Fold"]*7)])
    yield complete("preflop_forced_only",deck,7,stacks,["Fold"]*7)
    # Below the 10BB cap after three see a flop, with an uncalled surplus that must not pay any fee.
    yield complete("postflop_uncalled",deck,7,stacks,["CheckCall",*(["Fold"]*5),"CheckCall","CheckCall",
                   {"RaiseTo":8000},"Fold","Fold"])
    # Board-only nuts across eight eligible ceilings. Payouts include odd ticks and refunded overage.
    yield complete("royal_split_sidepots",shuffled(random.Random(MASTER),True),7,stacks,[{"RaiseTo":60000}])
    holes = [[48,49],[44,45],[40,41],[36,37],[32,33],[28,29],[24,25],[20,21]]
    board = [0,1,10,11,18]  # 2c 2d 4h 4s 6h, pocket-pair order preserved across pot layers.
    front = sum(holes,[])+board
    fixed = front+[c for c in range(52) if c not in front]
    yield complete("distinct_sidepot_winners",fixed,7,stacks,[{"RaiseTo":60000}])
    # Straddle posts relative to each button. UTG+1 through BB limp. The straddler retains its option.
    for button in range(8):
        yield complete(f"straddle-option-{button}",deck,button,stacks,["CheckCall"]*7+[{"RaiseTo":801}])


def snapshot(s):
    return dict(street=s.street,actor=s.actor,price=s.to_call(),bounds=list(s.bounds()) if s.bounds() else None,
                rights=sum(1<<p for p in range(8) if s.bounds(p)),pot=sum(s.total),board=s.board,
                current_bet=s.bet,total=s.total.copy(),paid=s.paid.copy(),stacks=s.stacks.copy(),folded=s.folded.copy())


def expected(req,counts=None):
    require(len(req["stacks"])==8 and all(SMALL<=x<=LARGE for x in req["stacks"]), "stack outside 50–300BB")
    states = []
    s = State(req["deck"],req["button"],req["stacks"])
    flags = set()
    for a in req["actions"]:
        require(not s.terminal,"action after terminal")
        states.append(snapshot(s))
        allowed = s.bounds()
        if s.to_call()>s.stacks[s.actor] and a=="CheckCall":flags.add("short_allin_call")
        if isinstance(a,dict) and a["RaiseTo"]-s.bet < s.increment:
            require(allowed and a["RaiseTo"]==allowed[1],"short raise below all-in")
            flags.add("short_allin_raise")
        if any(not s.folded[p] and s.stacks[p]==0 for p in range(8)) and sum(s.stacks[p]>0 for p in s.live)>=2:
            flags.add("live_allin_with_two_actors")
        flags.add(("preflop","flop","turn","river")[s.street]+"_decision")
        s.apply(action(a))
    require(s.terminal,"missing terminal")
    settled = settle(s.total,s.folded,s.holes,s.board,s.button,500,10*BB,False,len(s.board)>=3)
    pots = settled["pots"]
    prize,fee = settled["utilities"],settled["rake"]
    require(sum(prize)==-fee and min((prize[i]+s.initial[i] for i in range(8)))>=0,"oracle accounting")
    if counts is not None:
        for flag in flags:counts[flag]+=1
        counts["hands"]+=1
        counts["decisions"]+=len(states)
        counts["player_terminal_utilities"]+=8
        counts["cap_hit"]+=int(fee==10*BB)
        counts["refund"]+=int(any(settled["refunds"]))
        counts["two_or_more_sidepots"]+=int(len(pots)>=3)
        counts["different_pot_winners"]+=int(len({tuple(p["winners"]) for p in pots})>1)
        counts["split_pot"]+=int(any(len(p["winners"])>1 for p in pots))
        counts["odd_split"]+=int(any((p["gross"]-p["rake"])%len(p["winners"]) for p in pots))
        counts["preflop_foldout_untaxed"]+=int(not s.board and len(s.live)==1 and fee==0)
    return dict(id=req["id"],states=states,payout=prize,rake=fee,board=s.board,total=s.total,folded=s.folded)


def compare(req,want,got):
    require(want.keys()==got.keys(),f"{req['id']}: wrong native fields")
    for name in want:
        if want[name]!=got[name]:
            if name=="states" and len(want[name])==len(got[name]):
                for i,(x,y) in enumerate(zip(want[name],got[name])):
                    for field in x:
                        if x[field]!=y[field]:
                            raise ValueError(f"{req['id']} decision {i} {field}: reference {x[field]} vs native {y[field]}")
            raise ValueError(f"{req['id']} {name}: reference {want[name]} vs native {got[name]}")


def run(n=GAMES, executable=None):
    require(n>=0,"invalid hand count")
    start = time.monotonic()
    if executable is None:
        subprocess.run(["cargo","build","--offline","--release","--manifest-path",str(HERE/"Cargo.toml")],check=True)
        executable = HERE/"target/release/mixed_stack_rule_trace.exe"
    def digest_file(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    counts = Counter()
    transcript = hashlib.sha256()
    inputs = hashlib.sha256()
    targeted = {}
    cases = list(targeted_cases())
    targeted_names = {req["id"] for req in cases}
    distinct = set()
    per_seat_min = [LARGE]*8
    per_seat_max = [SMALL]*8
    batch = []
    def execute():
        data = b"".join((json.dumps(c,separators=(",",":"))+"\n").encode() for c in batch)
        inputs.update(data)
        proc = subprocess.run([executable],input=data,stdout=subprocess.PIPE,check=True)
        for req,line in zip(batch,proc.stdout.splitlines(),strict=True):
            got = json.loads(line)
            want = expected(req,counts)
            compare(req,want,got)
            transcript.update(line+b"\n")
            if req["id"] in targeted_names:
                targeted[req["id"]] = {k:want[k] for k in ("total","payout","rake")}
        batch.clear()
    for req in chain(cases,(random_case(i) for i in range(n))):
        if req["id"] not in targeted_names:
            distinct.add(tuple(req["stacks"]))
            per_seat_min[:] = map(min,per_seat_min,req["stacks"])
            per_seat_max[:] = map(max,per_seat_max,req["stacks"])
        batch.append(req)
        if len(batch)==64:execute()
    if batch:execute()
    if n==GAMES:
        require(inputs.hexdigest()==FULL_INPUT_SHA256,"frozen independent inputs changed")
        require(min(counts[k] for k in ("odd_split","different_pot_winners","short_allin_call","short_allin_raise",
                "two_or_more_sidepots","cap_hit","refund","preflop_foldout_untaxed","live_allin_with_two_actors",
                "preflop_decision","flop_decision","turn_decision","river_decision"))>0,"coverage missing")
    return dict(accepted=True,random_hands=n,targeted_hands=len(cases),master_seed=MASTER,
                ranges_ticks=[SMALL,LARGE],ticks_per_bb=BB,rake_percent=5,cap_bb=10,counts=dict(counts),
                distinct_random_stack_vectors=len(distinct),random_min_ticks_by_seat=per_seat_min,
                random_max_ticks_by_seat=per_seat_max,
                input_sha256=inputs.hexdigest(),native_response_sha256=transcript.hexdigest(),
                executable_sha256=digest_file(executable),targeted=targeted,elapsed_seconds=time.monotonic()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--random",type=int,default=GAMES)
    p.add_argument("--exe",type=Path)
    p.add_argument("--result",type=Path)
    args=p.parse_args()
    result=run(args.random,args.exe)
    if args.result:
        with args.result.open("x",encoding="utf8",newline="\n") as out:
            json.dump(result,out,indent=2)
            out.write("\n")
    print(json.dumps(result["counts"],sort_keys=True))
