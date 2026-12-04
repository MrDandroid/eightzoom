"""Check both policy-switch orders against archived hands and an independent Python replay."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
GENERATED = EXPERIMENTS / "generated"
PRIOR = GENERATED / "zoom8-fixed200-100m-validation-v1"
BASE = GENERATED / HERE.name
sys.path.insert(0, str(EXPERIMENTS / "zoom8-mixed-holdout-v1"))
import reference as ref
from protocol import check, publish, read, sha

STAGES = (25_000_000, 100_000_000)
SAMPLE = 32


class Policy:
    def __init__(self, spec):
        path = Path(spec["model"])
        check(sha(path) == spec["model_sha256"], "policy changed")
        self.blob = path.read_bytes()
        magic, rows, slots = struct.unpack_from("<8sQQ", self.blob)
        self.start = 24 + 18 * rows
        check(magic == b"PLBP4\0\0\0" and self.start + slots*4 == len(self.blob), "bad policy index")
        self.index = {key:(pos,n) for key,pos,n,_ in struct.iter_unpack("<QQBB", self.blob[24:self.start])}
        check(len(self.index) == rows, "duplicate strategy row")

    def choose(self, key, bucket, n, coin):
        salted = ref.public.scramble(key ^ ((bucket+1)*ref.public.GOLDEN & ref.public.MASK)) | 1
        entry = self.index.get(salted)
        if entry is None:
            return int(coin*n), 2
        offset, length = entry
        check(length == n, "wrong menu for exported strategy")
        weights = list(struct.unpack_from(f"<{length}i", self.blob, self.start+4*offset))
        source = 0 if any(weights) else 1
        return ref.learned_index({"weights":weights, "source":source}, n, coin), source


def sample_buckets(seed, directory):
    # The Windows linker injects a timestamp. Pin the source and its upstream indexer,
    # then build our independent checker without overwriting the archival executable.
    source = EXPERIMENTS / "zoom8-fixed200-compact-validation-v1/judge/bucket_index.rs"
    deps = GENERATED / "zoom8-fixed200-compact-validation-judge-build/target/release/deps"
    library, = deps.glob("libiso-*.rlib")
    check(sha(source) == "a1a70a861ca87165b48b1507fa6c32604b5486f24297e46c90452487c344151d" and
          sha(library) == "636c67d6e28a9a0add7942493c70c24a60970832d9167d3168198750e01d91fa",
          "canonical-index reference changed")
    out = GENERATED / (HERE.name + "-verification-build")
    out.mkdir(exist_ok=True)
    exe = out / "bucket-witness.exe"
    subprocess.run(["rustc","--edition","2021","-O",source,"--extern","iso="+str(library),
                    "-L","dependency="+str(deps),"-o",exe],check=True)
    cards = set()
    buckets = {}
    for c in range(SAMPLE):
        deck = ref.deck(seed, c)
        for first,second,preflop in ref.public.deal_classes(seed,c):
            hole = (first,second)
            buckets[hole] = preflop
            for size in (3,4,5):
                cards.add(hole+deck[16:16+size])
    items = sorted(cards)
    lines = "".join(" ".join(map(str, card))+"\n" for card in items)
    indexes = subprocess.run([exe],input=lines,text=True,check=True,capture_output=True).stdout.splitlines()
    with ExitStack() as stack:
        files = {size:stack.enter_context((directory/name).open("rb"))
                 for size,name in [(5,"flop.u16"),(6,"turn.u16"),(7,"river.u16")]}
        for card, pos in zip(items,indexes,strict=True):
            stream = files[len(card)]
            stream.seek(2*int(pos))
            buckets[card], = struct.unpack("<H",stream.read(2))
    return buckets


def action_labels(state, menu):
    actor = state.actor
    cap = state.paid[actor]+state.stacks[actor]
    nonjam = [a["to"] for a in menu if a["kind"]=="raise" and a["to"]<cap]
    out=[]
    for a in menu:
        if a["kind"]=="fold":
            out.append(["fold",0])
        elif a["kind"]=="call":
            paid = min(state.to_call(),state.stacks[actor])
            out.append(["call" if paid else "check",paid])
        else:
            to=a["to"]
            name = "all_in" if to==cap else "raise_small" if to==min(nonjam) else "raise_large"
            out.append([name,to])
    return out


def replay(spec, decks, models, deck_seed, cluster, field, hero, prefix, cutoff, trace=False, edit=None):
    deck = ref.deck(deck_seed,cluster)
    state = ref.state_ref.State(deck,7,spec["game"]["stacks"])
    draws = Counter()
    path, witnesses = [], {}
    turns=0
    while not state.terminal:
        actor,street=state.actor,state.street
        menu=ref.menu(state,spec["sizing"])
        u=ref.draw(deck_seed,cluster,field,hero,actor,street,draws[actor,street])
        draws[actor,street]+=1
        if actor!=hero:
            pick=ref.opponent(field,state,menu,u)
        else:
            turns+=1
            key=ref.coarse_key(state,menu,spec["sizing"])
            bucket=decks[tuple(state.holes[hero])+tuple(state.board)]
            player=prefix if turns<=cutoff else 1-prefix
            pick,source=models[player].choose(key,bucket,len(menu),u)
            if edit is not None:
                pick=edit(state,menu,key,bucket,u,pick)
            if trace:
                other,other_source=models[1-player].choose(key,bucket,len(menu),u)
                if pick!=other:
                    old,new=(pick,other) if player==0 else (other,pick)
                    oldsrc,newsrc=(source,other_source) if player==0 else (other_source,source)
                    labels=action_labels(state,menu)
                    witnesses[turns]=dict(street=street, raises=state.raises, facing=state.to_call()>0,
                        price_ticks=state.to_call(),pot_ticks=sum(state.total), old=labels[old][0],
                        new=labels[new][0],old_ticks=labels[old][1],new_ticks=labels[new][1],
                        old_src=oldsrc,new_src=newsrc,witness=dict(menu=labels,path=list(path),actor=actor,
                            board=list(state.board),hole=list(state.holes[hero]),coin=u,key=key,bucket=bucket,
                            old_index=old,new_index=new))
        path.append(pick)
        state.apply(menu[pick])
    settlement=ref.math_ref.settle(state.total,state.folded,state.holes,deck[16:21],7,500,2000,
                                     False,len(state.live)>1 or street>0)
    return settlement["utilities"][hero],settlement["rake"],turns,witnesses


def check_sample(row,c,f,direction,spec,deck_seed,buckets,models):
    prefix={"late_prefix":1,"early_prefix":0}[direction]
    events={(e["hero"],e["k"]):e for e in row["events"]}
    checks=Counter()
    for hero in range(8):
        def hand(k, trace=False):
            return replay(spec,buckets,models,deck_seed,c,f,hero,prefix,k,trace)
        net,rake,turns,wanted=hand(4096,True)
        name="late" if prefix else "early"
        check((net,rake,turns)==(row[name][hero],row[name+"_rake"][hero],row["visits"][hero]),
              "independent pure policy trajectory differs")
        payoffs={0:row["early" if prefix else "late"][hero],turns:net}
        for k, expected in wanted.items():
            event=events.pop((hero,k),None)
            check(event is not None,"native skipped a decision disagreement")
            for j in (k-1,k):
                if j not in payoffs:
                    payoffs[j]=hand(j)[0]
                    checks["independent_intermediate_trajectories"]+=1
            early,late=(payoffs[k-1],payoffs[k]) if prefix else (payoffs[k],payoffs[k-1])
            witness=expected.pop("witness")
            expected["delta"]=late-early
            witness.update(early_net=early,late_net=late)
            check(all(event.get(key)==value for key,value in expected.items()),f"wrong branch action/effect {c}/{f}/{hero}/{k}")
            for key,value in witness.items():
                got=event["witness"].get(key)
                agrees = abs(got-value)<=2e-15 if key=="coin" and isinstance(got,(float,int)) else got==value
                check(agrees, f"independent witness {key} differs at {c}/{f}/{hero}/{k}: {got!r} vs {value!r}")
            checks["reconstructed_divergences"]+=1
        checks["independent_pure_trajectories"]+=1
        checks["hero_decisions_considered"]+=turns
    check(not events,"native supplied a disagreement absent from independent replay")
    return checks


def verify(base):
    freeze=read(EXPERIMENTS/"zoom8-fixed200-100m-validation-v1/protocol.json")
    previous=read(PRIOR/"judge-complete.json")
    receipt=read(base/"judge-complete.json")
    protocol_sha=sha(HERE/"protocol.json")
    check(receipt["accepted"] and receipt["protocol_sha256"]==protocol_sha, "unbound attribution result")
    deck_seed,n=freeze["evaluation"]["deck_seed"],freeze["evaluation"]["clusters"]
    counts=Counter()
    buckets=None
    original_hashes={}
    for seed in freeze["training_seeds"]:
        names=[f"compact-{t}-{seed}" for t in STAGES]
        specs=[read(PRIOR/"specs"/(name+".json")) for name in names]
        for name,spec in zip(names,specs):
            check(spec["model_sha256"]==freeze["models"][name],"wrong frozen policy")
        models=[Policy(spec) for spec in specs]
        if buckets is None:
            buckets=sample_buckets(deck_seed,Path(specs[0]["buckets"]))
        with ExitStack() as stack:
            pure=[]
            for name in names:
                path=PRIOR/"raw"/(name+".jsonl")
                original_hashes[name]=sha(path)
                check(previous["raw_sha256"][name]==original_hashes[name],"prior held-out ledger changed")
                pure.append(stack.enter_context(path.open("rb")))
            hybrid=[]
            for sub,field in (("raw","raw_sha256"),("raw-reverse","reverse_raw_sha256")):
                path=base/sub/f"seed-{seed}.jsonl"
                check(sha(path)==receipt[field][path.stem],"attribution ledger differs from its receipt")
                hybrid.append(stack.enter_context(path.open("rb")))
            for i,stream in enumerate(pure+hybrid):
                header=json.loads(next(stream))
                check(header["type"]=="header" and header["deck_seed"]==deck_seed and
                      header["training_seed"]==seed and header["clusters"]==n,"mismatched schedule")
                if i>=2:
                    check(header["orientation"]==("late_prefix","early_prefix")[i-2] and
                          header["protocol_sha256"]==protocol_sha and
                          [header["early_sha256"],header["late_sha256"]]==[v["model_sha256"] for v in specs],
                          "wrong orientation or model binding")
            for c in range(n):
                for f in range(3):
                    endpoints=[json.loads(next(stream)) for stream in pure]
                    check(all((r["cluster"],r["field"])==(c,f) for r in endpoints),"misordered reference")
                    if f==0:
                        continue
                    for stream,side in zip(hybrid,("late_prefix","early_prefix"),strict=True):
                        row=json.loads(next(stream))
                        check((row["cluster"],row["field"])==(c,f),"misordered attribution")
                        for name,baseline in zip(("early","late"),endpoints,strict=True):
                            check(row[name]==baseline["net"] and row[name+"_rake"]==baseline["rake"],
                                  "endpoint net or rake differs from archived independent holdout")
                        deltas=[0]*8
                        ids=set()
                        for event in row["events"]:
                            h,k=event["hero"],event["k"]
                            check(0<=h<8 and 1<=k<=row["visits"][h] and (h,k) not in ids,"duplicate/out-of-range event")
                            ids.add((h,k))
                            deltas[h]+=event["delta"]
                        check(deltas==[b-a for a,b in zip(row["early"],row["late"],strict=True)],"seat attribution does not telescope")
                        counts["seat_net_and_rake_comparisons"]+=16
                        counts["seat_telescopes"]+=8
                        if c<SAMPLE:
                            counts.update(check_sample(row,c,f,side,specs[0],deck_seed,buckets,models))
            for stream in pure+hybrid:
                last=json.loads(next(stream))
                check(last["type"]=="summary" and last["illegal"]==last["settlement_errors"]==0 and
                      not stream.read().strip(),"invalid or incomplete trailer")
    return {"pass":True,"independent_sample_clusters_per_seed_field":SAMPLE,
            "checks":dict(counts),"reference_raw_sha256":original_hashes}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=BASE)
    parser.add_argument("--output",type=Path,default=HERE/"verification.json")
    args=parser.parse_args()
    result=verify(args.run)
    publish(args.output,result)
    print(json.dumps(result["checks"]))
