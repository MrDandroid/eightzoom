"""Verify visible cards, native bucket bytes, lookup choices, all-seat settlement and support."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import struct
import subprocess
import numpy as np
from run_eval import BASE,HERE,PROTOCOL_SHA,check,publish,read,sha
from build import BUILD
import reference


def check_trace(row,header,hero,wanted,buckets,totals):
    seed,c,field=header["deck_seed"],row["cluster"],row["field"]
    d=reference.deck(seed,c)
    check(row["deck"]==list(d),"final deck mismatch")
    s=reference.state_ref.State(d,7,header["game"]["stacks"])
    arm=header["family"]
    trace=row["audit"][hero]
    obs={w["step"]:w for w in trace["hero"]}
    history=reference.public.ROOT_HISTORY
    counts=[[0]*4 for _ in range(8)]
    visits=np.zeros((4,3),dtype=np.int64)
    shoved=optional=False
    last=None
    for step,index in enumerate(trace["path"]):
        check(not s.terminal,"step after terminal")
        a,st=s.actor,s.street
        menu=reference.menu(s,header["sizing"])
        u=reference.draw(seed,c,field,hero,a,st,counts[a][st]);counts[a][st]+=1
        if a!=hero:
            expected=reference.opponent(field,s,menu,u)
        elif arm=="fold":
            expected=0
        else:
            w=obs.pop(step)
            key=history if arm=="old" else reference.coarse_key(s,menu,header["sizing"])
            check(key==w["key"],"model's public abstraction or history disagrees")
            b=w["bucket"]
            if not st:
                check(b==reference.public.deal_classes(seed,c)[hero][2],"incorrect private preflop class")
            else:
                cards=tuple([*s.holes[hero],*s.board])
                check(cards not in buckets or buckets[cards]==b,"contradictory bucket")
                buckets[cards]=b
            if arm=="old" and not st:
                p=w["probs"]
                check(len(p)==len(menu) and abs(sum(p)-1)<1e-5 and all(np.isfinite(x) and x>=0 for x in p),
                      "invalid old preflop average")
                check(w["source"]==int(w["own_reach_sum"]<=0 or w["informed_weight_sum"]<=0),"old status")
                expected=reference.public.sample(list(map(reference.f32,p)),u)
            else:
                expected=reference.learned_index(w,len(menu),u)
                if arm=="new":
                    slot=reference.public.scramble(key^(((b+1)*reference.public.GOLDEN)&reference.public.MASK))|1
                    check(slot not in wanted or wanted[slot]==w["weights"],"inconsistent row")
                    wanted[slot]=w["weights"]
            check(w["raw"]==expected,"wrong raw lookup decision")
            visits[st,w["source"]]+=1
            totals["hero_decisions"]+=1
        check(expected==index and 0<=index<len(menu),"decision, RNG or legal mapping differs")
        if a==hero and st==0:
            cap=s.stacks[a]+s.paid[a]
            if menu[index]["kind"]=="raise" and menu[index]["to"]==cap:
                shoved=True
                optional|=any(x["kind"]=="raise" and x["to"]<cap for x in menu)
        history=((reference.public.rotate(history,23)^(index+1))*reference.public.GOLDEN)&reference.public.MASK
        history^=history>>29
        s.apply(menu[index]);last=st
    check(s.terminal and not obs and last is not None and row["optional_shove"][hero]==optional
          and row["shoved"][hero]==shoved,"termination or shove classification mismatch")
    settle=reference.math_ref.settle(s.total,s.folded,s.holes,d[16:21],7,500,2000,False,len(s.live)>1 or last>0)
    check(settle["utilities"]==trace["net_all"] and settle["utilities"][hero]==row["net"][hero]
          and settle["rake"]==row["rake"][hero],"independent eight-seat return mismatch")
    return visits


def verify_buckets(paths,directory):
    deps=BUILD/"target/release/deps"
    libs=list(deps.glob("libiso-*.rlib"))
    check(len(libs)==1,"ambiguous upstream isomorphism reference")
    exe=BUILD/"bucket-witness.exe"
    subprocess.run(["rustc","--edition","2021","-O",HERE/"bucket_index.rs","--extern","iso="+str(libs[0]),
                    "-L","dependency="+str(deps),"-o",exe],check=True)
    cards=sorted(paths)
    text="".join(" ".join(map(str,c))+"\n" for c in cards)
    values=subprocess.run([exe],input=text,text=True,capture_output=True,check=True).stdout.splitlines()
    check(len(values)==len(cards),"canonical index count")
    counts=Counter()
    with ExitStack() as stack:
        files={i:stack.enter_context((directory/(name+".u16")).open("rb"))
               for i,name in ((5,"flop"),(6,"turn"),(7,"river"))}
        for c,row in zip(cards,values,strict=True):
            f=files[len(c)]
            f.seek(2*int(row))
            check(struct.unpack("<H",f.read(2))[0]==paths[c],"direct real bucket byte mismatch")
            counts[len(c)-4]+=1
    return dict(canonical_reference="upstream Waugh index; independent Python little-endian file offset/read",
                distinct_hero_board_queries=dict(counts),executable_sha256=sha(exe))


def check_baselines(out=BASE):
    binding=read(out/"judge-binding.json")
    check(binding["protocol_sha256"]==PROTOCOL_SHA,"incorrect formal binding")
    proof={};buckets={}
    for arm in binding["arm_specs"]:
        wanted={};totals=Counter()
        spec=read(out/"specs"/(arm+".json"));raw=out/"raw"/(arm+".jsonl")
        check(sha(raw)==read(Path(str(raw)+".receipt.json"))["raw_sha256"],"raw integrity")
        with raw.open("rb") as file:
            header=json.loads(next(file))
            for c in range(16):
                for j in range(3):
                    row=json.loads(next(file))
                    check((row["cluster"],row["field"])==(c,j) and len(row["audit"])==8,"audit order")
                    visits=np.zeros((4,3),dtype=np.int64)
                    for hero in range(8):
                        visits+=check_trace(row,header,hero,wanted,buckets,totals)
                        totals["full_eight_seat_payoffs"]+=1
                    check(np.array_equal(row["support"],visits),"lookup source counts")
        if spec["family"]=="new":
            totals["independent_weight_file_rows"]=reference.disk_witnesses(spec["model"],wanted)
        proof[arm]=dict(totals)
    obj=dict(accepted=True,arms=proof,all_seat_trajectory_checks=sum(q["full_eight_seat_payoffs"] for q in proof.values()),
             buckets=verify_buckets(buckets,Path(spec["buckets"])),judge_binding_sha256=sha(out/"judge-binding.json"))
    receipt=out/"baseline-replay.json"
    if receipt.exists():
        previous=read(receipt)
        # Fresh Windows PE builds can have distinct hashes from their link timestamp.
        # Every rule, decision, card-table byte and count is recomputed on each run.
        expected=json.loads(json.dumps(previous))
        expected["buckets"]["executable_sha256"]=obj["buckets"]["executable_sha256"]
        check(expected==json.loads(json.dumps(obj)),"replayed metrics disagree with the original witness")
        return previous
    publish(receipt,obj)
    return obj


if __name__=="__main__":
    print(json.dumps(check_baselines()))
