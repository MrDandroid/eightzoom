"""Exact two-river information-loss witness and final-checkpoint regret scan."""
from fractions import Fraction
from pathlib import Path
import json
import struct
import subprocess

import numpy as np

from prepare import GENERATED, OUT, put, read, ref


def ensure(ok,message):
    if not ok:raise ValueError(message)


def cases(sizing):
    board=[0,21,30,39,40]              # 2c, 7d, 9h, Js, Qc.
    hero=[48,49]                       # AA.
    rivals=[[44,45],[32,33],[41,42],[36,37],[28,29]]  # KK, TT, QQ, JJ, 99.
    for opponent_bb in (80,150):
        for n,rival in enumerate(rivals):
            visible=dict(zip([6,7,8,9,16,17,18,19,20],[*rival,*hero,*board],strict=True))
            rem=iter(c for c in range(52) if c not in visible.values())
            deck=[visible[i] if i in visible else next(rem) for i in range(52)]
            stacks=[40000]*8
            stacks[3]=opponent_bb*200
            state=ref.state_ref.State(deck,7,stacks)
            path=[]
            def act(choice):
                menu=ref.menu(state,sizing)
                i=menu.index(choice)
                state.apply(menu[i])
                path.append(i)
            act({"kind":"raise","to":1200})
            act({"kind":"raise","to":4300})
            for _ in range(6):act({"kind":"fold"})
            act({"kind":"call"})
            for _ in range(4):act({"kind":"call"})
            ensure(state.street==3 and state.actor==3,"river villain position")
            act({"kind":"raise","to":opponent_bb*200-4300})
            ensure(state.actor==4 and state.board==board and len(ref.menu(state,sizing))==2,"river Hero menu")
            base=dict(stacks=stacks,deck=deck)
            for label,extra in (("query",[]),("fold",[0]),("call",[1])):
                yield dict(**base,id=f"{opponent_bb}-{n}-{label}",prefix=[*path,*extra])


def terminal(case,sizing):
    state=ref.state_ref.State(case["deck"],7,case["stacks"])
    for idx in case["prefix"]:
        state.apply(ref.menu(state,sizing)[idx])
    ensure(state.terminal,"terminal expected")
    return ref.math_ref.settle(state.total,state.folded,state.holes,case["deck"][16:21],7,500,2000,False,True)


def scan_raw(file):
    typ=np.dtype([("key","<u8"),("offset","<u8"),("n","u1"),("phi","u1")])
    with file.open("rb") as stream:magic,n,slots=struct.unpack("<8sQQ",stream.read(24))
    ensure(magic==b"PLBP4\0\0\0" and file.stat().st_size==24+18*n+4*slots,"bad raw")
    records=np.memmap(file,dtype=typ,mode="r",offset=24,shape=(n,))
    arena=np.memmap(file,dtype="<i4",mode="r",offset=24+18*n,shape=(slots,))
    minimum,maximum,cutoff,floor,cap,count=2**31-1,-2**31,0,0,0,0
    for start in range(0,n,16384):
        chunk=records[start:start+16384]
        for j in range(int(chunk["n"].max())):
            indices=chunk["offset"][chunk["n"]>j]+j
            raw=arena[indices]
            minimum=min(minimum,int(raw.min()))
            maximum=max(maximum,int(raw.max()))
            cutoff+=int((raw<=-300_000_000).sum())
            floor+=int((raw<=-310_000_000).sum())
            cap+=int((raw==2**31-1).sum())
            count+=len(raw)
    return dict(infosets=n,checked_regret_slots=count,min_regret=minimum,max_regret=maximum,
                at_or_below_prune_threshold=cutoff,at_or_below_regret_floor=floor,at_i32_max=cap)


def main():
    cfg=read(OUT/"mirror-config.json")
    cfg["audit_confirm_count"]=0
    folder=OUT/"exact-alias"
    folder.mkdir(exist_ok=False)
    targets=list(cases(cfg["sizing"]))
    put(folder/"freeze.json",cfg)
    put(folder/"cases.json",targets)
    exe=OUT/"build/release/mixed_rank_semantics_audit.exe"
    out=folder/"native.jsonl"
    subprocess.run([exe,folder/"freeze.json",OUT/"dev.json",folder/"cases.json",out],check=True)
    rows={r["fixture"]:r["result"] for r in (json.loads(l) for l in out.open("rb"))}
    shared=set()
    values={}
    for t in targets:
        bb,n,kind=t["id"].split("-")
        native=rows[t["id"]]
        if kind=="query":
            ensure(native["menu"]==["Fold","CheckCall"] and native["street"]==3 and native["actor"]==4,"bad query")
            shared.add((native["key"],native["bucket"],tuple(native["board"]),tuple(native["hole"])))
        else:
            ref_result=terminal(t,cfg["sizing"])
            ensure(native["net"]==ref_result["utilities"] and native["rake"]==ref_result["rake"],"terminal oracle mismatch")
            values[(bb,n,kind)]=native["net"][4]
    ensure(len(shared)==1,"models distinguish information sets")
    benefits={}
    for bb in ("80","150"):
        diffs=[values[bb,str(i),"call"]-values[bb,str(i),"fold"] for i in range(5)]
        benefits[bb]=dict(call_minus_fold_ticks_by_rival=diffs,
                          expected_incremental_bb=float(Fraction(sum(diffs),5*200)))
    ensure(benefits["80"]["expected_incremental_bb"]==3.63 and benefits["150"]["expected_incremental_bb"]==-11.10,
          "exact conditional values")
    raw={}
    pilot=GENERATED/"zoom8-mixed-pilot-v2"
    for seed in (11,22,33):
        checkpoint=pilot/f"seed-{seed}/checkpoints/checkpoint-262144"
        raw[str(seed)]=scan_raw(checkpoint/"blueprint.bin")
        marker=read(checkpoint/"complete.json")
        raw[str(seed)].update(collisions=marker["collisions"],snapshots=marker["snapshot_count"])
    key,bucket,board,hole=shared.pop()
    data=dict(native_physical_states=10,independent_terminal_comparisons=20,public_key=key,hero_bucket=bucket,
              hero_board=board,hero_hole=hole,range_equal_weights=["KK","TT","QQ","JJ","99"],outcomes=benefits,
              note="Local conditional EV under a fixed river range. Both actions are legal and all proceeds use real rake. This proves one unavoidable V2 alias; frequency and contribution to aggregate Hero loss have not been measured.",
              final_checkpoint_regret_scan=raw)
    put(folder/"receipt.json",data)
    print(json.dumps(data))


if __name__=="__main__":main()
