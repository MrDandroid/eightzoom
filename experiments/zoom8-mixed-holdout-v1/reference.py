"""Independent public-action and all-seat settlement checks for native holdout traces."""
import importlib.util
from functools import lru_cache
from pathlib import Path
import struct

from protocol import check

HERE=Path(__file__).resolve().parent


def external(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


math_ref=external("mixed_math_oracle",HERE.parents[1]/"verification/action_oracle/math_ref.py")
state_ref=external("mixed_betting_oracle",HERE.parents[1]/"verification/action_oracle/state_ref.py")
public=external("mixed_draw_reference",HERE.parent/"zoom8-preflop-divergence-v1/verify.py")
mix=public.mix


@lru_cache(maxsize=64)
def deck(seed,c):
    cards=list(range(52))
    start=mix(seed^mix(c))
    a,b,x,d=(mix(start+i*public.GOLDEN) for i in range(4))
    for j in range(51,0,-1):
        raw=(public.rotate((a+d)&public.MASK,23)+a)&public.MASK
        idx=((raw>>32)*(j+1))>>32
        cards[j],cards[idx]=cards[idx],cards[j]
        x,d=x^a,d^b
        a,b,x,d=a^d,b^x,x^((b<<17)&public.MASK),public.rotate(d,45)
    return tuple(cards)


def draw(seed,c,field,hero,actor,street,k):
    key=seed^mix(c)^mix(field+100)^mix(hero+200)^mix(actor+300)^mix(street+400)^mix(k+500)
    return (mix(key)>>11)/(1<<53)


def menu(state, sizing):
    price=state.to_call()
    actions=[{"kind":"fold"}] if price else []
    actions.append({"kind":"call"})
    bounds=state.bounds()
    if bounds and state.raises<sizing["max_raises"][state.street]:
        low,high=bounds
        pot=sum(state.total)+min(price,state.stacks[state.actor])
        sizes=([200*b for b in sizing["preflop_open_bb"]] if state.street==0 and state.raises==0
               else [state.bet+pot*n//d for n,d in sizing["fractions"]])
        actions.extend({"kind":"raise","to":a} for a in sorted({max(low,min(high,s)) for s in [*sizes,high]}))
    return actions


def opponent(field, s, actions, u):
    actor=s.actor
    a,b=s.holes[actor]
    low,high=sorted((a//4,b//4))
    suited=a%4==b%4
    strength=(.48+high/24 if low==high else min(.95,.10+high/36+low/60+.08*suited+.07*(high-low<=2)))
    stage=s.street
    cat=math_ref.rank_cards((a,b,*s.board))[0] if stage else None
    cost=s.to_call()
    price=cost/max(1,sum(s.total)+cost)
    cc=int(cost>0)
    raises=[i for i,act in enumerate(actions) if act["kind"]=="raise"]
    if field==0:
        value=(.18,.43,.62,.76,.85,.90,.96,.99,1.)[cat] if stage else strength
        if cost and value<.30+.60*price+.018*max(0,len(s.live)-2):
            return 0
        return raises[0] if value>.78 and raises else cc
    if field==1:
        cap=((4,14,40,90,200,200,200,200,200)[cat] if stage else
             200 if low==high and low>=8 else 24 if low==high or low>=10 else 8 if suited else 4)
        remaining=max(0,cap*200-s.total[actor])
        if cost>remaining:
            return 0
        return next((i for i in reversed(raises) if actions[i]["to"]-s.paid[actor] <= remaining//2),cc)
    value=(.24,.48,.68,.80,.88,.93,.98,1.,1.)[cat] if stage else strength
    position=((actor+8-s.button)%8)/7
    prob_fold=max(.02,min(.90,.58-.55*value+.65*price-.08*position)) if cost else 0.
    prob_raise=max(.04,min(.58,.10+.26*value+.10*position-.08*price))
    if u<prob_fold:
        return 0
    if raises and u<prob_fold+prob_raise:
        return raises[min(len(raises)-1,int(u*len(raises)))]
    return cc


def f32(x):
    return struct.unpack("f",struct.pack("f",x))[0]


def menu_tags(s,actions,sizing):
    a=s.actor
    stack=s.stacks[a]
    pot=sum(s.total)
    live=s.live
    others=[i for i in live if i!=a]
    current=min(s.to_call(),stack)
    raise_bounds=s.bounds()
    sizes=([v*200 for v in sizing["preflop_open_bb"]] if s.street==0 and s.raises==0
           else [s.bet+(pot+current)*num//den for num,den in sizing["fractions"]])
    menu_tags=[]
    for action in actions:
        if action["kind"]=="fold":
            menu_tags.append(1)
        elif action["kind"]=="call":
            menu_tags.append(2 if not s.to_call() else 5 if s.to_call()>=stack else 3)
        else:
            low,high=raise_bounds
            target=action["to"]
            tag=4|(8 if target==low else 0)|(16 if target==high else 0)
            for i,amount in enumerate(sizes):
                if max(low,min(high,amount))==target:
                    tag|=32<<i
            menu_tags.append(tag)
    return menu_tags+[0]*(24-len(menu_tags))


def public_key(s,actions,sizing):
    from bisect import bisect_right
    a=s.actor
    stack=s.stacks[a]
    pot=sum(s.total)
    live=s.live
    others=[i for i in live if i!=a]
    current=min(s.to_call(),stack)
    def bits(seats):
        return sum(1<<i for i in seats)
    hero_commit=s.total[a]
    biggest=max((s.total[i] for i in others),default=0)
    prefix=[s.street,a,s.button,s.raises,bits(i for i in range(8) if s.folded[i]),
            bits(i for i in live if not s.stacks[i]),bits(i for i in others if 2*s.stacks[i]<=stack),
            bits(i for i in live if s.bet and s.paid[i]==s.bet),bits(i for i in range(8) if s.bounds(i) is not None),
            bisect_right((20000,35000,50000),stack+hero_commit),
            bisect_right((1600,4800,12800,32000),pot),
            bisect_right((1,2,4,8,16),2*min(stack,max((s.stacks[i] for i in others),default=0))//pot),
            bisect_right((1,15,35,65,110),100*current//pot),bisect_right((1,2,3),4*hero_commit//pot),
            ((hero_commit>biggest)-(hero_commit<biggest))%256]
    h=0x934dfb6437c258bf
    for byte in [*prefix,*menu_tags(s,actions,sizing)]:
        h=((h^byte)*0x100000001b3)&public.MASK
    return h


def coarse_key(s,actions,sizing):
    a=s.actor
    preflop=s.street==0
    first=(s.button+(4 if preflop else 1))%8
    later=sum((seat-first)%8>(a-first)%8 for seat in s.live if seat!=a and s.stacks[seat])
    position=(0 if not later else 1 if preflop and (a-s.button)%8 in (1,2) else 3 if later==1 else 2)
    live_count=len(s.live)
    pot=sum(s.total)
    effective=min(s.stacks[a],max((s.stacks[i] for i in s.live if i!=a),default=0))
    price=min(s.to_call(),s.stacks[a])
    prefix=[s.street,0 if live_count==2 else 1 if live_count<=4 else 2,position,
            int(s.initial[a]>=20000)+int(s.initial[a]>=40000) if preflop else 0,
            int(effective>pot)+int(effective>4*pot),
            0 if not price else 1 if price*5<=pot+price else 2 if price*3<=pot+price else 3,
            int(any(not s.stacks[i] for i in s.live if i!=a)),min(s.raises,2) if preflop else 0]
    h=0x4190365d589cf037
    for byte in [*prefix,*menu_tags(s,actions,sizing)]:
        h=((h^byte)*0x100000001b3)&public.MASK
    return h


def disk_witnesses(path,wanted):
    """Independently scan PLBP4's 18-byte index rows; read only the requested i32 weights."""
    import numpy as np
    keys=np.array(list(wanted),dtype="<u8")
    dtype=np.dtype([("key","<u8"),("offset","<u8"),("count","u1"),("has_avg","u1")])
    with Path(path).open("rb") as f:
        magic,rows,slots=struct.unpack("<8sQQ",f.read(24))
        check(magic==b"PLBP4\x00\x00\x00" and Path(path).stat().st_size==24+18*rows+slots*4,"unexpected export layout")
        found={}
        for start in range(0,rows,65536):
            block=np.fromfile(f,dtype,count=min(65536,rows-start))
            for rec in block[np.isin(block["key"],keys)]:
                key=int(rec["key"])
                check(key not in found,"duplicate infoset in policy artifact")
                found[key]=(int(rec["offset"]),int(rec["count"]))
        for key,weights in wanted.items():
            entry=found.get(key)
            if entry is None:
                check(weights is None,"positive/empty native lookup missing from independent export index")
            else:
                offset,count=entry
                check(weights is not None and len(weights)==count and offset+count<=slots,"export row shape mismatch")
                f.seek(24+rows*18+offset*4)
                check(list(struct.unpack("<"+"i"*count,f.read(4*count)))==weights,"native weights differ from export")
    return len(wanted)


def learned_index(w,n,u):
    weights=w["weights"]
    if weights is None:
        check(w["source"]==2,"missing learned export row source")
        return int(u*n)
    check(len(weights)==n and all(type(x) is int and x>=0 for x in weights),"invalid exported legal weights")
    if not any(weights):
        check(w["source"]==1,"empty learned export row source")
        return int(u*n)
    check(w["source"]==0,"positive learned export row source")
    total=0.
    for x in weights:
        total=f32(total+f32(x))
    probs=[f32(f32(x)/total) for x in weights]
    return public.sample(probs,u)


def trace(hand,seed,c,field,hero,arm,stacks,sizing,net,rake,wanted,version="zoom8-mixed-depth-v1"):
    d=deck(seed,c)
    s=state_ref.State(d,7,stacks)
    counts=[[0]*4 for _ in range(8)]
    visits=[[0]*3 for _ in range(4)]
    observations={x["step"]:x for x in hand["hero"]}
    last_street=None
    for step,index in enumerate(hand["path"]):
        check(not s.terminal,"action after terminal")
        actor,street=s.actor,s.street
        actions=menu(s,sizing)
        u=draw(seed,c,field,hero,actor,street,counts[actor][street])
        counts[actor][street]+=1
        if actor!=hero:
            expected=opponent(field,s,actions,u)
        elif arm=="fold":
            expected=0
        elif arm=="uniform":
            expected=int(u*len(actions))
        else:
            w=observations.pop(step)
            lookup={"zoom8-mixed-depth-v1":public_key,"zoom8-mixed-depth-v2":coarse_key}[version]
            key=lookup(s,actions,sizing)
            check(key==w["key"],"native lookup public key differs")
            b=w["bucket"]
            if s.street==0:
                check(b==public.deal_classes(seed,c)[hero][2],"private preflop bucket differs")
            else:
                check(type(b) is int and 0<=b<200,"invalid postflop bucket")
            index_key=public.scramble(key^(((b+1)*public.GOLDEN)&public.MASK))|1
            check(index_key not in wanted or wanted[index_key]==w["weights"],"conflicting model witnesses")
            wanted[index_key]=w["weights"]
            expected=learned_index(w,len(actions),u)
            visits[street][w["source"]]+=1
        check(type(index) is int and index==expected and 0<=index<len(actions),"different policy choice in public action replay")
        s.apply(actions[index])
        last_street=street
    check(s.terminal and not observations and last_street is not None,"terminal or Hero witness mismatch")
    flop_seen=len(s.live)>1 or last_street>0
    oracle=math_ref.settle(s.total,s.folded,s.holes,d[16:21],7,500,2000,False,flop_seen)
    check(oracle["utilities"]==hand["net_all"] and oracle["utilities"][hero]==net and
          oracle["rake"]==rake,"independent mixed-stack settlement disagrees")
    return visits
