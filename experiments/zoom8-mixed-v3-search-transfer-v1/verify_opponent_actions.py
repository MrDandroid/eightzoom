"""Independent public-observation replay of all three opposition policies on four fixed clusters."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse
import json
import sys

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
DATA=EXP/"generated"/HERE.name
sys.path.insert(0,str(EXP/"zoom8-mixed-holdout-v1"))
import reference as ref

SOURCES=("sampled_equity_utility","draw_potential_ladder","initiative_pressure_mix")
MASK=(1<<64)-1


@lru_cache(maxsize=8192)
def share(hole,board,others):
    def bits(cards):
        return sum(1 << (16*(c%4)+c//4) for c in cards)
    def rotate(x,k):
        return ((x<<k)&MASK)|(x>>(64-k))
    state=rotate(bits(hole),11)^bits(board)^rotate(others,43)^0xefd9c59441824272
    available=[x for x in range(52) if x not in (*hole,*board)]
    need=5-len(board)
    scores=[]
    for _ in range(32):
        for i in range(need+others*2):
            random=ref.mix(state)
            state=(state+0x9e3779b97f4a7c15)&MASK
            j=i+(random*(len(available)-i)>>64)
            available[i],available[j]=available[j],available[i]
        river=(*board,*available[:need])
        hero=ref.math_ref.rank7((*hole,*river))
        rest=[ref.math_ref.rank7((*available[need+i:need+i+2],*river)) for i in range(0,others*2,2)]
        scores.append(0 if max(rest)>hero else 1/(1+rest.count(hero)))
    return sum(scores)/len(scores)


def decide(field,h,b,behind,live,raises,cost,pot,spent,effective,menu,u):
    lo,hi=sorted(x//4 for x in h)
    suited=h[0]%4==h[1]%4
    cc=next(i for i,a in enumerate(menu) if a["kind"]=="call")
    raise_ids=[i for i,a in enumerate(menu) if a["kind"]=="raise"]
    small=raise_ids[0] if raise_ids else cc
    large=raise_ids[min(1,len(raise_ids)-1)] if raise_ids else cc
    if field==0:
        others=min(live-1,1+behind//3) if not b else min(live-1,4)
        hole=(4*hi,4*lo+int(not suited)) if not b else h
        eq=share(hole,b,others)
        eq*= (1 if len(b)==5 else .83+.12/(1+behind))*(1-.06*min(raises,3))
        ev=[]
        for a in menu:
            if a["kind"]=="fold": ev.append(0.)
            elif a["kind"]=="call": ev.append(eq*(pot+cost)-cost)
            else:
                add=min(a["to"]-spent,effective)
                extra=max(0,add-cost)
                frac=extra/(pot+cost)
                folds=(frac/(frac+1.7))**others
                called=eq**(1+1.1*min(5,frac))
                ev.append(folds*pot+(1-folds)*(called*(pot+add+extra)-add))
        return cc if ev[cc]==max(ev) else ev.index(max(ev))
    late=behind<=1
    paired=hi==lo
    blocker=hi>=11
    if not b:
        if field==1:
            premium=paired and hi>=8 or hi==12 and lo>=10
            playable=paired or lo>=8 or suited and (hi==12 or hi-lo<=2) or behind<=2 and hi>=10 and lo>=5
            return small if premium and (raises<2 or paired) else cc if playable and (raises<2 or premium) else 0
        good=lo>=9 or paired and hi>=6 or hi==12 and lo>=7
        connected=suited and (hi-lo<=3 or blocker) or paired
        aggro=(.80 if good else .46 if late and (blocker or connected) else .18 if connected else .03) if raises==0 else (
               .33 if good else .13 if raises==1 and late and blocker else .015)
        cont=.98 if good else (.78 if raises<=1 else .28) if connected else .48 if (late or blocker) and raises<=1 else .16
        return (large if raises and good else small) if u<aggro else cc if u<cont else 0
    board_ranks=[x//4 for x in b]
    top=max(board_ranks)
    category=ref.math_ref.rank_cards((*h,*b))[0]
    private_pair=lo in board_ranks or hi in board_ranks
    if field==2:
        nut=any(x//4==12 and sum(c%4==x%4 for c in b)>=2 for x in h)
        polar=category>=3 or nut
        if not cost:
            bias=.20 if polar else .12 if (paired or private_pair) and hi>=top else .06 if blocker else 0.
            chance=((.57 if late else .27)+bias)/(1+.17*max(0,live-2))
            return (large if polar else small) if u<chance else cc
        r=.54 if category>=3 else .24 if nut and raises<2 else .11 if blocker and late and raises<2 else .025
        defend=.98 if category>=3 else .88 if (paired or private_pair) else .76 if nut else .53 if late else .35
        return (large if polar else small) if u<r else cc if u<defend-cost/(pot+cost)*(.06 if polar else .62) else 0
    hand_rank=ref.math_ref.rank_cards((*b,*h))
    plays_board=len(b)==5 and hand_rank==ref.math_ref.rank_cards(b)
    tier=(0 if plays_board else 3 if (category>=4 or category==3 and max(Counter(board_ranks).values())<3
                                  or category==2 and lo in board_ranks and hi in board_ranks)
          else 2 if (paired and hi>=top or top in (lo,hi)) else 1 if paired or private_pair else 0)
    run_outs=set()
    flush=False
    if len(b)<5:
        seen=set(board_ranks)
        combined=seen|{lo,hi}
        for run in [{12,0,1,2,3},*(set(range(i,i+5)) for i in range(9))]:
            if len(run-combined)==1 and (combined-seen)&run: run_outs.update(run-combined)
        flush=any(sum(c%4==x%4 for c in (*h,*b))==4 for x in h)
    outs=(9+len(run_outs)*3) if flush else 4*len(run_outs)
    odds=cost/(pot+cost)
    draw=1-(1-outs/46)**(5-len(b))
    if tier==3: return large if u<(.58 if cost else .77) else cc
    if tier==2: return small if not cost and u<.46 else cc if odds<.42+.08*draw else 0
    if not cost: return small if outs>=8 and u<.33 else cc
    return cc if odds<=draw+(.21 if tier else .025) else 0


def run(phase,stage):
    read=lambda path:json.loads(path.read_bytes())
    schedule=read(DATA/f"{phase}.json")
    sizing=read(EXP/"generated/mixed-v3-desktop-16m-review-v1/selfmatch/late-11.json")["sizing"]
    counts=Counter()
    for p in sorted((DATA/stage).glob("seed-*/hands.jsonl")):
        with p.open("rb") as f:
            for line in f:
                hand=json.loads(line)
                c=hand["cluster"]
                if c>=4: break
                field=SOURCES.index(hand["source"])
                hero=hand["hero"]
                deck=ref.deck(schedule["deck_seed"],c)
                for arm in ("a","b","c"):
                    st=ref.state_ref.State(deck,7,schedule["stacks"][c])
                    ordinals=Counter()
                    for i in hand[f"audit_{arm}_path"]:
                        pos,street=st.actor,st.street
                        menu=ref.menu(st,sizing)
                        if pos!=hero:
                            u=ref.draw(schedule["deck_seed"],c,field,hero,pos,street,ordinals[pos,street])
                            opp=[n for n in st.live if n!=pos]
                            first=(st.button+(1 if st.board else 4))%8
                            behind=sum(bool(st.stacks[n]) and (n-first)%8>(pos-first)%8 for n in opp)
                            cost=min(st.stacks[pos],st.to_call())
                            effective=min(st.stacks[pos],max(0,max(st.stacks[n]+st.paid[n] for n in opp)-st.paid[pos]))
                            expected=decide(field,tuple(st.holes[pos]),tuple(st.board),behind,len(st.live),st.raises,
                                            cost,sum(st.total),st.paid[pos],effective,menu,u)
                            if expected!=i: raise ValueError((hand["source"],p.name,c,hero,pos,street,expected,i))
                            counts[hand["source"]]+=1
                        ordinals[pos,street]+=1
                        st.apply(menu[i])
    if not all(counts[k]>0 for k in SOURCES): raise ValueError("incomplete opponent coverage")
    result=dict(fixed_clusters=4,actions=dict(counts),total=sum(counts.values()))
    target=DATA/f"{phase}-opponent-replay.json"
    with target.open("x",encoding="utf8",newline="\n") as f: json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","confirm"))
    p.add_argument("stage")
    a=p.parse_args()
    run(a.phase,a.stage)
