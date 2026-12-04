"""Create engineering fixtures and a fresh diagnostic schedule without changing any official result."""
import hashlib
import json
from pathlib import Path
import random
import sys


HERE=Path(__file__).resolve().parent
GENERATED=HERE.parent/"generated"
OUT=GENERATED/HERE.name
sys.path.insert(0,str(HERE.parent/"zoom8-mixed-holdout-v1"))
import reference as ref


def read(path): return json.loads(path.read_bytes())


def put(path,obj):
    with path.open("x",encoding="utf-8") as f: json.dump(obj,f,separators=(",",":"))


def fixtures(sizing):
    cases=[]
    stacks=[40000]*8
    stacks[4]=10000
    # Hero seat 4 has one pair. Seats 3 and 4 reach the flop after a 44.75BB 4-bet.
    fixed={8:48,9:49,16:0,17:22,18:30}
    remaining=iter(c for c in range(52) if c not in fixed.values())
    deck=[fixed[i] if i in fixed else next(remaining) for i in range(52)]
    state=ref.state_ref.State(deck,7,stacks)
    path=[]
    def take(action):
        menu=ref.menu(state,sizing)
        i=menu.index(action)
        state.apply(menu[i]);path.append(i)
    take({"kind":"raise","to":1200})
    take({"kind":"raise","to":4300})
    for _ in range(6):take({"kind":"fold"})
    take({"kind":"raise","to":8950})
    take({"kind":"call"})
    take({"kind":"raise","to":31050})
    assert state.actor==4 and state.to_call()==31050 and state.stacks[4]==1050
    cases.append(dict(id="eligible_sidepot_price",stacks=stacks,deck=deck,prefix=path))
    changed=deck.copy()
    for q,w in [(0,25),(6,20),(7,42),(19,51)]:changed[q],changed[w]=changed[w],changed[q]
    cases.append(dict(id="hidden_and_future_permutation",stacks=stacks,deck=changed,prefix=path))
    # Unopened preflop, keep all visible cards/ranks constant at every targeted pocket pair.
    for rank in range(13):
        h=[4*rank,4*rank+1]
        other=iter(c for c in range(52) if c not in h)
        d=[h[i-6] if i in (6,7) else next(other) for i in range(52)]
        cases.append(dict(id=f"pair_{rank}",stacks=stacks,deck=d,prefix=[]))
    return cases


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    base=GENERATED/"zoom8-mixed-holdout-v2"
    original=read(base/"freeze.json")
    count=read(base/"confirm.scores.json")["total_deals"]
    mirror=dict(original,audit_confirm_count=count)
    put(OUT/"mirror-config.json",mirror)
    put(OUT/"fixtures.json",fixtures(original["sizing"]))
    domain="eightzoom/opponent-call-price-audit-v1/frozen-4096/"
    seed=lambda label:int.from_bytes(hashlib.sha256((domain+label).encode()).digest()[:8],"big")
    deck_seed=seed("decks")
    rng=random.Random(seed("stacks"))
    old,oldroots=set(),set()
    for name in ("zoom8-mixed-holdout-v1","zoom8-mixed-holdout-v2","zoom8-mixed-v2-street-attribution",
                 "zoom8-mixed-bank-judge-v3","zoom8-mixed-rank-scale-v1"):
        for f in (GENERATED/name/"dev.json",GENERATED/name/"confirm.json"):
            if f.is_file():
                obj=read(f)
                old.update(tuple(sorted(v)) for v in obj["stacks"])
                oldroots.update(obj["deck_seed"]^ref.mix(i) for i in range(len(obj["stacks"])))
    rows=[[rng.randint(10000,60000) for _ in range(8)] for _ in range(4096)]
    unique={tuple(sorted(v)) for v in rows}
    assert len(unique)==4096 and not unique&old
    assert not oldroots & {deck_seed^ref.mix(i) for i in range(4096)}
    layout=dict(phase="dev",deck_seed=deck_seed,stacks=rows)
    put(OUT/"dev.json",layout)
    fresh=dict(original,layouts_sha256={"dev":hashlib.sha256((OUT/"dev.json").read_bytes()).hexdigest()})
    put(OUT/"fresh-freeze.json",fresh)
    return OUT


if __name__=="__main__":
    print(prepare())
