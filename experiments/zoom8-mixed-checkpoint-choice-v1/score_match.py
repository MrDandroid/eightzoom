"""Compare trained mixed-stack blueprints with all matched seats and versions paired by deal."""
import argparse
import hashlib
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "generated" / HERE.name
SEEDS = (11, 22, 33)
VERSIONS = ("v2", "v3")
CYCLE = ("iid", "iid", "interior", "boundary")
BB = 200
Z = 1.959963984540054
Z_TWO = 2.241402727604947
PROTOCOL_SHA = "90c768456dc8359d592cfebb5d305646594c67d4a3e6faffe20701e8a6b463f9"
ENCOUNTERS = [(hero, opponent, version) for hero, opponent in permutations(SEEDS, 2) for version in VERSIONS]
POLICIES = [(*key, subject) for key, subject in product(ENCOUNTERS, VERSIONS)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def interval(rates):
    rates = np.asarray(rates, dtype=np.float64)
    require(rates.ndim == 1 and len(rates) >= 2 and np.isfinite(rates).all(), "two or more finite deal rates required")
    mean = float(rates.mean())
    se = float(rates.std(ddof=1)/np.sqrt(len(rates)))
    return dict(bb100=mean, se_bb100=se, paired95=[mean-Z*se, mean+Z*se])


def read_focal(path, stacks):
    """Validate every seat net, then retain the singleton's eight outcome ticks per deal."""
    expected = len(stacks)*8*9*4
    require(path.stat().st_size == expected, f"ledger size mismatch: {path}")
    ledger = np.memmap(path, mode="r", dtype="<i4", shape=(len(stacks),8,9))
    focal = np.empty((len(stacks),8), dtype=np.int32)
    seats = np.arange(8)
    for a in range(0,len(stacks),4096):
        b = min(a+4096,len(stacks))
        net, rake = ledger[a:b,:,:8], ledger[a:b,:,8]
        start = stacks[a:b,None,:]
        require(np.all(net>=-start) and np.all(net<=start.sum(axis=2,keepdims=True)-start),
                f"seat payout exceeds actual mixed-stack bound: {path}")
        require(rake.min() >= 0 and rake.max() <= 10*BB, f"invalid rake: {path}")
        require(np.all(net.sum(axis=2,dtype=np.int64)+rake==0), f"chip conservation failure: {path}")
        focal[a:b] = net[:,seats,seats]
    return focal


def read_support(path, count):
    """Sidecar counters cover all scheduled layouts; payoffs have separate stratum labels."""
    with path.open("rb") as stream:
        rows = [json.loads(line) for line in stream]
    last = rows[-1]
    require(last["type"]=="summary" and last["complete_hands"]==count and
            last["illegal"]==0 and last["settlement_errors"]==0,"incomplete or invalid match sidecar")
    support = np.asarray(last["support"])
    require(support.shape==(2,4,3) and support.dtype.kind in "iu" and support.min()>=0,
            "invalid action source counts")
    return support


def expected_shortfall(ticks):
    """Exact lower tenth, fractional cutoff; influence in BB per independent layout."""
    n = ticks.size
    flat = ticks.ravel().copy()
    whole, remainder = divmod(n, 10)
    flat.partition(whole)
    cutoff = int(flat[whole])
    whole_ticks = int(flat[:whole].sum(dtype=np.int64))
    cvar = (10*whole_ticks+remainder*cutoff)/(n*BB)
    worst = (whole_ticks+bool(remainder)*cutoff)/((whole+bool(remainder))*BB)
    influence = (10/BB)*np.minimum(ticks,cutoff).mean(axis=1)
    return dict(cvar10_bb=cvar, worst10_mean_bb=worst, worst_hand_bb=float(flat.min()/BB),
                quantile_bb=cutoff/BB), influence


def summarize(cells, keys):
    """cells for one stratum contain [deal, physical focal seat] for every ordered pairing."""
    level, tail, influence = {}, {}, {}
    for version in VERSIONS:
        sample = np.concatenate([cells[(*k,version)] for k in keys],axis=1)
        level[version] = sample.mean(axis=1)*(100/BB)
        tail[version], influence[version] = expected_shortfall(sample)
    change = tail["v3"]["cvar10_bb"]-tail["v2"]["cvar10_bb"]
    paired = influence["v3"]-influence["v2"]
    se = float(paired.std(ddof=1)/np.sqrt(len(paired)))
    tail.update(delta_cvar10_bb=change,se_bb=se,paired95=[change-Z*se,change+Z*se])
    return dict(v2=interval(level["v2"]),v3=interval(level["v3"]),delta=interval(level["v3"]-level["v2"]),
                tail=tail)


def depths(cells, stacks):
    # The number of eligible seats varies between layouts. Intervals use a
    # ratio influence term per layout, retaining the eight seats' dependence.
    n=len(stacks)
    diff = np.zeros(stacks.shape,dtype=np.int64)
    for key in ENCOUNTERS:
        diff += cells[(*key,"v3")]-cells[(*key,"v2")]
    diff = diff*(100/(BB*len(ENCOUNTERS)))
    result={}
    for name,mask in (("50_to_under_100",stacks<100*BB),("100_to_under_200",(stacks>=100*BB)&(stacks<200*BB)),
                      ("200_to_300",stacks>=200*BB)):
        seats=mask.sum(axis=1)
        count=int(seats.sum())
        require(count>0, f"empty stack bin: {name}")
        gains=(diff*mask).sum(axis=1)
        mean=float(gains.sum()/count)
        se=float(((gains-mean*seats)/seats.mean()).std(ddof=1)/np.sqrt(n))
        result[name]=dict(focal_seat_layouts=count,bb100=mean,se_bb100=se,paired95=[mean-Z*se,mean+Z*se])
    return result


def summarize_stratum(cells, stacks):
    def group(pred):
        return summarize(cells,[key for key in ENCOUNTERS if pred(*key)])
    versions={version:group(lambda h,o,v:v==version) for version in VERSIONS}
    for x in versions.values():
        delta=x["delta"]
        half=Z_TWO*delta["se_bb100"]
        delta["simultaneous95"]=[delta["bb100"]-half,delta["bb100"]+half]
    return dict(deals=len(stacks),overall=summarize(cells,ENCOUNTERS),
        by_focal_seed={str(seed):group(lambda h,o,v:h==seed) for seed in SEEDS},
        by_opponent_seed={str(seed):group(lambda h,o,v:o==seed) for seed in SEEDS},
        by_opponent_version=versions,
        by_seed_pair={f"seed{h}-vs{o}":group(lambda a,b,v:(a,b)==(h,o)) for h,o in permutations(SEEDS,2)},
        by_encounter={f"seed{h}-vs{o}-{v}":summarize(cells,[(h,o,v)]) for h,o,v in ENCOUNTERS},
        by_hero_stack=depths(cells,stacks))


def decide(scopes):
    iid=scopes["iid"]
    ci=iid["overall"]["delta"]["paired95"]
    seed_gains=[v["delta"]["bb100"] for v in iid["by_focal_seed"].values()]
    opposing=[k for k,v in iid["by_opponent_version"].items() if v["delta"]["simultaneous95"][1]<0]
    stress=[tag for tag in ("interior","boundary") if scopes[tag]["overall"]["delta"]["paired95"][1]<0]
    tail_harm=iid["overall"]["tail"]["paired95"][1]<0
    evidence=dict(primary_paired95=ci,positive_seeds=sum(x>0 for x in seed_gains),
                  negative_seeds=sum(x<0 for x in seed_gains),adverse_opponent_versions=opposing,
                  adverse_stack_domains=stress,credible_iid_tail_harm=tail_harm)
    if ci[1]<0:
        evidence["v3_opponent_version_reversals"]=[
            k for k,v in iid["by_opponent_version"].items() if v["delta"]["simultaneous95"][0]>0]
        evidence["v3_stress_reversals"]=[
            tag for tag in ("interior","boundary") if scopes[tag]["overall"]["delta"]["paired95"][0]>0]
        evidence["v3_credible_tail_improvement"]=iid["overall"]["tail"]["paired95"][0]>0
    if ci[0]>0 and evidence["positive_seeds"]>=2 and not opposing and not stress and not tail_harm:
        return dict(selected="V3",verdict="V3_ADVANTAGE",evidence=evidence)
    if ci[1]<0 and evidence["negative_seeds"]>=2:
        return dict(selected="V2",verdict="V2_ADVANTAGE",evidence=evidence)
    return dict(selected="V2",verdict="INCONCLUSIVE_OR_MIXED",evidence=evidence)


def score(root):
    p=HERE/"protocol.json"
    receipt_path=root/"judge-complete.json"
    manifest=json.loads(receipt_path.read_bytes())
    require(digest(p)==PROTOCOL_SHA==manifest["protocol_sha256"] and manifest["accepted"],"frozen protocol mismatch")
    p=json.loads(p.read_bytes())
    schedule_path=root/"confirm.json"
    layout=json.loads(schedule_path.read_bytes())
    sh=digest(schedule_path)
    require(sh==manifest["schedule_sha256"] and tuple(layout["stratum_cycle"])==CYCLE and
            layout["deck_seed"]==p["evaluation"]["deck_seed"], "wrong frozen schedule")
    n=p["evaluation"]["clusters"]
    stacks=np.asarray(layout["stacks"])
    require(stacks.shape==(n,8) and stacks.dtype.kind in "ui" and stacks.min()>=50*BB
            and stacks.max()<=300*BB,"invalid mixed starting stacks")
    labels={k:f"seed{k[0]}-vs{k[1]}-{k[2]}-{k[3]}" for k in POLICIES}
    require(set(labels.values())==set(manifest["raw_sha256"])==set(manifest["trace_sha256"])
            and manifest["complete_hands"]==24*n*8,
            "missing or unexpected matchup tables")
    cells={}
    support={v:np.zeros((4,3),dtype=np.int64) for v in VERSIONS}
    for k,label in labels.items():
        path=root/"raw"/(label+".bin")
        require(digest(path)==manifest["raw_sha256"][label],f"raw digest mismatch: {label}")
        cells[k]=read_focal(path,stacks)
        trace=path.with_suffix(".trace.jsonl")
        require(digest(trace)==manifest["trace_sha256"][label],f"witness digest mismatch: {label}")
        support[k[3]]+=read_support(trace, n*8)[1]
    tags=np.array([CYCLE[i%len(CYCLE)] for i in range(n)])
    scopes={}
    for tag in dict.fromkeys(CYCLE):
        selected=tags==tag
        scopes[tag]=summarize_stratum({k:v[selected] for k,v in cells.items()},stacks[selected])
    return dict(protocol_sha256=PROTOCOL_SHA,schedule_sha256=sh,receipt_sha256=digest(receipt_path),
                judge_sha256=manifest["exe_sha256"],raw_sha256=manifest["raw_sha256"],
                independent_deal_clusters=n,complete_table_hands=n*8*24,scopes=scopes,decision=decide(scopes),
                focal_support_all_stack_domains={v:{street:dict(zip(("hit","empty","missing"),map(int,row)))
                    for street,row in zip(("preflop","flop","turn","river"),matrix)} for v,matrix in support.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--output",type=Path,default=HERE/"result.json")
    a=parser.parse_args()
    result=score(a.data)
    encoded=json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n"
    if a.output.exists():
        require(a.output.read_text(encoding="utf8")==encoded,"score changed")
    else:
        with a.output.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(encoded)
    print(result["decision"], flush=True)
