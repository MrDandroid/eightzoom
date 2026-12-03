"""New development-only mixed-stack cards and layouts; all trained models are frozen."""
from pathlib import Path
import hashlib
import json
import random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=HERE.parent/"generated"/HERE.name
V1=HERE.parent/"zoom8-mixed-holdout-v1"
V2=HERE.parent/"zoom8-mixed-holdout-v2"
FIELDS=["rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag"]
SEEDS=[11,22,33]
N=768

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes())

def check(ok,why):
    if not ok:
        raise ValueError(why)

def publish(path,data):
    path=Path(path)
    if path.exists():
        check(read(path)==data,"existing data differ: "+str(path));return
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
        f.write("\n")

def mix(x):
    mask=(1<<64)-1
    n=(x+0x9e3779b97f4a7c15)&mask
    n=((n^(n>>30))*0xbf58476d1ce4e5b9)&mask
    n=((n^(n>>27))*0x94d049bb133111eb)&mask
    return n^(n>>31)

def domain(tag):
    return int.from_bytes(hashlib.sha256(f"eightzoom/50-300/mixed-candidate-v2/new-development-streets/v1/{tag}".encode()).digest()[:8],"big")

def prepare(out=BASE):
    out.mkdir(parents=True,exist_ok=True)
    old=read(HERE.parent/"zoom8-rank-loss-attribution-v1/freeze.json")
    old_roots={int(seed)^mix(c) for seed,count in old["excluded_prior_schedules"].items() for c in range(count)}
    for p in ("replay","fresh"):
        old_roots.update(old[p+"_deck_seed"]^mix(c) for c in range(old[p+"_clusters"]))
    seen=set()
    dependencies={}
    for directory in (V1,V2):
        freeze=read(directory/"receipts/freeze.json")
        base=HERE.parent/"generated"/directory.name
        for p in ("dev","confirm"):
            path=base/(p+".json")
            dependencies[str(path)]=digest=sha(path)
            check(digest==freeze["layouts_sha256"][p],"incorrect previous reserve checksum")
            schedule=read(path)
            for i,v in enumerate(schedule["stacks"]):
                seen.add(tuple(sorted(v)))
                old_roots.add(schedule["deck_seed"]^mix(i))
    old_count=len(seen)
    rng=random.Random(domain("layouts"))
    stacks=[]
    deck_seed=domain("decks")
    for i in range(N):
        v=[rng.randint(10000,60000) for _ in range(8)]
        key=tuple(sorted(v))
        check(key not in seen and deck_seed^mix(i) not in old_roots,"development overlap")
        seen.add(key)
        stacks.append(v)
    layout=dict(format="eightzoom-mixed-diagnostic-layouts-v1",phase="dev",deck_seed=deck_seed,
                stratum="iid_original_BB_ticks_50_to_300",stacks=stacks)
    publish(out/"dev.json",layout)
    meta={k:freeze[k] for k in ("game","sizing","buckets","bucket_hashes","early_iteration","late_iteration")}
    models={k:val for k,val in freeze["models"].items() if k.startswith(("early-","late-"))}
    obj=dict(version=HERE.name,**meta,models=models,seeds=SEEDS,fields=FIELDS,dev_deals=N,deck_seed=deck_seed,
        layouts_sha256={"dev":sha(out/"dev.json")},excluded_reserved_orbits=old_count,prior_schedules_sha256=dependencies,
        native_judge_sha256="99b3a73b37e7121085ed3dbedb65ba83d4def00c9379ab670a240c6a9b8ae81e",
        archived_v2_verdict_sha256=sha(V2/"receipts/verdict.json"),
        street_factors=["preflop","flop","turn","river"],
        preflop_factors=["shove_vs_nonallin_raise","other_shove_difference","other_both_matched","other_with_unsupported"],
        first_arm="First differing sampled preflop action replaced by late. Further preflop uses early, every postflop decision uses late. Baseline street-14. Contributions grouped by first visible prior price context and selected action direction. No difference gets null context and zero delta.",
        contrasts="All 16 early/late street coalitions. All 16 preflop action-type coalitions under early vs late postflop. Preregistered order is by bit index. Rotations and the three fixed seeds/fields stay within each iid deal cluster. Shapley credits describe replacing stages, conditional on the synthetic fields; overlap across replacement experiments never added.",
        inference="Development only. No blind or candidate selection authorization. Report point estimates, paired intervals and pooled/field results. Values of two different raise sizes, direction changes involving shoves, and unsupported-vs-matched states identified from common public state/coin. No field identifier enters model choice.",
        resources="No training, checkpoint updates, source-model tuning or additional blind evaluation.")
    publish(out/"freeze.json",obj)
    return obj

if __name__=="__main__":
    prepare()
    print(sha(BASE/"freeze.json"))
