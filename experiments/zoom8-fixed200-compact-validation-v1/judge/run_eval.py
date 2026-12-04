"""Bind immutable policies and collect all fixed 200BB matched arm ledgers serially."""
import argparse
import json
from pathlib import Path
import sys
import time
from build import HERE,ROOT,EXE

V1=ROOT/"experiments/zoom8-mixed-holdout-v1"
sys.path.insert(0,str(V1))
from protocol import read,sha,publish,check
from run import execute

BASE=ROOT/"experiments/generated/zoom8-fixed200-compact-validation-v1"
PROTOCOL=HERE.parent/"protocol.json"
PROTOCOL_SHA="2cb3051dd14a27c35f80082b8ecbc6d50facbe2ab7227f1cf5eb42acdf028c48"
OLD=ROOT/"experiments/zoom8-rank-loss-attribution-v1/freeze.json"
COMPACT=ROOT/"experiments/generated/zoom8-fixed200-compact-training-v1/bind.json"


def bind(out,legacy_only):
    check(sha(PROTOCOL)==PROTOCOL_SHA,"wrong fixed 200BB preregistration")
    family=read(OLD)
    training={} if legacy_only else read(COMPACT)
    baseline=read(ROOT/"experiments/zoom8-mixed-holdout-v2/receipts/freeze.json")
    control=read(PROTOCOL)["evaluation"]
    common=dict(protocol=str(PROTOCOL),protocol_sha256=PROTOCOL_SHA,buckets=family["buckets"],
        bucket_hashes=baseline["bucket_hashes"],game=family["config"]["game"],sizing=family["config"]["sizing"])
    check(common["game"]["stacks"]==[40000]*8 and common["game"]["cap_bb"]==10,"wrong comparison rules")
    buckets=Path(common["buckets"])
    check(all(sha(buckets/k)==v for k,v in common["bucket_hashes"].items()),"bucketing mismatch")
    arms={"fold":dict(**common,arm="fold",family="fold",stage=0,training_seed=0,model=None,model_sha256=None)}
    for row in family["models"]:
        stage=row["stage"];seed=row["seed"]
        for name in (("old",) if legacy_only else ("old","new")):
            arm=f"{name}-{stage}-{seed}"
            if name=="old":
                file=Path(row["manifest"]);digest=row["sha256"]
                meta=read(file)
                check(meta["seed"]==seed and meta["completed_boundary"]==stage and meta["game"]==common["game"]
                      and meta["sizing"]==common["sizing"],"old rules or endpoint mismatch")
                specific=dict(reference=row["reference_file"],reference_sha256=row["reference_sha256"])
            else:
                m=training["seeds"][str(seed)]
                ck=("early" if stage==500000 else "late")
                file=Path(m[ck])
                config_path=Path(m["config"]);config=read(config_path)
                side_file=Path(str(file)+".export.json");side=read(side_file)
                marker_dir=Path(side["source"]);marker=read(marker_dir/"complete.json")
                check(side["rules"]==marker["rules"]==config["format"]=="zoom8-fixed-200bb-compact-v2" and
                      config["game"]==common["game"] and config["sizing"]==common["sizing"] and
                      config["planned_iterations"]==1000000 and config["mixed_depth"]["sampler"]=="fixed-200bb-eight-seats-v1" and
                      side["seed"]==marker["seed"]==config["seed"]==seed and side["iteration"]==marker["iteration"]==stage and
                      side["bucket_hashes"]==marker["bucket_hashes"]==config["bucket_hashes"]==common["bucket_hashes"] and
                      side["mode"]=="average_or_uniform" and marker["snapshot_count"]==(32 if stage==500000 else 64) and
                      side["config_sha256"]==marker["config_sha256"]==sha(config_path) and
                      side["checkpoint_sha256"]==marker["checkpoint_sha256"]==sha(marker_dir/"blueprint.bin") and
                      side["snapshot_sha256"]==marker["snapshot_sha256"]==sha(marker_dir/"snapshots.sum"),
                      "candidate checkpoint, bucket, rule, amount or averaging mismatch")
                digest=side["policy_sha256"]
                specific=dict(export_sha256=sha(side_file),config_sha256=sha(config_path),marker_sha256=sha(marker_dir/"complete.json"))
            check(sha(file)==digest,"model digest changed")
            arms[arm]=dict(**common,arm=arm,family=name,training_seed=seed,stage=stage,model=str(file),
                           model_sha256=digest,**specific)
    specs=out/"specs";specs.mkdir(exist_ok=True,parents=True)
    for a,spec in arms.items():
        publish(specs/(a+".json"),spec)
    publish(out/("judge-binding-old.json" if legacy_only else "judge-binding.json"),dict(protocol_sha256=PROTOCOL_SHA,judge_sha256=sha(EXE),
        prior_freeze_sha256=sha(OLD),training_bind_sha256=None if legacy_only else sha(COMPACT),formal_deck=control,arm_specs={
            a:sha(specs/(a+".json")) for a in arms}))
    return arms


def parity(spec,path):
    source=Path(spec["reference"])
    check(sha(source)==spec["reference_sha256"],"original full-hand reference changed")
    fields=read(PROTOCOL)["evaluation"]["fields"]
    reference={}
    with source.open("rb") as f:
        for line in f:
            r=json.loads(line)
            if r["type"]=="cluster" and r["cluster"]<32:
                i=fields.index(r["field"])
                reference[r["cluster"],i]=(r["returns_ticks"],r["rake_ticks"])
    with path.open("rb") as f:
        h=json.loads(next(f))
        check(h["deck_seed"]==15413238842335260825 and h["clusters"]==32 and h["model_sha256"]==spec["model_sha256"],
              "historical parity identity")
        n=0
        for line in f:
            r=json.loads(line)
            if r["type"]=="cluster":
                check(reference.pop((r["cluster"],r["field"]),None)==(r["net"],r["rake"]),
                      "old policy payoff or rake disagrees with previous official native replay")
                n+=8
    check(n==768 and not reference,"incomplete historical parity")
    return dict(checked_seat_hands=n,old_reference_sha256=sha(source),new_replay_sha256=sha(path))


def run(out,legacy_only=False,new_only=False):
    arms=bind(out,legacy_only)
    raw=out/"raw";historical=out/"parity"
    for d in (raw,historical):d.mkdir(exist_ok=True)
    matched={}
    order=["fold",*[n for n in arms if n.startswith("new-")],*[n for n in arms if n.startswith("old-")]]
    if new_only:
        order=[name for name in order if name.startswith("new-")]
    for name in order:
        dest=raw/(name+".jsonl")
        side=Path(str(dest)+".receipt.json")
        pfile=historical/(name+".jsonl")
        if dest.exists():
            pfile=Path(read(side)["arguments"][1])
        elif pfile.exists():
            pfile=historical/(name+f".retry-{time.time_ns()}.jsonl")
        print("Fixed seats, one serial process",name,flush=True)
        execute(EXE,[out/"specs"/(name+".json"),pfile],dest)
        if name.startswith("old-"):
            matched[name]=parity(arms[name],pfile)
            publish(historical/(name+".verified.json"),matched[name])
    if legacy_only or new_only:
        return
    publish(out/"judge-complete.json",dict(accepted=True,protocol_sha256=PROTOCOL_SHA,judge_sha256=sha(EXE),
        all_baseline_hands=13*17408*24,counterfactual_hands=6*17408*16,
        archived_parity_hand_pairs=6*768,parity=matched,raw_sha256={a:sha(raw/(a+".jsonl")) for a in arms}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=BASE)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--legacy-only",action="store_true")
    modes.add_argument("--new-only",action="store_true")
    o=p.parse_args()
    run(o.out.resolve(),o.legacy_only,o.new_only)
