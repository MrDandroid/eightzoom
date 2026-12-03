"""Precommit two disjoint layout schedules and bind the six frozen average exports."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV_N = 768
MAX_N = 24576
SEEDS = (11, 22, 33)
FIELDS = ("rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag")
STRATA = ("iid","iid","interior","boundary")
GAME = dict(players=8, sb=100, bb=200, stacks=[10000]*8, rake_bps=500, cap_bb=10, rake_preflop=False)
SIZING = dict(fractions=[[1,2],[1,1]], max_raises=[3,2,2,2], preflop_open_bb=[4,6])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, value):
    """Never replace a different schedule, model registration, or result."""
    path = Path(path)
    if path.exists():
        check(read(path)==value,f"existing file differs: {path}")
        return
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        f.write("\n")


def label_seed(phase, purpose):
    label = f"eightzoom/mixed-50-300/tick-iid/holdout-v1/{phase}/{purpose}"
    return int.from_bytes(sha256(label.encode()).digest()[:8],"big")


def make_layout(rng, kind):
    if kind=="iid":
        return [rng.randint(10000,60000) for _ in range(8)]
    if kind=="interior":
        # Each seat is an independent interior tick draw conditional on a fractional BB.
        row=[]
        while len(row)<8:
            value=rng.randint(12501,57499)
            if value%200:
                row.append(value)
        return row
    # This supplemental layout deliberately conditions on at least two endpoints.
    # Keep the random seat orientation to test both short Hero vs deep seats and vice versa.
    row=[10000,60000]+[rng.randint(10000,60000) for _ in range(6)]
    rng.shuffle(row)
    return row


def make_schedules(dev_n=DEV_N,max_n=MAX_N):
    seen=set()
    schedules={}
    for phase,count in (("dev",dev_n),("confirm",max_n)):
        rng=random.Random(label_seed(phase,"layouts"))
        rows=[]
        for i in range(count):
            row=make_layout(rng,STRATA[i%4])
            orbit=tuple(sorted(row))
            check(orbit not in seen,"duplicate layout permutation across dev/confirm")
            seen.add(orbit)
            rows.append(row)
        schedules[phase]=dict(format="zoom8-mixed-layouts-v1",phase=phase,
                              deck_seed=label_seed(phase,"decks"),stratum_cycle=list(STRATA),stacks=rows)
    return schedules


def seal_design(out):
    out.mkdir(parents=True,exist_ok=True)
    schedules=make_schedules()
    hashes={}
    for name,spec in schedules.items():
        path=out/(name+".json")
        publish(path,spec)
        hashes[name]=sha(path)
    previous=ROOT/"experiments/zoom8-rank-loss-attribution-v1/freeze.json"
    old=read(previous)
    prior={int(seed):n for seed,n in old["excluded_prior_schedules"].items()}
    prior.update({old[p+"_deck_seed"]:old[p+"_clusters"] for p in ("replay","fresh")})
    def rootset(seed, count):
        # mix is bijective. Native deck RNG input is mix(seed ^ mix(cluster)).
        from reference import mix
        return {seed^mix(i) for i in range(count)}
    old_roots=set()
    for s,n in prior.items():
        old_roots.update(rootset(s,n))
    for spec in schedules.values():
        roots=rootset(spec["deck_seed"],len(spec["stacks"]))
        check(not roots & old_roots,"overlap with archived or developer deal seeds")
        old_roots.update(roots)
    design=dict(version=HERE.name,game=GAME,sizing=SIZING,seeds=list(SEEDS),fields=list(FIELDS),
        dev_deals=DEV_N,max_confirm_deals=MAX_N,layouts_sha256=hashes,
        excluded_evaluation_deck_sha256=sha(previous),practical_gain_bb100=25,
        power_alternative_bb100=50,power=.80,power_sd_inflation=1.15,
        minimum_confirm_iid_deals=1024,
        engineering="Independent all-seat terminal and legal action replay on 16 deals per phase and arm; full native "
                    "payoff conservation and action checks; verify immutable mean-policy, bucket and layout digests; exact training-orbit exclusion.",
        learning="Blind primary is net original BB/100 on iid 50–300BB seat layouts, averaged over 3 fields, 8 positions "
                 "and 3 fixed seeds. Independent units are layout/deal clusters. Confirm cutoff: gain >=25, lower paired "
                 "95% >0, >=2 positive seeds, no credible decline in an opponent source or stress stratum, "
                 "late-minus-fold upper>=0, no adverse observed CVaR10. Ill-powered fixed pilot is INCONCLUSIVE. "
                 "A clearly negative late-minus-fold, significant source/stratum/tail decline or exclusion of +25 is FAIL.",
        limits="Only synthetic frozen fields. Sparse learned coverage is disclosed by street with unmatched and "
               "empty distinct. If all postflop outputs in a street are unlearned, do not claim learned four-street "
               "transfer. Tail and subgroup intervals nominal. Training seeds fixed; no claim about a population of seeds or humans.")
    publish(out/"design.json",design)
    return design


def bind(out, exports):
    design=seal_design(out)
    models={}
    early,late=exports["early_iteration"],exports["late_iteration"]
    check(0<early<late and set(exports["seeds"])=={str(s) for s in SEEDS},"expected paired seeds and two stage bounds")
    common=None
    for seed in SEEDS:
        row=exports["seeds"][str(seed)]
        config_path=Path(row["config"]).resolve()
        cfg=read(config_path)
        check(cfg["seed"]==seed and cfg["game"]==GAME and cfg["sizing"]==SIZING,"frozen rules or seed differ")
        check(cfg["planned_iterations"]>=late,"export extends beyond planned training")
        current=(str(Path(cfg["buckets"]).resolve()),cfg["bucket_hashes"])
        check(common is None or current==common,"bucket tables differ between seeds")
        common=current
        for stage,bound in (("early",early),("late",late)):
            path=Path(row[stage]).resolve()
            sidecar=Path(str(path)+".export.json")
            meta=read(sidecar)
            checkpoint=Path(meta["source"])
            marker=read(checkpoint/"complete.json")
            contract=meta["mixed_depth"]
            check(meta["rules"]==marker["rules"]=="zoom8-mixed-depth-v1" and
                  contract==marker["mixed_depth"]==cfg["mixed_depth"] and
                  (contract["min_ticks"],contract["max_ticks"],contract["rake_cap_bb"])==(10000,60000,10)
                  and meta["seed"]==marker["seed"]==seed and
                  meta["config_sha256"]==marker["config_sha256"]==sha(config_path)==sha(checkpoint.parent/"config.json")
                  and meta["bucket_hashes"]==marker["bucket_hashes"]==cfg["bucket_hashes"],
                  "not this seed's registered mixed-stack average")
            check(meta["format"]=="zoom8-export-provenance-v1" and meta["mode"]=="average_or_uniform"
                  and meta["iteration"]==marker["iteration"]==bound,"invalid average export or stage")
            check(sha(path)==meta["policy_sha256"] and sha(checkpoint/"blueprint.bin")==marker["checkpoint_sha256"]
                  ==meta["checkpoint_sha256"] and meta["snapshot_sha256"]==marker["snapshot_sha256"],
                  "checkpoint/export identity mismatch")
            if marker["snapshot_sha256"]:
                check(sha(checkpoint/"snapshots.sum")==marker["snapshot_sha256"],"source snapshot changed")
            models[f"{stage}-{seed}"]=dict(file=str(path),sha256=sha(path),seed=seed,stage=bound,
                 config=str(config_path),config_sha256=sha(config_path),export_sidecar_sha256=sha(sidecar),
                 marker_sha256=sha(checkpoint/"complete.json"))
    bucket_dir,bucket_hashes=common
    check(set(bucket_hashes)=={"flop.u16","turn.u16","river.u16","meta.txt"} and
          all(sha(Path(bucket_dir)/k)==v for k,v in bucket_hashes.items()),"bucket tables changed")
    freeze=dict(**design,models=models,early_iteration=early,late_iteration=late,buckets=bucket_dir,
                bucket_hashes=bucket_hashes,design_sha256=sha(out/"design.json"))
    publish(out/"freeze.json",freeze)
    return freeze


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--bind-exports",type=Path,help="JSON mapping seed to training config + early/late export paths")
    args=parser.parse_args()
    if args.bind_exports:
        bind(args.directory,read(args.bind_exports))
    else:
        seal_design(args.directory)
