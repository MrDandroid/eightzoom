"""Freeze the only development and blind layouts permitted for the coarse-key candidate."""
import hashlib
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
V1=HERE.parent/"zoom8-mixed-holdout-v1"
sys.path.insert(0,str(V1))
from protocol import DEV_N, MAX_N, GAME, SIZING, STRATA, SEEDS, FIELDS, make_layout, sha, publish, read, check
from reference import mix

OUT=HERE.parent/"generated"/HERE.name
JUDGE=HERE.parent/"generated/zoom8-mixed-judge-build-v2/release/mixed_holdout_judge.exe"
CONTRACT=HERE.parent/"zoom8-mixed-pilot-v2/design-contract.json"
OLD=HERE.parent/"generated/zoom8-mixed-holdout-v1"
OLD_RECEIPTS=V1/"receipts"
VERSION="zoom8-mixed-depth-v2"


def seed_for(phase,domain):
    text=f"eightzoom/mixed-50-300/tick-iid/holdout-v2/{phase}/{domain}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],"big")


def old_rootset():
    f=read(HERE.parent/"zoom8-rank-loss-attribution-v1/freeze.json")
    schedules={int(seed):n for seed,n in f["excluded_prior_schedules"].items()}
    for p in ("replay","fresh"):
        schedules[f[p+"_deck_seed"]]=f[p+"_clusters"]
    return {seed^mix(c) for seed,n in schedules.items() for c in range(n)}


def design(out=OUT):
    out.mkdir(parents=True,exist_ok=True)
    old=read(OLD_RECEIPTS/"freeze.json")
    roots=old_rootset()
    orbits=set()
    for phase in ("dev","confirm"):
        path=OLD/(phase+".json")
        check(sha(path)==old["layouts_sha256"][phase],"unverified V1 reserved layout source")
        previous=read(path)
        roots.update(previous["deck_seed"]^mix(c) for c in range(len(previous["stacks"])))
        orbits.update(tuple(sorted(v)) for v in previous["stacks"])
    old_count=len(orbits)
    digests={}
    for phase,n in (("dev",DEV_N),("confirm",MAX_N)):
        rng=random.Random(seed_for(phase,"layouts"))
        stacks=[]
        for c in range(n):
            v=make_layout(rng,STRATA[c%4])
            orbit=tuple(sorted(v))
            check(orbit not in orbits,"stack multiset collision with historical or current schedules")
            orbits.add(orbit)
            stacks.append(v)
        deck_seed=seed_for(phase,"decks")
        active={deck_seed^mix(c) for c in range(n)}
        check(len(active)==n and not roots&active,"overlap with previous deal roots")
        roots.update(active)
        schedule=dict(format="zoom8-mixed-layouts-v2",phase=phase,deck_seed=deck_seed,
                      stratum_cycle=list(STRATA),stacks=stacks)
        path=out/(phase+".json")
        publish(path,schedule)
        digests[phase]=sha(path)
    obj=dict(version=HERE.name,game=GAME,sizing=SIZING,seeds=list(SEEDS),fields=list(FIELDS),
        early_iteration=65536,late_iteration=262144,matched_iteration=65536,
        dev_deals=DEV_N,max_confirm_deals=MAX_N,layouts_sha256=digests,prior_layouts_sha256=old["layouts_sha256"],
        excluded_v1_stack_multisets=old_count,v1_manifest_sha256=sha(OLD_RECEIPTS/"archive.json"),
        contract=read(CONTRACT),contract_sha256=sha(CONTRACT),primary_ci_level=.975,
        practical_gain_bb100=25,power_alternative_bb100=50,power=.80,power_sd_inflation=1.15,
        minimum_confirm_iid_deals=1024,dev_coverage_metric="Pooled on-policy hit fraction at identical 65536 horizons on new iid layouts, per street. Report shared-state structural cross-check in the trace sample. No betting result from the matched development comparison is an independent promotion claim.")
    publish(out/"design.json",obj)
    return obj


def provenance(row,seed,which,iteration,horizon,version):
    config_path=Path(row["config"]).resolve()
    cfg=read(config_path)
    check(cfg["seed"]==seed and cfg["game"]==GAME and cfg["sizing"]==SIZING and
          cfg["planned_iterations"]==horizon and cfg["format"]==version,"wrong mixed training rules, horizon or seed")
    model=Path(row[which]).resolve()
    side_file=Path(str(model)+".export.json")
    side=read(side_file)
    checkpoint=Path(side["source"])
    marker=read(checkpoint/"complete.json")
    check(side["format"]=="zoom8-export-provenance-v1" and side["mode"]=="average_or_uniform"
          and side["iteration"]==marker["iteration"]==iteration,"not a frozen average export")
    check(side["rules"]==marker["rules"]==version and side["mixed_depth"]==marker["mixed_depth"]==cfg["mixed_depth"]
          and side["config_sha256"]==marker["config_sha256"]==sha(config_path)==sha(checkpoint.parent/"config.json")
          and side["bucket_hashes"]==marker["bucket_hashes"]==cfg["bucket_hashes"]
          and side["seed"]==marker["seed"]==seed,"invalid public-key profile or model identity")
    check(sha(checkpoint/"blueprint.bin")==marker["checkpoint_sha256"]==side["checkpoint_sha256"]
          and marker["snapshot_sha256"]==side["snapshot_sha256"]
          and (not marker["snapshot_sha256"] or sha(checkpoint/"snapshots.sum")==marker["snapshot_sha256"])
          and sha(model)==side["policy_sha256"],"source checkpoint or export did not match receipt")
    return cfg,dict(file=str(model),rules=version,sha256=side["policy_sha256"],seed=seed,stage=iteration,
          config=str(config_path),config_sha256=sha(config_path),export_sidecar_sha256=sha(side_file),
          marker_sha256=sha(checkpoint/"complete.json"))


def bind(out,exports_file,ab_file):
    f=design(out)
    exports=read(exports_file)
    ab=read(ab_file)
    forms={"candidate":exports,"v1":read(ab["v1"]),"v2":read(ab["v2"])}
    old_f=read(OLD_RECEIPTS/"freeze.json")
    models={}
    common=None
    check(exports["early_iteration"]==65536 and exports["late_iteration"]==262144,"wrong V2 stage horizon")
    check(forms["v1"]["late_iteration"]==forms["v2"]["late_iteration"]==65536,"mismatched equal-budget horizons")
    for seed in SEEDS:
        previous=None
        for tag,which,bound,horizon,version in (
            ("v1","late",65536,65536,"zoom8-mixed-depth-v1"),("v2","late",65536,65536,VERSION),
            ("candidate","early",65536,262144,VERSION),("candidate","late",262144,262144,VERSION)):
            cfg,meta=provenance(forms[tag]["seeds"][str(seed)],seed,which,bound,horizon,version)
            current=(str(Path(cfg["buckets"]).resolve()),cfg["bucket_hashes"])
            check(common is None or common==current,"different bucketing tables")
            common=current
            name=f"matched-{tag}-{seed}" if tag in ("v1","v2") else f"{which}-{seed}"
            models[name]=meta
            if tag=="v1":
                check(meta["sha256"]==old_f["models"][f"late-{seed}"]["sha256"],"V1 matched comparison uses a new trained model")
                previous=cfg
            if tag=="v2":
                ignore={"format","mixed_depth"}
                check({k:v for k,v in previous.items() if k not in ignore}=={k:v for k,v in cfg.items() if k not in ignore},
                      "equal-budget designs differ beyond public abstraction")
                for k in ("sampler","averaging","min_ticks","max_ticks","rake_cap_bb"):
                    check(previous["mixed_depth"][k]==cfg["mixed_depth"][k],"equal-budget training contracts differ")
    directory,hashes=common
    check(all(sha(Path(directory)/k)==v for k,v in hashes.items()),"bucket files changed")
    obj=dict(**f,buckets=directory,bucket_hashes=hashes,models=models,design_sha256=sha(out/"design.json"),
             exports_sha256=sha(exports_file),ab_sha256=sha(ab_file))
    publish(out/"freeze.json",obj)
    return obj


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    opts=p.parse_args()
    design(opts.out)
    print(sha(opts.out/"design.json"))
