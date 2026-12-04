"""Bind archived fixed-stake means, native history reader and previously used deal schedules."""
import argparse
import sys
from independent import LOCK, PROTOCOL, TRIAL, need, read, sha, write

EXPS = TRIAL.parent
PRIOR = EXPS / "zoom8-multiseed-payoff-v1"
OLD_RANK = EXPS / "zoom8-rank-loss-attribution-v1"
MASK = (1<<64)-1


def mix(value):
    value = (value+0x9e3779b97f4a7c15) & MASK
    value = ((value^(value>>30))*0xbf58476d1ce4e5b9)&MASK
    value = ((value^(value>>27))*0x94d049bb133111eb)&MASK
    return value^(value>>31)


def sources():
    import hashlib
    from pathlib import Path
    need(sha(PROTOCOL)==LOCK,"trial design changed")
    need(sha(PRIOR/"freeze.json")=="fffcac8e4fe4863139c9463936bd363689bdf8c62fca7130528321a5b77612d8","prior model freeze changed")
    need(sha(OLD_RANK/"freeze.json")=="d1a12cf759313f021c887e32993858c9e356ba8e2173d0b40814b8b7e78dd1c9","prior schedule freeze changed")
    past = read(OLD_RANK/"freeze.json")
    original = read(PRIOR/"freeze.json")
    spec = read(PROTOCOL)["evaluation"]
    seed = int.from_bytes(hashlib.sha256(spec["deck_seed_label"].encode()).digest()[:8],"big")
    need(seed==spec["deck_seed"],"seed not derived from registered label")
    new = {mix(seed^mix(i)) for i in range(spec["clusters"])}
    schedules = {int(s):num for s,num in past["excluded_prior_schedules"].items()}
    for phase in ("replay","fresh"):
        schedules[past[phase+"_deck_seed"]] = past[phase+"_clusters"]
    schedules[original["deck_seed"]] = original["clusters"]
    need(len(new)==spec["clusters"],"duplicate fresh RNG deck input")
    overlap = sum(mix(s^mix(c)) in new for s,count in schedules.items() for c in range(count))
    need(overlap==0,"historical deal reused")
    result = {"protocol_sha256":LOCK,"deck_seed":seed, "unique_new_deal_rng_inputs":len(new),
              "archived_fixed_schedules":schedules,"archived_clusters_checked":sum(schedules.values()),
              "common_shuffle_rng_inputs":overlap,
              "scope":"Every deal RNG input on the enumerated archived fixed-stack evaluation schedules. Training did not retain an exhaustive list of generated card permutations."}
    models = {}
    for arm in original["models"]:
        path = Path(arm["manifest"])
        need(sha(path)==arm["sha256"],"legacy manifest changed")
        m = read(path)
        stage = arm["stage"]
        game = m["game"]
        need(m["information_mode"]=="legacy" and game==original["config"]["game"] and
             game["stacks"]==[40000]*8 and game["bb"]==200 and game["cap_bb"]==10 and
             m["completed_boundary"]==stage and m["seed"]==arm["seed"],"wrong legacy arm")
        mean = m["storage_archive"]
        post = m["post_model"]
        meta = read(post["path"]+".meta.json")
        need(mean["format"]=="zoom8-lossless-temporal-f32-v1" and
             mean["verified_snapshots"]==len(m["snapshots"])==stage//1000 and
             all(frame["boundary"]==1000*j for j,frame in enumerate(m["snapshots"],1)),
             "frozen own-reach history incomplete")
        need(meta["model_sha256"]==post["sha256"] and meta["iteration"]==stage and
             post["scope"]=="postflop only" and meta["config_sha256"]==m["native_config_sha256"] and
             meta["checkpoint_sha256"]==m["raw_proofs"][str(stage)]["sha256"],"wrong postflop sidecar")
        need(sha(mean["path"])==mean["sha256"],"streamed archived mean hash changed")
        models[f"old-{stage}-{arm['seed']}"] = dict(manifest_sha256=arm["sha256"],
            verified_temporal_archive_sha256=mean["sha256"],preflop_frames=mean["verified_snapshots"],
            post_sha256_bound_to_native_reader=post["sha256"],sidecar_sha256=sha(post["path"]+".meta.json"))
    result["legacy_models"] = models
    return result


if __name__=="__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    write(output,sources())
