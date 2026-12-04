"""Repeat the frozen rank-action contrasts at three immutable checkpoints on the same 2,048 deals."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from score import rows,summary
import run as base


DOSES=(262144,1048576,4194304)
OUT=base.OUT.parent/"zoom8-mixed-rank-actions-dose-v1"
TRAIN=base.OUT.parent/"zoom8-mixed-rank-training-dose-v1"
ARMS=("late","pass-all","pre-jam-small","pre-matched-jam-small","pre-unsupported-jam-small",
      "unsupported-pass","pre-unsupported-pass","post-unsupported-pass","matched-pass")


def prepare():
    original=base.read(base.OUT/"freeze.json")
    binding=base.read(TRAIN/"bind.json")
    assert binding["planned_iterations"]==4194304 and base.sha(base.ORIGINAL)==original["native_judge_sha256"]
    assert base.sha(base.OUT/"dev.json")==original["layouts_sha256"]["dev"]
    assert base.sha(base.HERE/"driver.rs")==original["diagnostic_driver_sha256"]
    OUT.mkdir(exist_ok=True)
    for n in DOSES:
        dest=OUT/str(n)
        dest.mkdir(exist_ok=True)
        data=base.OUT/"dev.json"
        if not (dest/"dev.json").exists():shutil.copyfile(data,dest/"dev.json")
        assert base.sha(dest/"dev.json")==base.sha(data)
        models={}
        for seed in base.SEEDS:
            model=Path(binding["seeds"][str(seed)][str(n)])
            side_path=Path(str(model)+".export.json")
            side=base.read(side_path)
            cp=Path(side["source"])
            marker=base.read(cp/"complete.json")
            config=cp.parent/"config.json"
            cfg=base.read(config)
            assert cfg["seed"]==seed and cfg["planned_iterations"]==4194304 and cfg["game"]==original["game"]
            assert marker["iteration"]==side["iteration"]==n and cfg["sizing"]==original["sizing"]
            assert marker["config_sha256"]==side["config_sha256"]==base.sha(config)
            assert marker["checkpoint_sha256"]==side["checkpoint_sha256"]==base.sha(cp/"blueprint.bin")
            assert side["rules"]==cfg["format"]=="zoom8-mixed-depth-v2" and side["mode"]=="average_or_uniform"
            assert side["policy_sha256"]==base.sha(model) and cfg["bucket_hashes"]==original["bucket_hashes"]
            models[f"late-{seed}"]=dict(file=str(model),sha256=side["policy_sha256"],stage=n,rules=side["rules"],
                                      export_sidecar_sha256=base.sha(side_path),config_sha256=base.sha(config))
        base.publish(dest/"freeze.json",{**original,"models":models,"stage":n,"planned":4194304,
                                        "source_bind_sha256":base.sha(TRAIN/"bind.json"),
                                        "source_diagnostic_sha256":base.sha(base.OUT/"freeze.json")})


def build():
    # Only the hard-coded checkpoint in the original input guard is parameterized; every
    # gameplay, action, RNG, settlement and ledger byte in the frozen driver remains identical.
    source=(base.HERE/"driver.rs").read_text(encoding="utf8")
    substitutions={"for t in 0..262144":"for t in 0..f[\"planned\"].as_u64().ok_or(\"planned\")?",
                   'side["iteration"]!=262144':'side["iteration"]!=f["stage"]'}
    for old,new in substitutions.items():
        assert source.count(old)==1
        source=source.replace(old,new)
    v1=base.V1/"src/main.rs"
    frozen=base.read(base.EXP/"zoom8-mixed-holdout-v2/receipts/version-lock.json")
    assert base.sha(v1)==frozen["source_sha256"]["zoom8-mixed-holdout-v1/src/main.rs"]
    text=v1.read_text(encoding="utf8")
    shared=text[:text.index("fn exclusions(")]+text[text.index("fn learned("):text.index("struct Policy<")]
    build=OUT/"build"
    (build/"src").mkdir(parents=True,exist_ok=True)
    (build/"src/main.rs").write_text(shared+source,encoding="utf8")
    cargo=(base.V1/"Cargo.toml").read_text(encoding="utf8").replace("mixed_holdout_judge","mixed_rank_dose_actions")
    cargo=cargo.replace("../../learning/zoom8_mccfr",(base.ROOT/"learning/zoom8_mccfr").as_posix())
    (build/"Cargo.toml").write_text(cargo,encoding="utf8")
    target=OUT.parent/"zoom8-mixed-v2-street-attribution-build"/"target"
    subprocess.run(["cargo","build","--offline","--release","-j","3","--manifest-path",build/"Cargo.toml",
                    "--target-dir",target],check=True)
    return target/"release/mixed_rank_dose_actions.exe"


def read_stage(n):
    dest=OUT/str(n)
    fold={r["cluster"]:r for r in rows(base.OUT/"official-fold.jsonl") if r["type"]=="cluster" and r["field"]==0}
    vals=[]; arrivals=[]; all_hands=0; receipts={}
    for seed in base.SEEDS:
        op=dest/f"official-late-{seed}.jsonl"
        rp=dest/f"seed-{seed}.jsonl"
        for file in (op,rp):
            receipts[file.name]=base.sha(file)
            assert receipts[file.name]==base.read(file.with_suffix(".receipt.json"))["raw_sha256"]
        official={r["cluster"]:r for r in rows(op) if r["type"]=="cluster" and r["field"]==0}
        values=[]; trigs=[]
        for row in rows(rp):
            if row["type"]=="header":
                names=row["names"]
                assert row["seed"]==seed and row["model_sha256"]==base.read(dest/"freeze.json")["models"][f"late-{seed}"]["sha256"]
                indexes=[names.index(a) for a in ARMS]
            elif row["type"]=="summary":
                assert row["clusters"]==base.COUNT and row["illegal"]==row["terminal_errors"]==0
                all_hands+=row["hands"]
            else:
                c=row["c"]
                assert c==len(values)
                ref=official[c]
                assert row["arms"][0][0]==ref["net"] and row["late_rake"]==ref["rake"]
                assert row["arms"][15][0]==fold[c]["net"] and row["passive_rake"]==fold[c]["rake"]
                assert np.array_equal(np.array(row["ledger"]["act"]).sum(2),np.array(ref["support"]))
                values.append([sum(row["arms"][j][0])/16 for j in indexes])
                trigs.append([row["arms"][j][1]/8 for j in indexes])
        assert len(values)==len(official)==base.COUNT
        vals.append(values);arrivals.append(trigs)
    return np.array(vals),np.array(arrivals),all_hands,receipts


def ratio_ci(gain,hit):
    """BB/triggered hand. Delta method uses independent deck clusters and preserves common denominators."""
    if not hit.any():return None
    mean_hit=float(hit.mean())
    estimate=float(gain.mean()/100/mean_hit)
    influence=(gain/100-estimate*hit)/mean_hit
    half=1.96*float(influence.std(ddof=1))/np.sqrt(len(influence))
    return dict(bb=estimate,ci95=[estimate-half,estimate+half])


def score():
    by_stage={}
    raw={}
    total=0
    stats={}
    for n in DOSES:
        y,t,h,r=read_stage(n)
        raw[str(n)]=r
        total+=h
        by_stage[n]=(y,t)
        stats[str(n)]={}
        g=y.mean(0);p=t.mean(0)
        for a,arm in enumerate(ARMS):
            gain=g[:,a]-g[:,0]
            stats[str(n)][arm]=dict(net=summary(g[:,a]),effective_change=summary(gain),
                 changed_hands_per100=summary(100*p[:,a]),gain_per_changed_hand_bb=ratio_ci(gain,p[:,a]),
                 by_seed={str(seed):dict(net=summary(y[i,:,a]),gain=summary(y[i,:,a]-y[i,:,0]),
                   changed_hands_per100=float(100*t[i,:,a].mean())) for i,seed in enumerate(base.SEEDS)})
    growth={}
    for lo,hi in ((DOSES[0],DOSES[1]),(DOSES[1],DOSES[2]),(DOSES[0],DOSES[2])):
        u,t=by_stage[lo];v,p=by_stage[hi]
        diff=v-u;hits=p-t
        growth[f"{lo}-{hi}"]={arm:dict(net_delta=summary(diff[:,:,j].mean(0)),
             intervention_gain_delta=summary((diff[:,:,j]-diff[:,:,0]).mean(0)),
             triggered_hands_per100_delta=summary(100*hits[:,:,j].mean(0)),
             by_seed={str(sd):dict(net_delta=summary(diff[i,:,j]), intervention_gain_delta=summary(diff[i,:,j]-diff[i,:,0]))
                     for i,sd in enumerate(base.SEEDS)}) for j,arm in enumerate(ARMS)}
    base.publish(base.HERE/"dose-action-result.json",dict(deck_clusters=base.COUNT,training_horizon=DOSES[-1],
        same_development_layout_sha256=base.sha(base.OUT/"dev.json"),no_confirm_evaluation=True,stages=stats,
        dose_changes= growth,raw_sha256=raw,official_parity_all_stages=True,full_controlled_hands=total,
        interval="Unadjusted paired 95% cluster CI on 2,048 fixed diagnostic deals; per-hand conditional ratios use cluster delta method. No holdout applied."))
    for n in DOSES:
        k=stats[str(n)]
        print(n,k["late"]["net"],k["pre-matched-jam-small"]["effective_change"],k["pre-matched-jam-small"]["changed_hands_per100"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if not args.score_only:
        prepare()
        exe=build()
        os.environ["RAYON_NUM_THREADS"]="2"
        for n in DOSES:
            dest=OUT/str(n)
            for seed in base.SEEDS:
                arm=f"late-{seed}"
                base.run_one(base.ORIGINAL,["eval",dest/"freeze.json","dev",base.COUNT,arm],dest/f"official-{arm}.jsonl")
                base.run_one(exe,[dest/"freeze.json",seed],dest/f"seed-{seed}.jsonl")
    score()
