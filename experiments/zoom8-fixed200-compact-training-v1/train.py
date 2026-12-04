"""Train the frozen fixed-200BB compact candidate using only the self-play and averaging engine."""
import json
from hashlib import file_digest
from pathlib import Path
import subprocess
import sys


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GEN=ROOT/"experiments/generated"
OUT=GEN/HERE.name
EXE=GEN/"zoom8-fixed200-compact-build-v1/release/zoom8_mccfr.exe"
SMOKE=GEN/"zoom8-fixed200-compact-engineering-v1/receipt.json"
PROTOCOL=HERE.parent/"zoom8-fixed200-compact-validation-v1/protocol.json"
DIGEST="2cb3051dd14a27c35f80082b8ecbc6d50facbe2ab7227f1cf5eb42acdf028c48"
OPERATOR=ROOT/"verification/zoom8_selfplay/mixed_run.py"
BUCKETS=ROOT.parents[1]/"data/eightzoom-real-v1-20261124/buckets-200"
PROFILE="zoom8-fixed-200bb-compact-v2"

def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(path,obj):
    if path.exists():
        if read(path)!=obj:raise ValueError(f"Previously published result differs: {path}")
        return
    with path.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)
        stream.write("\n")


def train():
    assert sha(PROTOCOL)==DIGEST
    plan=read(PROTOCOL)["training"]
    assert plan==dict(seeds=[11,22,33],average_checkpoints=[500000,1000000],horizon=1000000,threads=20,store_gb=6)
    evidence=read(SMOKE)
    assert evidence["native_sha256"]==sha(EXE) and evidence["profile"]==PROFILE
    assert evidence["matched_continuous_and_resumed"]==["raw","sums","policy"]
    OUT.mkdir(parents=True,exist_ok=True)
    publish(OUT/"inputs.json",dict(profile=PROFILE,protocol_sha256=DIGEST,training=plan,
            trainer_sha256=sha(EXE),bucket_hashes=evidence["buckets"],engineering_sha256=sha(SMOKE)))
    bind=dict(early_iteration=500000,late_iteration=1000000,seeds={})
    jobs={}
    for seed in plan["seeds"]:
        job=OUT/f"seed-{seed}";run=job/"checkpoints";cfg=run/"config.json"
        paths=dict(config=str(cfg));by_stage={}
        for tag,target in zip(("early","late"),plan["average_checkpoints"]):
            checkpoint=run/f"checkpoint-{target}"
            if not (checkpoint/"complete.json").exists():
                subprocess.run([sys.executable,"-B",OPERATOR,"train","--trainer",EXE,"--buckets",BUCKETS,
                    "--run",job,"--profile","fixed200","--seed",str(seed),"--planned","1000000",
                    "--target",str(target),"--threads","20","--store-gb","6"],check=True)
            policy=job/f"policy-{target}.bin"
            if not policy.exists():
                subprocess.run([sys.executable,"-B",OPERATOR,"export","--run",job,"--trainer",EXE,
                                "--iteration",str(target),"--output",policy],check=True)
            conf=read(cfg);mark=read(checkpoint/"complete.json");side=read(Path(str(policy)+".export.json"))
            assert conf["planned_iterations"]==1000000 and conf["game"]["stacks"]==[40000]*8
            assert conf["snapshot_every"]==15625 and conf["schedule"]["strategy_interval"]==100
            assert conf["mixed_depth"]["sampler"]=="fixed-200bb-eight-seats-v1"
            assert mark["last_layout_ticks"]==mark["next_layout_ticks"]==[40000]*8
            assert mark["snapshot_count"]==target//15625 and mark["average_trigger_calls"]>0
            assert not mark["full"] and mark["collisions"]==0
            assert conf["format"]==mark["rules"]==side["rules"]==PROFILE
            assert mark["seed"]==side["seed"]==seed and mark["iteration"]==side["iteration"]==target
            assert mark["config_sha256"]==side["config_sha256"]==sha(cfg)
            assert mark["checkpoint_sha256"]==side["checkpoint_sha256"]==sha(checkpoint/"blueprint.bin")
            assert mark["snapshot_sha256"]==sha(checkpoint/"snapshots.sum")
            assert side["bucket_hashes"]==evidence["buckets"] and side["policy_sha256"]==sha(policy)
            assert side["mode"]=="average_or_uniform"
            counts=dict(preflop=side["counts_by_street"]["preflop"],postflop=side["postflop_unknown_street"])
            assert all(x["average_nonempty"]>0 and x["current_positive_fallback"]==0 for x in counts.values())
            runs=[read(p) for p in job.glob("session-*.json")]
            session,=[r for r in runs if r["requested"]==r["iteration"]==target and r["stop_reason"]=="target"]
            by_stage[tag]=dict(session=session,nodes=mark["stage_nodes"],visits=mark["visits_by_street"],
                rows=mark["infosets"],slots=mark["slots"],average_counts=counts,policy_bytes=policy.stat().st_size,
                policy_sha256=sha(policy),checkpoint_sha256=mark["checkpoint_sha256"],snapshot_count=mark["snapshot_count"],
                average_trigger_calls_stage=mark["average_trigger_calls"],config_sha256=sha(cfg),marker_sha256=sha(checkpoint/"complete.json"))
            paths[tag]=str(policy)
            print(f"Verified {seed}/{tag} {target}, {mark['snapshot_count']} snapshots.",flush=True)
        for p in run.glob("checkpoint-*/complete.json"):
            proof=read(p)
            assert proof["last_layout_ticks"]==proof["next_layout_ticks"]==[40000]*8
        bind["seeds"][str(seed)]=paths
        jobs[str(seed)]=by_stage
    publish(OUT/"bind.json",bind)
    publish(OUT/"resources.json",dict(inputs=read(OUT/"inputs.json"),bind_sha256=sha(OUT/"bind.json"),seeds=jobs))
    for name in ("inputs.json","resources.json","bind.json"):
        publish(HERE/name,read(OUT/name))
    publish(HERE/"engineering.json",evidence)


if __name__=="__main__":
    train()
