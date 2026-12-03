"""Verify bank-prefix provenance, read-only cadence equivalence and the main training resources."""
from hashlib import file_digest
import json
from pathlib import Path
import sys


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GENERATED=ROOT/"experiments/generated"
sys.path.insert(0,str(ROOT/"verification/zoom8_selfplay"))
import policy_bank as bank


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def engineering():
    top=GENERATED/"zoom8-bank-engineering-v3"
    c=top/"control-719"
    b=top/"seed-719"
    legacy,bank_cfg=read(c/"setup.json"),read(b/"setup.json")
    assert {k for k in set(legacy)|set(bank_cfg) if legacy.get(k)!=bank_cfg.get(k)}=={"checkpoint_every"}
    matched=[]
    for t in (128,256,384,512):
        cp=c/"checkpoints"/f"checkpoint-{t}"
        bp=b/"checkpoints"/f"checkpoint-{t}"
        values={}
        for name in ("blueprint.bin","snapshots.sum"):
            values[name]=digest(cp/name)
            assert values[name]==digest(bp/name)
        matched.append(dict(iteration=t,identical_sha256=values))
    sessions=[read(x) for x in b.glob("session-*.json")]
    assert sorted((x["initial"],x["iteration"]) for x in sessions)==[(0,128),(128,512)]
    return dict(seed=719,threads=1,horizon=512,compared_change="four regular saves vs 64 fold saves; bank stopped and resumed at 128",
                common_boundaries=matched,legacy_config_sha256=digest(c/"setup.json"),bank_config_sha256=digest(b/"setup.json"))


def verify(run,seed):
    job=run/f"seed-{seed}"
    setup=read(job/"setup.json")
    early,late=[read(job/f"bank-{n}.json") for n in (65536,262144)]
    expected=bank.components(job,setup,262144)
    assert late["components"]==expected and early["components"]==expected[:16]
    assert len(set(p["path"] for p in expected))==64
    for n in (65536,262144):
        a=read(job/f"policy-{n}.bin.export.json")
        assert a["source"].replace("\\","/").endswith(f"/checkpoint-{n}")
        assert a["policy_sha256"]==digest(job/f"policy-{n}.bin")
        assert a["checkpoint_sha256"]==expected[n//4096-1]["sha256"]
    sessions=[read(p) for p in job.glob("session-*.json")]
    assert all(p["stop_reason"]=="target" for p in sessions)
    return dict(seed=seed,components=len(expected),early_prefix=16,late_components=64,
                seed_config_sha256=digest(job/"checkpoints/config.json"),
                hashes={name:digest(job/name) for name in ("bank-65536.json","bank-262144.json",
                        "policy-65536.bin","policy-262144.bin")},
                raw_regret_bytes=sum((job/p["path"]).stat().st_size for p in expected),
                retained_job_bytes=sum(p.stat().st_size for p in job.rglob("*") if p.is_file()),
                final_infosets=expected[-1]["rows"],final_slots=expected[-1]["slots"],
                training_wall_seconds=sum(p["wall_seconds"] for p in sessions),
                training_cpu_seconds=sum(p["cpu_seconds"] for p in sessions),peak_training_rss_bytes=max(p["peak_rss_bytes"] for p in sessions),
                min_available_ram_bytes=min(p["min_available_ram_bytes"] for p in sessions),
                min_free_disk_bytes=min(p["min_free_disk_bytes"] for p in sessions))


if __name__=="__main__":
    case=GENERATED/"zoom8-mixed-bank-v3"
    project=read(case/"bank-index.json")
    assert all(not Path(s).is_absolute() for arm in project["seeds"].values() for s in arm.values())
    receipt=dict(experiment="zoom8-mixed-bank-v3",native_sha256=read(case/"seed-11/bank-setup.json")["trainer_sha256"],
                 native_code_changes=0,holdout_evaluated_by_this_script=False,
                 available_ram_floor_bytes=4*2**30,free_disk_floor_bytes=50*2**30,
                 geometry="early 16 and late 64 equally spaced instantaneous checkpoints, stride=4096",
                 root_portable_index_sha256=digest(case/"bank-index.json"),engineering=engineering(),
                 procedures=[verify(case,seed) for seed in (11,22,33)])
    bank.publish(HERE/"training-receipt.json",receipt)
    print(json.dumps(receipt["procedures"],indent=2))
