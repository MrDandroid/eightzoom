"""Publish native V2 instantaneous policies and pin each player's component for a whole hand."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

if __package__:
    from . import mixed_run
else:
    import mixed_run

PROFILE = "zoom8-mixed-depth-v2"
FORMAT = "zoom8-instantaneous-bank-v1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(path, data):
    wire = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(wire)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink()
            raise
    try:
        try:
            if os.name=="nt":
                os.rename(tmp,path)  # Windows rename is atomic and fails if the destination exists.
            else:
                os.link(tmp,path)
        except FileExistsError:
            if path.read_bytes() != wire:
                raise ValueError(f"Existing publication differs: {path}")
    finally:
        tmp.unlink(missing_ok=True)


def setup_job(job, native, buckets, seed, horizon, threads, memory):
    if horizon < 64 or horizon % 64:
        raise ValueError("Horizon must be a positive multiple of 64 for the exact 16/64 comparison")
    job.mkdir(parents=True, exist_ok=True)
    # Every prior file remains immutable. Snapshot frequency is the original native schedule.
    with tempfile.TemporaryDirectory(dir=job) as scratch:
        cfg = Path(scratch) / "native.json"
        subprocess.run([native, "init-mixed-v2", cfg, buckets, str(seed), str(horizon),
                        str(threads), str(memory)], check=True, stdout=subprocess.DEVNULL)
        base = json.loads(cfg.read_bytes())
    if base["format"] != PROFILE or base["planned_iterations"] != horizon or base["snapshot_every"] != horizon // 64:
        raise ValueError("Unexpected native profile")
    spec = dict(base)
    spec["checkpoint_every"] = base["snapshot_every"]
    if (job/"setup.json").is_file():
        # The native supervisor redirects bucket reads by path and verifies the four hashes.
        # Preserve the committed path text and hash when moving a run to another filesystem.
        previous=json.loads((job/"setup.json").read_bytes())
        spec["buckets"]=previous["buckets"]
    publish(job / "setup.json", spec)
    publish(job / "bank-setup.json", dict(format=FORMAT, trainer_sha256=digest(native),
            modified_configuration_fields=["checkpoint_every"], previous_checkpoint_every=base["checkpoint_every"],
            checkpoint_every=spec["checkpoint_every"], setup_sha256=digest(job/"setup.json"),
            seed=seed, profile=PROFILE, planned_iterations=horizon))
    return spec


def components(job, spec, target):
    run = job / "checkpoints"
    cfg_path = run / "config.json"
    cfg_hash = digest(cfg_path)
    if json.loads(cfg_path.read_bytes()) != spec:
        raise ValueError("Native committed config differs from requested job")
    result = []
    fold = spec["snapshot_every"]
    for iteration in range(fold, target + 1, fold):
        folder = run / f"checkpoint-{iteration}"
        marker = folder / "complete.json"
        m = json.loads(marker.read_bytes())
        raw = folder / "blueprint.bin"
        sums = folder / "snapshots.sum"
        if (m["iteration"],m["seed"],m["rules"],m["config_sha256"],m["bucket_hashes"],
                m["last_snapshot_iteration"],m["snapshot_count"],m["collisions"],m["full"]) != (
                iteration,spec["seed"],PROFILE,cfg_hash,spec["bucket_hashes"],iteration,iteration//fold,0,False):
            raise ValueError(f"Invalid native boundary {folder}")
        if digest(raw) != m["checkpoint_sha256"] or digest(sums) != m["snapshot_sha256"]:
            raise ValueError(f"Checkpoint integrity failure {folder}")
        with raw.open("rb") as f:
            magic, rows, slots = struct.unpack("<8sQQ", f.read(24))
        if magic != b"PLBP4\0\0\0" or (rows,slots)!=(m["infosets"],m["slots"]) or raw.stat().st_size!=24+18*rows+4*slots:
            raise ValueError(f"Unexpected native row layout {raw}")
        result.append(dict(iteration=iteration,path=raw.relative_to(job).as_posix(),sha256=m["checkpoint_sha256"],
                           marker=marker.relative_to(job).as_posix(),marker_sha256=digest(marker),rows=rows,slots=slots))
    return result


def publish_bank(job, native, spec, target, records):
    f = spec["snapshot_every"]
    if target not in (16*f,64*f) or not records or records[-1]["iteration"]!=target:
        raise ValueError("The frozen component set is incomplete")
    path = job / f"bank-{target}.json"
    publish(path, dict(format=FORMAT, profile=PROFILE, seed=spec["seed"], iteration=target,
            planned_iterations=spec["planned_iterations"],selection="uniform-per-seat-per-hand",
            component_strategy="native-f32-regret-matching; uniform for present rows without positive regret",
            missing="uniform over legal menu; separately classified", config="checkpoints/config.json",
            config_sha256=digest(job/"checkpoints/config.json"),bucket_hashes=spec["bucket_hashes"],
            trainer_sha256=digest(native), game=spec["game"], sizing=spec["sizing"],mixed_depth=spec["mixed_depth"],
            components=records))
    policy = job / f"policy-{target}.bin"
    side = Path(str(policy) + ".export.json")
    if not (policy.exists() and side.exists()):
        subprocess.run([native,"export-average",job/"checkpoints"/f"checkpoint-{target}",policy],check=True)
    provenance = json.loads(side.read_bytes())
    if (provenance["mode"],provenance["iteration"],provenance["config_sha256"],provenance["checkpoint_sha256"],
            provenance["policy_sha256"]) != ("average_or_uniform",target,digest(job/"checkpoints/config.json"),
            records[-1]["sha256"],digest(policy)):
        raise ValueError("Co-trained average does not match its instantaneous bank")
    return path,policy


def train_job(args, job, seed):
    native=args.trainer.resolve()
    spec=setup_job(job,native,args.buckets.resolve(),seed,args.planned,args.threads,args.store_gb)
    prior,_ = mixed_run.latest(job/"checkpoints",PROFILE)
    if prior:
        components(job,spec,prior)
    target=args.target or args.planned
    if prior < target:
        opt=argparse.Namespace(run=job,trainer=native,buckets=args.buckets.resolve(),profile="v2",seed=seed,
                               threads=args.threads,store_gb=args.store_gb,planned=args.planned,target=target)
        mixed_run.train(opt)
    last,_=mixed_run.latest(job/"checkpoints",PROFILE)
    if last < target:
        raise RuntimeError(f"Training stopped at {last}; restart the same job after resolving its resource stop")
    records=components(job,spec,min(last,target))
    arm=dict(config=str(job/"checkpoints/config.json"))
    for label,tick in (("early",args.planned//4),("late",args.planned)):
        if tick<=target:
            bank,policy=publish_bank(job,native,spec,tick,records[:tick//spec["snapshot_every"]])
            arm["bank_"+label]=str(bank)
            arm[label]=str(policy)
    return arm


def select_hand(manifest_path, uniform_u64_by_seat):
    """The caller draws independent 64-bit words at deal start and retains this tuple until settlement."""
    manifest=json.loads(manifest_path.read_bytes())
    parts=manifest["components"]
    step=manifest["planned_iterations"]//64
    if (manifest["format"]!=FORMAT or manifest["selection"]!="uniform-per-seat-per-hand"
        or manifest["profile"]!=PROFILE or len(parts) not in (16,64)
        or [p["iteration"] for p in parts]!=list(range(step,manifest["iteration"]+1,step))):
        raise ValueError("Invalid instantaneous-policy bank")
    if len(uniform_u64_by_seat)!=8 or any(type(x)!=int or not 0<=x<2**64 for x in uniform_u64_by_seat):
        raise ValueError("An eight-seat hand requires eight uniform u64 draws")
    return tuple(parts[(u*len(parts))>>64] for u in uniform_u64_by_seat)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    run=commands.add_parser("train")
    run.add_argument("--trainer",type=Path,required=True)
    run.add_argument("--buckets",type=Path,required=True)
    run.add_argument("--out",type=Path,required=True)
    run.add_argument("--seeds",nargs="+",type=int,default=[11,22,33])
    run.add_argument("--planned",type=int,default=262144)
    run.add_argument("--target",type=int)
    run.add_argument("--threads",type=int,default=20)
    run.add_argument("--store-gb",type=float,default=6.)
    choose=commands.add_parser("choose")
    choose.add_argument("manifest",type=Path)
    choose.add_argument("words",nargs=8,type=int)
    args=parser.parse_args()
    if args.action=="choose":
        print(json.dumps(select_hand(args.manifest,args.words),indent=2))
        return
    if len(set(args.seeds))!=len(args.seeds) or args.target and not 0<args.target<=args.planned:
        raise ValueError("Invalid seed set or iteration range")
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    arms={str(s):train_job(args,args.out/f"seed-{s}",s) for s in args.seeds}
    if not args.target or args.target==args.planned:
        relative={s:{k:Path(v).relative_to(args.out).as_posix() for k,v in arm.items()} for s,arm in arms.items()}
        common=dict(early_iteration=args.planned//4,late_iteration=args.planned)
        publish(args.out/"bank-index.json",dict(format=FORMAT,**common,seeds=relative))
        # The local judge binds absolute paths once. Portable consumers use bank-index.json.
        local=args.out/"bind.json"
        if not local.exists():
            publish(local,dict(**common,seeds=arms))


if __name__=="__main__":
    main()
