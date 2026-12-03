"""Time a normal frozen Sharingan CLI continuation, including all scheduled folds and saves."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import psutil


REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "verification/sharingan_training/native"
CHECKPOINTS = REPO / "experiments/generated/sharingan-training-v1"
BUCKETS = Path("E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200")
BEGIN, COUNT = 20_000, 32_000
GIB = 1 << 30
UPSTREAM_REVISION = "6a11d9b4e44e4819ed5eacb53552118ed1374f1b"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def provenance(output):
    expected = json.loads((REPO / "experiments/sharingan-real-v1/bucket-files.json").read_bytes())
    buckets = {}
    for record in expected:
        path = BUCKETS / Path(record["path"]).name
        checksum = sha(path)
        if checksum != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"bucket table mismatch: {path.name}")
        buckets[path.name] = checksum
    upstream = REPO / "experiments/generated/sharingan-runtime-v1/upstream/sharingan-1"
    source = {str(path.relative_to(REPO)): sha(path) for path in [
        SOURCE / "src/main.rs", upstream / "pluribus/src/main.rs", upstream / "pluribus/src/lib.rs",
        upstream / "blueprint/src/trainer.rs", upstream / "blueprint/src/io.rs",
        upstream / "blueprint/src/snapshot.rs",
    ]}
    save(output / "inputs.json", {
        "upstream_revision": UPSTREAM_REVISION, "instrumentation": "clock and JSON output in CLI main",
        "buckets": buckets, "source_files": source,
        "config": {"from": BEGIN, "to_exclusive": BEGIN + COUNT, "workers": 20, "mem_gb": 6,
                   "seeds": [11, 22, 33], "players": 6, "stack_chips": 10000, "bb_chips": 100,
                   "sizing": "medium", "eval_min": 0, "checkpoint_min": 30},
    })


def change(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"unexpected trainer source at {old}")
    return text.replace(old, new)


def build(directory):
    native = directory / "native"
    shutil.copytree(SOURCE / "src", native / "src")
    shutil.copyfile(SOURCE / "Cargo.lock", native / "Cargo.lock")
    packages = SOURCE.joinpath("Cargo.toml").read_text(encoding="utf-8").replace(
        "../../../experiments/", (REPO / "experiments").as_posix() + "/")
    native.joinpath("Cargo.toml").write_text(packages, encoding="utf-8")
    main = native / "src/main.rs"
    code = main.read_text(encoding="utf-8")
    signature = "fn train(kv: &HashMap<String, String>) {"
    code = change(code, signature, signature + "\n    let train_entry = Instant::now();")
    code = change(code, "    tr.run(start_it, iters, |tr, t, secs| {", """
    let setup_seconds = train_entry.elapsed().as_secs_f64();
    let run_start = Instant::now();
    let mut last_end = 0.0;
    tr.run(start_it, iters, |tr, t, secs| {
        let entered = run_start.elapsed().as_secs_f64();
        let core_seconds = entered - last_end;
        let mut fold_seconds = 0.0;
        let mut checkpoint_seconds = 0.0;""")
    code = change(code, '            eprintln!("  snapshot folded',
                  '            fold_seconds = c.elapsed().as_secs_f64();\n            eprintln!("  snapshot folded')
    code = change(code, '            eprintln!("  checkpoint at',
                  '            checkpoint_seconds = c.elapsed().as_secs_f64();\n            eprintln!("  checkpoint at')
    code = change(code, '    });\n}\n\n/// export:', '''
        println!("{}", serde_json::json!({"event":"phase","t":t,"setup_seconds":setup_seconds,
            "workers":rayon::current_num_threads(),"core_seconds":core_seconds,"fold_seconds":fold_seconds,
            "checkpoint_seconds":checkpoint_seconds,"since_train_ready":run_start.elapsed().as_secs_f64()}));
        last_end = run_start.elapsed().as_secs_f64();
    });
}

/// export:''')
    main.write_text(code, encoding="utf-8", newline="\n")
    target = directory / "target"
    subprocess.run(["cargo", "build", "--offline", "--locked", "--release", "--manifest-path",
                    native / "Cargo.toml", "--target-dir", target, "--bin", "sharingan-train-native"], check=True)
    return target / "release/sharingan-train-native.exe"


def preflop_mass(directory):
    import numpy as np
    path = directory / "blueprint.bin"
    with path.open("rb") as f:
        magic, n, slots = struct.unpack("<8sQQ", f.read(24))
    assert magic == b"PLBP4\0\0\0" and path.stat().st_size == 24 + 18*n + 4*slots
    dt = np.dtype([("key", "<u8"), ("offset", "<u8"), ("n", "u1"), ("avg", "u1")])
    rec = np.memmap(path, mode="r", offset=24, dtype=dt, shape=(n,))
    data = np.memmap(path, mode="r", offset=24+n*18, dtype="<i4", shape=(slots,))
    mass = 0
    for start in range(0, n, 200_000):
        chunk = rec[start:start+200_000]
        seen = chunk[chunk["avg"] == 1]
        for i in range(int(seen["n"].max(initial=0))):
            rows = seen[seen["n"] > i]
            mass += int(data[rows["offset"] + rows["n"] + i].sum(dtype=np.int64))
    with (directory / "snapshots.sum").open("rb") as f:
        hdr, folds = struct.unpack("<8sQ", f.read(16))
    assert hdr == b"PLSA1\0\0\0"
    return {"phi_mass":mass,"infosets":n,"action_slots":slots,"postflop_folds":folds}


def run(exe, seed, scratch, output):
    prior = CHECKPOINTS / f"seed-{seed}/it-{BEGIN}"
    manifest = json.loads((prior / "manifest.json").read_bytes())
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work = Path(tmp)
        for file in manifest["files"]:
            name = file["path"]
            assert Path(name).name == name and sha(prior/name)==file["sha256"]
            shutil.copyfile(prior/name,work/name)
        before = preflop_mass(work)
        command = [str(exe),"train","--out",str(work),"--iters",str(BEGIN+COUNT),"--players","6",
                   "--stack","10000","--sizing","medium","--buckets",str(BUCKETS),"--mem-gb","6",
                   "--eval-min","0","--checkpoint-min","30","--seed",str(seed),"--resume"]
        log = output / f"seed-{seed}.txt"
        peak = disk_write = 0
        min_free = psutil.virtual_memory().available
        if min_free < 11*GIB or shutil.disk_usage(scratch).free < 53*GIB:
            raise RuntimeError("insufficient RAM or disk headroom")
        with log.open("xb") as record:
            start = time.perf_counter()
            with subprocess.Popen(command,stdout=record,stderr=subprocess.STDOUT,
                                  env={**os.environ,"RAYON_NUM_THREADS":"20"}) as proc:
                observer = psutil.Process(proc.pid)
                try:
                    while proc.poll() is None:
                        min_free=min(min_free,psutil.virtual_memory().available)
                        if min_free < 4*GIB or shutil.disk_usage(scratch).free < 50*GIB or time.perf_counter()-start > 180:
                            raise RuntimeError("resource protection")
                        try:
                            peak=max(peak,observer.memory_info().rss)
                            disk_write=max(disk_write,observer.io_counters().write_bytes)
                        except psutil.NoSuchProcess:
                            pass
                        time.sleep(.025)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            wall=time.perf_counter()-start
        assert proc.returncode==0
        lines=log.read_text(encoding="utf-8").splitlines()
        events=[json.loads(s) for s in lines if s.startswith("{")]
        phases=[r for r in events if r["event"]=="phase"]
        progress=[r for r in events if r["event"]=="training_progress"]
        after=preflop_mass(work)
        assert [r["t"] for r in phases]==[r["t"] for r in progress]==[min(i,BEGIN+COUNT) for i in range(BEGIN+4096,BEGIN+COUNT+4096,4096)]
        assert all(r["workers"]==20 and r["fold_seconds"]>0 and r["checkpoint_seconds"]>0 for r in phases)
        assert all(not r["full"] and r["collisions"]==0 for r in progress)
        assert after["postflop_folds"]==before["postflop_folds"]+len(phases) and after["phi_mass"]>before["phi_mass"]
        assert int((work/"progress.txt").read_text())==BEGIN+COUNT
        times={k:sum(r[k] for r in phases) for k in ("core_seconds","fold_seconds","checkpoint_seconds")}
        times["training_through_final_save"]=phases[-1]["since_train_ready"]
        times["before_final_checkpoint"]=times["training_through_final_save"]-phases[-1]["checkpoint_seconds"]
        times["excluding_all_full_checkpoints"]=times["training_through_final_save"]-times["checkpoint_seconds"]
        return dict(seed=seed,stage_iterations=COUNT,stage_nodes=progress[-1]["stage_nodes"],before=before,
                    after=after,times=times,wall_seconds=wall,setup_seconds=phases[0]["setup_seconds"],
                    end_files_bytes={f["path"]:(work/f["path"]).stat().st_size for f in manifest["files"]},
                    schedule=[l for l in lines if l.startswith("schedule Schedule")][0],
                    source_manifest_sha256=sha(prior/"manifest.json"),executable_sha256=sha(exe),
                    peak_working_set=peak,min_available_ram=min_free,process_write_bytes_sampled=disk_write)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("scratch",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    scratch=args.scratch.resolve()
    if not scratch.is_relative_to((REPO/"experiments/generated").resolve()):
        raise ValueError("scratch must be under experiments/generated")
    scratch.mkdir(parents=True,exist_ok=False)
    args.output.mkdir(parents=True,exist_ok=False)
    provenance(args.output)
    with tempfile.TemporaryDirectory(dir=scratch) as build_folder:
        exe=build(Path(build_folder))
        runs=[]
        for seed in (11,22,33):
            runs.append(run(exe,seed,scratch,args.output))
            save(args.output/"runs.json",runs)
            print(seed,runs[-1]["times"],flush=True)


if __name__=="__main__":
    main()
