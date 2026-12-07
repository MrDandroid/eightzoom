"""Run the frozen, isolated pilot. Usage: python run.py FRESH_OUTPUT_DIR

Run verify_input.py for the same directory first. All model writes are pilot-only.
"""
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time

import psutil

from verify_input import BASE, HERE, PROTOCOL, RUN, digest

P = json.loads(PROTOCOL.read_text())
GIB = 1024**3
EXE = HERE / "target/release/v7-full-cap-ab.exe"


class Pilot:
    def __init__(self, out):
        self.out = Path(os.path.abspath(out))
        if not self.out.is_dir() or self.out.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("expected a plain pilot output directory")
        self.log = self.out / "stages.jsonl"
        inputs = json.loads((out / "verified-input.json").read_text())
        assert inputs["protocol_sha256"] == digest(PROTOCOL)
        if self.log.exists() or list(self.out.glob("*.delta")):
            raise ValueError("output already contains a run")
        self.stage_data = []
        self.log.touch(exist_ok=False)
        self.peak_disk = 0

    def owned_unlink(self, path):
        resolved = Path(os.path.abspath(path))
        if resolved.parent != self.out or resolved.suffix not in (".delta", ".probe", ".liveprobe") or resolved.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("unexpected scratch path")
        resolved.unlink()

    def stage(self, label, mode, arm, first, end, src, dst, threads=20):
        args = [EXE, mode, RUN / "config.json", BASE, arm, str(first), str(end),
                src, dst, str(threads)]
        start = time.perf_counter()
        peak_rss = peak_private = peak_disk = 0
        min_avail = psutil.virtual_memory().available
        min_free = shutil.disk_usage(self.out).free
        if min_avail < P["host_ram_floor_gib"]*GIB or min_free < P["disk_free_floor_gib"]*GIB:
            raise RuntimeError("resource floor before launching stage")
        stop = None
        with (self.out/f"{label}.log").open("x",encoding="utf8") as log:
            child = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
            process = psutil.Process(child.pid)
            while True:
                avail = psutil.virtual_memory().available
                disk_free = shutil.disk_usage(self.out).free
                min_avail, min_free = min(min_avail, avail), min(min_free, disk_free)
                disk = sum(entry.stat().st_size for entry in os.scandir(self.out) if entry.is_file())
                peak_disk = max(peak_disk, disk)
                try:
                    info = process.memory_info()
                    peak_rss = max(peak_rss, info.rss, getattr(info, "peak_wset", 0))
                    peak_private = max(peak_private, getattr(info, "private", 0), getattr(info, "peak_pagefile", 0))
                except psutil.NoSuchProcess:
                    pass
                if avail < P["host_ram_floor_gib"]*GIB or disk_free < P["disk_free_floor_gib"]*GIB or disk > P["pilot_output_ceiling_gib"]*GIB:
                    stop = "resource floor/ceiling reached"
                    if child.poll() is None:
                        child.terminate()
                    child.wait()
                    break
                if child.poll() is not None:
                    break
                time.sleep(.10)
        if stop or child.returncode:
            raise RuntimeError(f"{label} stopped ({stop or child.returncode}): {(self.out/f'{label}.log').read_text()[-1000:]}")
        result = json.loads((self.out/f"{label}.log").read_text().strip().splitlines()[-1])
        result.update(label=label, wall_seconds=time.perf_counter()-start, peak_rss_bytes=peak_rss,
                      peak_private_bytes=peak_private, min_host_available_bytes=min_avail,
                      min_free_disk_bytes=min_free, workspace_peak_bytes_sampled=peak_disk,
                      output_bytes=dst.stat().st_size, output_sha256=digest(dst))
        with self.log.open("a",encoding="utf8") as f:
            f.write(json.dumps(result)+"\n")
        self.stage_data.append(result)
        self.peak_disk = max(self.peak_disk, peak_disk)
        print(label, "OK", f"{result['wall_seconds']:.2f}s", flush=True)
        return result

    def run(self):
        initial = P["start"]
        warm_end = initial + P["common_iterations"]
        seed = self.out/"common.delta"
        warm = self.stage("common", "warm", "reject", initial, warm_end, "-", seed)
        assert warm["store"]["new_exact_rows"] == P["new_exact_capacity"]
        assert warm["store"]["queries"][3] > 0
        prev = {"reject":seed,"shared":seed}
        files = {arm:[] for arm in prev}
        checks = {}
        for k in range(4):
            first = warm_end+k*P["segment_iterations"]
            end = first+P["segment_iterations"]
            for arm in (["reject","shared"] if k%2==0 else ["shared","reject"]):
                output = self.out/f"{arm}-{k}.delta"
                rec = self.stage(f"train-{arm}-{k}", "train",arm,first,end,prev[arm],output)
                assert rec["store"]["new_exact_rows"] == P["new_exact_capacity"]
                prior = prev[arm]
                prev[arm] = output
                if prior != seed:
                    self.owned_unlink(prior)
                raw = self.out/f"{arm}-{k}.jsonl"
                self.stage(f"eval-{arm}-{k}", "eval",arm,k*4096,(k+1)*4096,output,raw)
                files[arm].append(digest(raw))
                if k == 3:
                    shadow = output.with_suffix(".liveprobe")
                    live_hash = digest(shadow)
                    self.owned_unlink(shadow)
                    snap = self.out/f"{arm}-roundtrip.probe"
                    saved = self.stage(f"resave-{arm}", "resave",arm,end,end,output,snap,1)
                    self.owned_unlink(snap)
                    resumed = self.stage(f"resume-{arm}","suffix",arm,end,end+1,output,snap,1)
                    self.owned_unlink(snap)
                    checks[arm] = {"save_restore_byte_identical": saved["output_sha256"] == rec["output_sha256"],
                                   "live_followup_sha256": live_hash,
                                   "restored_followup_sha256": resumed["output_sha256"],
                                   "same_next_iteration": live_hash == resumed["output_sha256"]}
                    if not checks[arm]["save_restore_byte_identical"] or not checks[arm]["same_next_iteration"]:
                        raise RuntimeError(f"{arm}: recovery validation failed")
        assert len(self.stage_data)==21
        result = {"protocol_sha256":digest(PROTOCOL), "binary_sha256":digest(EXE),
                  "raw_shard_sha256":files, "recovery":checks, "workspace_peak_bytes_sampled":self.peak_disk}
        with (self.out/"integration.json").open("x",encoding="utf8") as f:
            json.dump(result, f, indent=2)
        subprocess.run([sys.executable,HERE/"score.py",self.out,self.out/"score.json"],check=True,
                       env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})


if __name__ == "__main__":
    Pilot(Path(sys.argv[1])).run()
