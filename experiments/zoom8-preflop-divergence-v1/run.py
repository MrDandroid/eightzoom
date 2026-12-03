"""Run the frozen paired study, verify the previous experiment, then unlock one confirmation."""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

from protocol import GROUPS, HERE, OUTPUT, publish, read, sha

SEALED = "0214be1059f0ed25ba22b47f1abd48561be9181fbc261d38a5a26ef9460a2927"
EXE = OUTPUT.parent / (HERE.name + "-build") / "target/release/preflop_divergence.exe"
GIB = 2**30


def deck_overlap(spec):
    # These are the initial deal RNG inputs, before the evaluator's final bijective mix.
    mask = (1 << 64) - 1

    def mix(x):
        x = (x + 0x9e3779b97f4a7c15) & mask
        x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
        return x ^ (x >> 31)

    def inputs(schedule):
        return {schedule["deck_seed"] ^ mix(i) for i in range(schedule["clusters"])}

    return len(inputs(spec) & inputs(spec["confirmation"]))


class Resources:
    def __init__(self, path):
        self.path = path
        self.start = time.monotonic()
        self.peak = 0
        self.min_ram = psutil.virtual_memory().available
        self.min_disk = shutil.disk_usage(path).free

    def sample(self, native=None):
        self.min_ram = min(self.min_ram, psutil.virtual_memory().available)
        self.min_disk = min(self.min_disk, shutil.disk_usage(self.path).free)
        if native is not None:
            try:
                self.peak = max(self.peak, native.memory_info().rss)
            except psutil.NoSuchProcess:
                pass
        if self.min_ram < 4*GIB or self.min_disk < 50*GIB:
            raise RuntimeError("system memory or disk floor crossed")

    def result(self):
        return dict(wall_seconds=time.monotonic()-self.start, sampled_native_peak_rss_bytes=self.peak,
                    min_system_available_bytes=self.min_ram, min_disk_free_bytes=self.min_disk)


def checked(program, native, resources):
    with subprocess.Popen([str(x) for x in program]) as proc:
        try:
            while proc.poll() is None:
                resources.sample(native)
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, program)


def phase_report(base, phase, native, resources):
    freeze = HERE / "freeze.json"
    raw = base / "raw" / (phase + ".jsonl")
    verified = base / (phase + ".verified.json")
    verification = [sys.executable, HERE/"verify.py", freeze, raw, verified, "--phase", phase]
    scoring = [sys.executable, HERE/"score.py", freeze, raw, base/(phase+".result.json"), "--receipt", verified]
    if phase == "confirmation":
        verification.extend(["--selection", base / "raw/selection.json", "--integrity", base / "raw/integrity.json"])
        scoring.extend(["--diagnostic-result", base/"discovery.result.json"])
    print("Verifying", phase, flush=True)
    checked(verification, native, resources)
    print("Scoring", phase, flush=True)
    checked(scoring, native, resources)


def run(base):
    freeze = HERE/"freeze.json"
    if sha(freeze) != SEALED:
        raise ValueError("protocol changed")
    spec = read(freeze)
    if deck_overlap(spec):
        raise ValueError("discovery/confirmation RNG streams overlap at a cluster root")
    if base == OUTPUT.parent or not base.is_relative_to(OUTPUT.parent):
        raise ValueError("choose a new directory in experiments/generated")
    for model in spec["models"].values():
        if sha(model["manifest"]) != model["sha256"]:
            raise ValueError("changed checkpoint manifest")
    exe_sha = sha(EXE)
    base.mkdir(exist_ok=False, parents=True)
    raw = base/"raw"
    resources = Resources(base)
    resources.sample()
    cmd = [EXE, spec["models"]["early"]["manifest"], spec["models"]["late"]["manifest"], spec["buckets"],
           spec["clusters"], spec["deck_seed"], spec["confirmation"]["clusters"], spec["confirmation"]["deck_seed"], raw]
    with (base/"native.log").open("xb") as log, subprocess.Popen(
            [str(x) for x in cmd], stdout=log, stderr=subprocess.STDOUT) as proc:
        native = psutil.Process(proc.pid)
        try:
            while not (raw/"discovery.ready").exists():
                resources.sample(native)
                if proc.poll() is not None:
                    raise RuntimeError(f"simulation ended before verification: {proc.returncode}")
                time.sleep(.5)
            phase_report(base, "discovery", native, resources)
            result = read(base/"discovery.result.json")
            group = result["selected_for_confirmation"]
            if group is not None and group not in GROUPS:
                raise ValueError("unknown selected group")
            selection = dict(selected=group, freeze_sha256=SEALED, discovery_result_sha256=sha(base/"discovery.result.json"),
                             discovery_raw_sha256=sha(raw/"discovery.jsonl"),
                             discovery_verified_sha256=sha(base/"discovery.verified.json"))
            publish(raw/"selection.new", selection)
            os.rename(raw/"selection.new", raw/"selection.json")
            print("Selection locked:", group, flush=True)
            while proc.poll() is None:
                resources.sample(native)
                time.sleep(.5)
            if proc.returncode:
                raise RuntimeError(f"simulation failed ({proc.returncode}): {log.name}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    phases = ["discovery"]
    if group is not None:
        phase_report(base, "confirmation", None, resources)
        phases.append("confirmation")
    receipt = resources.result()
    receipt.update(freeze_sha256=SEALED, exe_sha256=exe_sha, overlap_of_deal_rng_inputs=0, command=[str(x) for x in cmd],
                   selection=selection, native_log_sha256=sha(base/"native.log"), integrity_sha256=sha(raw/"integrity.json"),
                   raw_sha256={p:sha(raw/(p+".jsonl")) for p in phases},
                   result_sha256={p:sha(base/(p+".result.json")) for p in phases},
                   verified_sha256={p:sha(base/(p+".verified.json")) for p in phases})
    publish(base/"run.json", receipt)
    print("Verified", ", ".join(phases), "at", base, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    run(parser.parse_args().out.resolve())
