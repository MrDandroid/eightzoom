"""Read-only rerun of the historical bucket-neighbor audit on the verified seed-11 checkpoint."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import psutil

here = Path(__file__).absolute().parent
ck = Path("E:/eightzoom/outputs/v7-disk-live-seed11/run/checkpoint-2571670")
src = Path("E:/eightzoom/outputs/v7-seed11-alias-audit-v1/checkpoint/bucket_neighbors.rs")
raw = here / "raw.json"
out = here / "verified-bucket-neighbors.json"
exe = here / "bucket_neighbors.exe"
def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

started = time.monotonic()
meta = json.loads((ck / "complete.json").read_text(encoding="utf-8-sig"))
assert meta["iteration"] == 2571670 and meta["seed"] == 11
assert meta["checkpoint_sha256"] == "c11e475b3f0f99e0d3cd9437c2028460fff128b857cd80afd8d99609e1666695"
assert meta["street_stats_sha256"] == "d1c23beae6331f83e0357fd03026606966eb540211a5f869ebc9d9c3d794eb86"
assert digest(ck / "blueprint.bin") == meta["checkpoint_sha256"]
assert digest(ck / "v7-street-stats.bin") == meta["street_stats_sha256"]
assert digest(src) == "2492ac661e20c70ef1fe0977f349d68089c5701ae0c9445fab46e4667daf434c"
checked = time.monotonic()
floor = 4 * 1024**3
low_ram = psutil.virtual_memory().available
if low_ram < floor + 6 * 1024**3:
    raise RuntimeError("insufficient headroom for the bounded audit")
peak = private_peak = 0
with raw.open("x", encoding="utf8") as target, subprocess.Popen([str(exe),str(ck)],stdout=target) as child:
    probe=psutil.Process(child.pid)
    while child.poll() is None:
        avail=psutil.virtual_memory().available
        low_ram=min(low_ram,avail)
        if avail < floor:
            child.terminate()
            raise RuntimeError("resource floor")
        try:
            mem=probe.memory_info()
            peak=max(peak, mem.rss, getattr(mem,"peak_wset",0))
            private_peak=max(private_peak,getattr(mem,"private",0),getattr(mem,"peak_pagefile",0))
        except psutil.NoSuchProcess:
            pass
        time.sleep(.1)
    if child.returncode != 0:
        raise RuntimeError(f"audit failed: {child.returncode}")
done = time.monotonic()
data=json.loads(raw.read_text())
assert (data['rows'],data['cells']) == (492402419,1988824579)
def wilson(k,n):
    z=1.959963984540054
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    margin=z*((p*(1-p)+z*z/(4*n))/n)**.5/(1+z*z/n)
    return [center-margin, center+margin]
for which in ('postflop_singletons','postflop_repeaters'):
    sample=data[which]
    k,n=sample['no_possible_bucket_sibling'],sample['sample']
    sample['no_candidate_fraction']=k/n
    sample['wilson95_no_candidate_fraction']=wilson(k,n)
data.update(source_checkpoint_sha256=meta['checkpoint_sha256'],
            source_sidecar_sha256=meta['street_stats_sha256'],
            audit_src_sha256=digest(src), binary_sha256=digest(exe),
            audit_wall_seconds=done-checked, checking_sha_seconds=checked-started,
            peak_working_set_bytes=peak, peak_private_bytes=private_peak,
            minimum_available_system_memory_bytes=low_ram,
            note="Stratified deterministic reservoir sampling of stored postflop rows; negative is definitive for a distinct observed same-public-key other-bucket row assuming standard physical-key semantics and matching legal shape. Positive is algebraic compatibility, not proof of shared public state or path. No counts of distinct action sequences are inferred from these rates.",
            training_iterations=0)
with out.open("x",encoding="utf8") as f:
    json.dump(data,f,indent=2)
print(json.dumps(data,indent=2))
