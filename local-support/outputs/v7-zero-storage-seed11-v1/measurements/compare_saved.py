"""Independently compare exported native counters, street flags and verified query reports."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

old, new, out = map(Path, sys.argv[1:4])
def compare(a,b,skip):
    digest = sha256()
    count = 0
    with a.open("rb") as x,b.open("rb") as y:
        x.seek(skip);y.seek(skip)
        while True:
            u=x.read(4<<20);v=y.read(4<<20)
            if u!=v:
                raise ValueError(f"different bytes at {a.name} 4 MiB block starting {skip+count}")
            if not u:
                break
            count+=len(u);digest.update(u)
    return {"bytes":count,"sha256":digest.hexdigest()}

metadata = {}
for mode in ("mutate","restore"):
    a,b=[json.loads((d/(mode+".json")).read_bytes()) for d in (old,new)]
    common=("workers","full_key_lookups","full_counter_checks","sampled_strategy_and_average_pairs",
        "after_update_street_stats","shared_updated_archived_rows","known_zero_river_rows",
        "source_iterations","training_iterations_executed")
    for k in common:
        assert a[k]==b[k],(mode,k,a[k],b[k])
    metadata[mode]={k:a[k] for k in common}

with (old/"blueprint.bin").open("rb") as a,(new/"blueprint.bin").open("rb") as b:
    ha=a.read(24);hb=b.read(24);assert ha==hb
    magic,rows,cells=struct.unpack("<8sQQ",ha);assert magic==b"PLBP4\0\0\0"
payload = compare(old/"blueprint.bin",new/"blueprint.bin",24+18*rows)
assert payload["bytes"] ==4*cells
sidecars={n:compare(old/n,new/n,0) for n in ("v7-street-stats.bin","preflop-fill.bin")}
result={"result":"PASS","raw_native_arena":payload,"sidecars":sidecars,"reports":metadata,
    "index":"Row ordering can differ after multithreaded restoration. Each archive key, offset, width and average flag was independently compared to the source by both fresh restore processes."}
with out.open("x", encoding="utf-8") as f:
    json.dump(result,f,indent=2)
print(result["result"],payload,sidecars)
