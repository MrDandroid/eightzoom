"""Read every postflop row tagged never-updated and check its archived regret cells."""
from pathlib import Path
import json
import hashlib
import struct
import sys
import numpy as np

root = Path(sys.argv[1])
m = json.loads((root/"complete.json").read_bytes())
rawpath = root/"blueprint.bin"
statpath = root/"v7-street-stats.bin"
for path, field in [(rawpath,"checkpoint_sha256"), (statpath,"street_stats_sha256")]:
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == m[field]
raw = np.memmap(rawpath, mode="r", dtype=np.uint8)
magic, n, used = struct.unpack_from("<8sQQ",raw)
assert (magic,n,used)==(b"PLBP4\0\0\0",m["infosets"],m["slots"])
record_type = np.dtype([("key","<u8"),("offset","<u8"),("actions","u1"),("pre","u1")])
records = np.ndarray((n,),record_type,raw,24)
cells = np.ndarray((used,),"<i4",raw,24+18*n)
assert len(raw)==24+18*n+4*used
flags = np.zeros((used+31)//32, dtype="<u8")
with statpath.open("rb") as f:
    assert struct.unpack("<8s5Q",f.read(48))==(b"V7STAT01",m["iteration"],0,0,n,used)
    f.read(128)
    for i in range(0, len(flags), 1024):
        size=min(1024,len(flags)-i)
        tag=f.read(1)
        if tag==b"\1": flags[i:i+size]=np.frombuffer(f.read(8*size),"<u8")
        else: assert tag==b"\0"
    assert not f.read(1)
counts=np.zeros((4,9),dtype=np.int64)
nonzero=0
for i in range(0,n,240000):
    chunk=records[i:i+240000]
    post=chunk[chunk["pre"]==0]
    offset=post["offset"]; actions=post["actions"]
    bits=((flags[offset//32] >> (2*(offset%32))) & 3).astype("u1")
    counts+=np.bincount((bits*9+actions).astype(int),minlength=36).reshape(4,9)
    cold=bits<2
    offset=offset[cold]; actions=actions[cold]
    for j in range(8):
        nonzero+=int(np.count_nonzero(cells[offset[actions>j]+j]))
assert nonzero==0
order=["once_no_change","repeated_no_change","once_changed","repeated_changed"]
summary={k:dict(rows=int(cnt.sum()),regret_cells=int(cnt @ np.arange(9)),by_action_count=cnt.tolist()) for k,cnt in zip(order,counts)}
assert sum(s["rows"] for s in summary.values())==sum(m["street_stats"][s]["new_rows"] for s in ("flop","turn","river"))
out=dict(iteration=m["iteration"],postflop=summary,nonzero_cells_in_never_updated_rows=nonzero,
         checkpoint_sha256=m["checkpoint_sha256"],street_stats_sha256=m["street_stats_sha256"])
print(json.dumps(out,indent=2))
