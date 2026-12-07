"""Read-only lower bound on write working set from two adjacent existing V6 checkpoints."""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

BASE = Path("E:/eightzoom/outputs/v6-150m-to-300m-local-validation/jobs")
DTYPE = np.dtype([("key","<u8"),("offset","<u8"),("actions","u1"),("avg","u1")])


def read(path):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == json.loads(path.with_name("complete.json").read_bytes())["checkpoint_sha256"]
    with path.open("rb") as f:
        sig, rows, cells = struct.unpack("<8sQQ", f.read(24))
    assert sig == b"PLBP4\0\0\0" and path.stat().st_size == 24 + 18 * rows + 4 * cells
    slots = np.memmap(path, dtype=DTYPE, mode="r", offset=24, shape=(rows,))
    data = np.memmap(path,dtype="<i4", mode="r",offset=24+18*rows,shape=(cells,))
    return slots, data


def main(seed):
    root = BASE/f"seed-{seed}"
    first, a = read(root/"checkpoint-298592000/blueprint.bin")
    second, b = read(root/"checkpoint-300000000/blueprint.bin")
    # Stable insert offsets are verified by key+offset+arity+average flag for every old row.
    start = np.argsort(first["offset"])
    end = np.argsort(second["offset"])
    for i in range(0,len(start),1 << 15):
        j = min(i+(1<<15), len(start))
        assert np.array_equal(first[start[i:j]], second[end[i:j]])
    different = a != b[:len(a)]
    page_stats = {}
    for cells in (64,1024):
        n = (len(a)+cells-1)//cells
        changed = int(np.add.reduceat(different,range(0,len(a),cells)).astype(bool).sum())
        page_stats[str(cells)] = {"blocks":n,"changed_blocks":changed,"fraction":changed/n}
    return {"seed":seed,"from":298592000,"to":300000000,"original_cells":len(a),"original_rows":len(first),
            "added_cells":len(b)-len(a),"changed_old_cells":int(different.sum()),"changed_old_blocks":page_stats}

if __name__ == "__main__":
    rows=[main(seed) for seed in (11,22,33)]
    Path(__file__).with_name("dirty-bounds.json").write_text(json.dumps({
        "comparison":"lower bound: net change between two verified native snapshots, old row identity and offset verified; same value at both ends can still have had intermediate writes","results":rows}, indent=2),encoding="utf8")
    for row in rows: print(row["seed"],row["changed_old_cells"]/row["original_cells"], row["changed_old_blocks"])
