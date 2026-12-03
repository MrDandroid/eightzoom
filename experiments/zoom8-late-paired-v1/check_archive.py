"""Validate the probability records in the frozen late-model temporal archive, without playing hands."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
import psutil


MAX_ACTIONS = 24
MIXED = np.uint32(0x80000000)
DESC = np.dtype([("offset","<u8"),("bytes","<u4"),("reserved","<u4")])
HERE = Path(__file__).resolve().parent
MIB = 1 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Guard:
    def __init__(self):
        self.last = 0
        self.free = psutil.virtual_memory().available
        self.peak = 0
        self.observer = psutil.Process()

    def sample(self):
        now = time.monotonic()
        if now - self.last < .2:
            return
        self.last = now
        self.free = min(self.free, psutil.virtual_memory().available)
        self.peak = max(self.peak,self.observer.memory_info().rss)
        require(self.free >= 4*1024*MIB and psutil.disk_usage(HERE.drive+"/").free >= 50*1024*MIB,
                "system protection floor")


def frozen_json(path, expected):
    blob = Path(path).read_bytes()
    require(hashlib.sha256(blob).hexdigest() == expected, "wrong frozen input "+str(path))
    return json.loads(blob)


def validate_codes(data, frames, n_mixed):
    events = np.frombuffer(data,dtype="<u4").reshape(-1,2)
    require((events[:,0] < frames).all(), "invalid frame index")
    codes = events[:,1]
    ref = codes >= MIXED
    require(((codes[ref] & ~MIXED) < n_mixed).all(), "invalid mixed reference")
    pure = codes[(codes != 0) & ~ref]
    n = pure & 0xff
    require(((n >= 1) & (n <= MAX_ACTIONS) & (((pure>>8)&7) == 5)
             & ((pure>>19) == 0) & (((pure>>11)&255) < n)).all(), "invalid pure event")
    return Counter(pure_events=len(pure), omitted_events=int(np.count_nonzero(codes == 0)),
                   mixed_events=int(np.count_nonzero(ref)))


def validate_probabilities(desc,data,offset):
    # The frozen writer lays out mixed payloads consecutively, in descriptor order.
    sizes = desc["bytes"].astype(np.int64)
    offs = desc["offset"]
    require((desc["reserved"] == 0).all() and int(offs[0]) == offset
            and (offs[1:] == offs[:-1]+desc["bytes"][:-1]).all(), "invalid mixed descriptor")
    require(((sizes >= 8) & (sizes <= 4+4*MAX_ACTIONS) & (sizes%4 == 0)).all(), "invalid payload size")
    require(len(data) == int(sizes.sum()), "truncated mixed payload")
    index = ((offs-offset)//4).astype(np.intp)
    words = np.frombuffer(data,dtype="<u4")
    meta = words[index]
    actions = (meta&255).astype(np.intp)
    require(((4*(actions+1)==sizes) & (actions>=1) & (actions<=MAX_ACTIONS)
             & ((meta>>8)==6)).all(), "invalid mixed mode, action count, selection or flags")
    values = words.view("<f4")
    uniform = np.float32(1.0)/actions.astype("<f4")
    sums = np.zeros(len(meta),dtype=np.float64)
    all_uniform = np.ones(len(meta),dtype=bool)
    binary = np.ones(len(meta),dtype=bool)
    ones = np.zeros(len(meta),dtype=np.uint8)
    for slot in range(int(actions.max())):
        rows = np.flatnonzero(actions > slot)
        p = values[index[rows]+slot+1]
        require((np.isfinite(p) & (p>=0) & (p<=1)).all(), "invalid probability")
        sums[rows] += p
        all_uniform[rows] &= p.view("<u4") == uniform[rows].view("<u4")
        binary[rows] &= (p==0) | (p==1)
        ones[rows] += (p==1)
    errors = np.abs(sums-1.0)
    require((errors <= 1e-6).all() and not all_uniform.any() and not (binary & (ones==1)).any(),
            "invalid normalization or pure/uniform row encoded as mixed")
    return float(errors.max())


def inspect_segment(record,profile,guard):
    count = Counter()
    max_error = 0.
    path = Path(record["path"])
    digest = hashlib.sha256()
    require(path.stat().st_size == record["bytes"], "wrong physical length")
    with path.open("rb") as f, path.open("rb") as payload:
        def take(size):
            guard.sample()
            data = f.read(size)
            require(len(data) == size, "short read")
            digest.update(data)
            return data

        magic, hlen = struct.unpack("<8sI",take(12))
        require(magic == b"Z8TMP001" and hlen <= 16*MIB, "bad segment format")
        h = json.loads(take(hlen))
        require(h["format"] == "zoom8-lossless-temporal-f32-v1" and h["profile"] == profile
                and len(h["frames"]) == record["frames"] and h.get("first_frame",0) == record["first_frame"],
                "segment frame/profile mismatch")
        # Include the key table in the frozen file digest, bounding each read.
        remaining = 24*h["keys"]
        while remaining:
            k = min(remaining,4*MIB)
            take(k)
            remaining -= k
        for i in range(0,h["events"],262144):
            count.update(validate_codes(take(8*min(262144,h["events"]-i)),len(h["frames"]),h["mixed"]))
        payload.seek(f.tell()+16*h["mixed"])
        offset = 0
        for i in range(0,h["mixed"],65536):
            desc = np.frombuffer(take(16*min(65536,h["mixed"]-i)),dtype=DESC)
            size = int(desc["bytes"].sum(dtype=np.uint64))
            require(size <= len(desc)*4*(MAX_ACTIONS+1) and offset+size<=h["payload_bytes"], "unbounded payload")
            max_error = max(max_error,validate_probabilities(desc,payload.read(size),offset))
            offset += size
        require(offset == h["payload_bytes"], "unreferenced payload")
        remaining = offset
        while remaining:
            k = min(remaining,4*MIB)
            take(k)
            remaining -= k
        # Check both the file's internal trailing hash and its externally frozen SHA256.
        body = digest.hexdigest()
        require(take(32).hex() == body and not f.read(1) and digest.hexdigest() == record["sha256"],
                "segment checksum mismatch")
    count.update(mixed_records=h["mixed"], frames=record["frames"], events=h["events"], bytes=record["bytes"])
    return count,max_error


def run(output):
    start = time.monotonic()
    guard = Guard()
    guard.sample()
    freeze = json.loads((HERE/"freeze.json").read_bytes())
    model = next(m for m in freeze["models"] if m["stage"]==2_009_000)
    manifest = frozen_json(model["manifest"],model["sha256"])
    archive = manifest["storage_archive"]
    index = frozen_json(archive["path"],archive["sha256"])
    counts = Counter()
    max_error = 0.
    for i, record in enumerate(index["chunks"],1):
        require(record["first_frame"]==counts["frames"],"noncontiguous segments")
        result,err = inspect_segment(record,manifest["profile"],guard)
        counts.update(result)
        max_error = max(err,max_error)
        if i%10==0:
            print("verified",i,"of",len(index["chunks"]),"segments",flush=True)
    require(counts["frames"]==len(manifest["snapshots"]) and counts["events"]==
            counts["pure_events"]+counts["mixed_events"]+counts["omitted_events"], "event/frame coverage")
    out = dict(checkpoint_sha256=model["sha256"], archive_index_sha256=archive["sha256"],segments=len(index["chunks"]),
               counts=dict(counts), all_segment_sha256_and_body_checksums_pass=True,
               all_pure_codes_and_mixed_references_valid=True, all_mixed_masks_shapes_and_probabilities_valid=True,
               maximum_mixed_normalization_error=max_error, normalization_tolerance=1e-6,
               elapsed_seconds=time.monotonic()-start, sampled_peak_rss=guard.peak,
               sampled_min_system_available=guard.free)
    with output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(out,f,allow_nan=False,indent=2)
        f.write("\n")
    print(json.dumps(out),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
