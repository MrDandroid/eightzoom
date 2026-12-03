"""Direct PLBP4 policy-table audit of the frozen native trace sample."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import time

from verify import HERE, SEALED, check, previous, public, publish, read, sha


def collect_post_rows(hand, wanted):
    for event in hand["events"]:
        if not event["street"]:
            continue
        key = public.scramble(event["hist_key"] ^ ((event["bucket"]+1)*public.GOLDEN & public.MASK)) | 1
        expected = (event["source"], tuple(event["probs"]))
        check(wanted.setdefault(key,expected) == expected, "same postflop table key produced different policy")


def verify_post_binary(path, wanted, expected_sha256):
    """Read every PLBP4 index key, then seek only the sampled policy rows.

    The low-bit table is just a candidate filter. Only exact 64-bit key equality counts.
    Nothing from the Rust hash-table lookup or export decoder is used here.
    """
    import numpy as np
    counts, found = Counter(), {}
    index_type = np.dtype([("key","<u8"),("offset","<u8"),("n","u1"),("averaged","u1")])
    mask = (1<<20)-1
    possible = np.zeros(mask+1, dtype=bool)
    for key in wanted:
        possible[key & mask] = True
    with Path(path).open("rb") as stream:
        header = stream.read(24)
        digest = hashlib.sha256(header)
        magic,entries,slots = struct.unpack("<8sQQ",header)
        data_start = 24+entries*index_type.itemsize
        check(magic == b"PLBP4\0\0\0" and Path(path).stat().st_size == data_start+4*slots,
              "invalid independent average-policy table size or magic")
        for start in range(0,entries,1<<18):
            n = min(1<<18,entries-start)
            raw = stream.read(n*index_type.itemsize)
            digest.update(raw)
            block = np.frombuffer(raw,dtype=index_type,count=n)
            likely = possible[block["key"] & mask]
            for record in block[likely]:
                key = int(record["key"])
                if key in wanted:
                    check(key not in found and not record["averaged"], "duplicate key or preflop/postflop alias")
                    found[key] = int(record["offset"]), int(record["n"])
        while raw := stream.read(1<<22):
            digest.update(raw)
        check(digest.hexdigest() == expected_sha256, "independent policy table fingerprint differs")
        for key,(source,prob) in wanted.items():
            row = found.get(key)
            if row is None:
                check(source == "missing_uniform", "existing-policy claim for an absent postflop index key")
            else:
                offset,n = row
                check(n == len(prob) and 0 <= offset <= slots-n, "invalid independent policy-row dimensions")
                stream.seek(data_start+offset*4)
                weights = struct.unpack("<"+"i"*n,stream.read(4*n))
                check(all(w >= 0 for w in weights), "negative exported average-policy weight")
                total = sum(weights)
                calculated = tuple(w/total for w in weights) if total else (1/n,)*n
                check(source == ("matched" if total else "empty_uniform")
                      and all(abs(p-q)<2e-7 for p,q in zip(prob,calculated,strict=True)),
                      "exported policy row differs from traced probabilities or support")
            counts[source] += 1
    return dict(distinct_sampled_postflop_keys=len(wanted),independent_source_counts=dict(counts),
                complete_index_keys_scanned=entries,policy_sha256=expected_sha256)


def audit(freeze,directory,wait_seconds=0):
    f = read(freeze)
    check(sha(freeze) == SEALED, "source-table audit expected the existing frozen protocol")
    models = {}
    deadline = time.monotonic()+wait_seconds
    for model in f["models"]:
        label = f"seed-{model['seed']}-{model['stage']}"
        folder = directory/label
        inputs = previous.native_inputs(f,model)
        integrity = folder/"integrity.json"
        while not integrity.is_file() and time.monotonic() < deadline:
            time.sleep(1)
        check(integrity.is_file() and read(integrity)["consumed_sha256"] == inputs, "unfinished or unbound model run")
        wanted = {}
        raw_sha = {}
        for phase in ("replay","fresh"):
            path = folder/(phase+".jsonl")
            raw_sha[phase] = sha(path)
            with path.open("rb") as stream:
                header = json.loads(next(stream))
                check(header["consumed_sha256"] == inputs and header["phase"] == phase
                      and header["deck_seed"] == f[phase+"_deck_seed"], "trace/model identity differs")
                for c in range(32):
                    row = json.loads(next(stream))
                    check(row["type"] == "cluster" and row["cluster"] == c and len(row["hands"]) == 8,
                          "missing public audit sample")
                    for h in row["hands"]:
                        collect_post_rows(h,wanted)
        post = read(model["manifest"])["post_model"]
        result = verify_post_binary(post["path"],wanted,post["sha256"])
        result["native_trace_sha256"] = raw_sha
        models[label] = result
        print(label,result["independent_source_counts"],flush=True)
    return dict(accepted=True,freeze_sha256=SEALED,models=models)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("freeze","rawdir","receipt"):
        parser.add_argument(field,type=Path)
    parser.add_argument("--wait-seconds",type=float,default=0,help="allow another process to finish the frozen arms")
    args = parser.parse_args()
    publish(args.receipt,audit(args.freeze,args.rawdir,args.wait_seconds))
