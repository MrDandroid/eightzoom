"""Lossless static test of a 64-bit key plus 32-bit shard-local slot descriptor."""
from pathlib import Path
import json
import struct
import hashlib

import numpy as np

ROOT=Path("E:/eightzoom/outputs")
ROW=np.dtype([("key","<u8"), ("offset","<u8"), ("n","u1"), ("pre","u1")])
MASK=(1<<27)-1

def audit(file):
    with file.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==json.loads(file.with_name("complete.json").read_bytes())["checkpoint_sha256"]
    with file.open("rb") as f:
        magic,rows,slots=struct.unpack("<8sQQ",f.read(24))
        assert magic==b"PLBP4\0\0\0" and slots<=MASK+1
        rows_h=hashlib.sha256()
        dec_h=hashlib.sha256()
        for start in range(0,rows,65536):
            b=f.read(18*min(65536,rows-start))
            a=np.frombuffer(b,dtype=ROW)
            assert (a["n"]>0).all() and (a["n"]<=15).all() and (a["pre"]<=1).all() and (a["offset"]<=MASK).all() and (a["key"]!=0).all()
            descriptors=a["offset"].astype("<u4") | a["n"].astype("<u4")<<27 | a["pre"].astype("<u4")<<31
            assert (descriptors!=0).all()
            # A packed structure (or separate atomic arrays) costs 12 B per index slot, without u64 padding.
            payload=a["key"].tobytes()+descriptors.tobytes()
            assert len(payload)==12*len(a)
            out=np.empty(len(a),dtype=ROW)
            out["key"]=np.frombuffer(payload,dtype="<u8",count=len(a))
            d=np.frombuffer(payload,dtype="<u4",offset=8*len(a))
            out["offset"]=d&MASK
            out["n"]=(d>>27)&15
            out["pre"]=d>>31
            decoded=out.tobytes()
            assert decoded==b
            rows_h.update(b); dec_h.update(decoded)
        return {"source":str(file),"rows":rows,"slots":slots,"full_key_bits":64,"max_cells_per_shard":1<<27,
                "online_index_slot_size_proposed":12,"online_index_slot_size_current":16,
                "original_records_sha256":rows_h.hexdigest(),"decoded_records_sha256":dec_h.hexdigest()}

if __name__=="__main__":
    paths=[ROOT/f"v6-150m-to-300m-local-validation/jobs/seed-{s}/checkpoint-300000000/blueprint.bin" for s in (11,22,33)]
    paths.append(ROOT/"v7-full-history-engineering-v1/zero-iteration/checkpoint-800/blueprint.bin")
    results=[audit(p) for p in paths]
    Path(__file__).with_name("index-roundtrip.json").write_text(json.dumps({
        "scope":"Exact slot descriptor for existing sample with all offsets below 2^27. More cells require independently addressed shards or overflow handling; the actual trainer, checkpoint average and sparse fill use global offsets and would need explicit mappings. No concurrent runtime or paging tested.","results":results},indent=2),encoding="utf8")
    print([(e["rows"],e["original_records_sha256"]==e["decoded_records_sha256"]) for e in results])
