"""Query the two equal V2 keys against frozen published averages and score conditional regret."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from prepare import HERE, GENERATED, OUT, put, read, ref


def get_weights(meta,key):
    file=Path(meta["file"])
    with file.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=meta["sha256"]:raise ValueError("model SHA mismatch")
        f.seek(0)
        magic,n,slots=struct.unpack("<8sQQ",f.read(24))
        if magic!=b"PLBP4\0\0\0" or file.stat().st_size!=24+18*n+slots*4:raise ValueError("invalid native model")
        typ=np.dtype([("k","<u8"),("offset","<u8"),("n","u1"),("phi","u1")])
        matches=[]
        for start in range(0,n,65536):
            rows=np.fromfile(f,dtype=typ,count=min(65536,n-start))
            matches.extend(rows[rows["k"]==key])
        if len(matches)!=1 or matches[0]["n"]!=2 or matches[0]["phi"]!=0:raise ValueError("missing or wrong river row")
        offset=int(matches[0]["offset"])
        if offset+2>slots:raise ValueError("row overrun")
        f.seek(24+18*n+4*offset)
        weights=struct.unpack("<ii",f.read(8))
        if min(weights)<0 or sum(weights)<=0:raise ValueError("nonlearned or corrupt fixture")
    return weights


def measure():
    r=read(HERE/"receipts/exact-alias.json")
    key=ref.public.scramble(r["public_key"]^(((r["hero_bucket"]+1)*ref.public.GOLDEN)&ref.public.MASK))|1
    data={"table_key":key,"models":{}}
    for family,arm in [("zoom8-mixed-holdout-v2","late"),("zoom8-mixed-rank-scale-v1","at4194304")]:
        freeze=read(GENERATED/family/"freeze.json")
        for seed in (11,22,33):
            meta=freeze["models"][f"{arm}-{seed}"]
            w=get_weights(meta,key)
            p=w[1]/sum(w)
            data["models"][f"{arm}-{seed}"]=dict(model_sha256=meta["sha256"],fold_call_weights=w,
                both_state_call_probability=p,conditional_ev_loss_bb_80=(1-p)*3.63,conditional_ev_loss_bb_150=p*11.1)
    data["best_possible_equal_weight_two_state_mean_loss_bb"]=3.63/2
    data["note"]="Conditional losses only under this specified blocker-safe range; empirical incidence unknown."
    return data


if __name__=="__main__":
    data=measure()
    put(OUT/"conditional-policy.json",data)
    print(json.dumps(data))
