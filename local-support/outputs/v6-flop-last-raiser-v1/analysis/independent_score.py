"""Reconstruct main full-hand differences from changed rule cells, without score.py."""
import json

from pathlib import Path

import numpy as np
root=Path(__file__).resolve().parents[1]
rec=np.dtype([("P","<Q"),("H","<I"),("R","B"),("base","B"),("positive","B"),("pad","B"),("orig","<i4"),("ck","<i4"),("bet","<i4")])
x=np.memmap(root/"final"/"data.bin",dtype=rec, mode="r").reshape(-1,3,5,8)
book=np.load(root/"fit"/"rules.npz")
ns=[11,22,33]; stats=np.zeros((len(x),3,5),np.int64); z=0
for s,seed in enumerate(ns):
    pre=f"s{seed}_"
    keys=book[pre+"keys"]; a=book[pre+"a"]; b=book[pre+"b"]
    ir,ic=np.nonzero(b!=a[:,None])
    active={(int(keys[i][0]),int(keys[i][1]),int(r)): int(b[i,r])-int(a[i]) for i,r in zip(ir,ic)}
    for i in range(0,len(x),2048):
        sub=x[i:i+2048,s]; dd,ff,hh=np.nonzero(sub["positive"])
        v=sub[dd,ff,hh]
        sign=np.fromiter((active.get((int(k),int(h),int(r)),0) for k,h,r in zip(v["P"],v["H"],v["R"])),np.int8,count=len(v))
        z+=np.count_nonzero(sign)
        np.add.at(stats[i:i+2048,s],(dd,ff),sign*(v['bet']-v['ck']))
point=(stats[:,:,:3].sum(axis=(1,2))+.5*stats[:,:,3:].sum(axis=(1,2)))/(3*4*8)*100/200
by_source=stats.mean(axis=(0,1))*(100/200)/8
out={"changed_raw_rows":int(z),"pooled":float(point.mean()),"standard_error":float(point.std(ddof=1)/np.sqrt(len(x))),"five_layout_means":by_source.tolist()}
print(out)
(root/"qa"/"independent-score.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")

