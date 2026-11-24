"""Bounded synthetic standard-layout files on E:; no downloaded strategy data."""
import json
from pathlib import Path
import os
import time
from .fixture import write_dense_stress

ROOT=Path('E:/eightzoom-runtime-compat-v1')
def main():
    if ROOT.exists():raise RuntimeError('Do not overwrite a prior experiment directory')
    if not ROOT.parent.exists():raise RuntimeError('E: unavailable')
    ROOT.mkdir();buckets=ROOT/'buckets-synthetic';buckets.mkdir()
    pattern=b''.join((i.to_bytes(2,'little') for i in range(200)))
    chunk=pattern*4096;t=time.monotonic()
    lengths={'flop':1286792,'turn':13960050,'river':123156254}
    for name,count in lengths.items():
        remaining=count*2
        with (buckets/(name+'.u16')).open('xb') as f:
            while remaining:
                size=min(remaining,len(chunk));f.write(chunk[:size]);remaining-=size
            f.flush();os.fsync(f.fileno())
    (buckets/'meta.txt').write_bytes(b'buckets 200 200 200\n')
    stress=write_dense_stress(ROOT/'stress-1g.plcp')
    report={'synthetic':True,'no_poker_training':True,'no_pretrained_weights':True,
      'root':str(ROOT),'bucket_lengths':lengths,'bucket_rule':'isomorphism_index %200; arbitrary testing values, not equity clusters',
      'stress':stress,'generation_seconds':time.monotonic()-t,'physical_writes':'dense, not a sparse file; OS write cache is not purged'}
    out=Path('experiments/generated/sharingan-runtime-v1/generation.json')
    out.write_bytes((json.dumps(report,indent=2)+'\n').encode());print(json.dumps(report))
if __name__=='__main__':main()
