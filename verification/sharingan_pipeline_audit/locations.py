"""Locate original records/byte offsets for every common probe and authentic root witness."""
import collections,gzip,json
from pathlib import Path
import numpy as np
from .inventory import BASE,sha
from .run import OUT,save
from verification.sharingan_training.export_audit import state

def main():
    rows=collections.defaultdict(list)
    for file in ('common-probe21-probability-checked.jsonl','authentic-training-root-witnesses.jsonl'):
        for i,line in enumerate((OUT/file).open()):
            r=json.loads(line);rows[(r['seed'],r['checkpoint'])].append((file,i,r))
    count=0;present=0
    with gzip.open(OUT/'record-locations.jsonl.gz','wt',encoding='utf-8',compresslevel=1)as out:
        for(seed,t),items in sorted(rows.items()):
            d=BASE/f'seed-{seed}'/f'it-{t}';raw,a=state(d/'blueprint.bin');export,fa=state(d/'final.bin')
            ro=np.argsort(raw['key']);eo=np.argsort(export['key']);rk=raw['key'][ro];ek=export['key'][eo]
            for file,line,r in items:
                h=r.get('hist_key',r.get('trainer_hist_key'));b=r.get('bucket',r.get('trainer_bucket'))
                # Independent integer implementation of upstream Store::infoset_key.
                m=(1<<64)-1;key=(h^(((b+1)*0x9E3779B97F4A7C15)&m));key=((key^(key>>30))*0xBF58476D1CE4E5B9)&m;key=((key^(key>>27))*0x94D049BB133111EB)&m;key=(key^(key>>31))|1
                ri=int(np.searchsorted(rk,key));ei=int(np.searchsorted(ek,key));found=ri<len(rk)and int(rk[ri])==key
                assert found==(ei<len(ek)and int(ek[ei])==key)
                rec=dict(seed=seed,checkpoint=t,reference_file=file,reference_line_zero_based=line,history=h,bucket=b,infoset_key=key,present=found)
                if found:
                    rx=int(ro[ri]);ex=int(eo[ei]);rr=raw[rx];er=export[ex];assert rr['offset']==er['offset']and rr['n']==er['n']
                    off=int(rr['offset']);n=int(rr['n']);regret=a[off:off+n].tolist();prob=fa[off:off+n].astype('f8');prob/=prob.sum()
                    rec.update(raw_index_record_byte_offset=24+18*rx,export_index_record_byte_offset=24+18*ex,
                        raw_regret_arena_byte_offset=24+18*len(raw)+4*off,export_probability_byte_offset=24+18*len(export)+4*off,
                        slot_offset=off,actions=n,raw_regrets=regret,export_probability=prob.tolist())
                    present+=1
                out.write(json.dumps(rec,separators=(',',':'))+'\n');count+=1
    save(OUT/'record-location-check.json',dict(records=count,present=present,missing=count-present,independent_key_mix_and_full_index_checked=True,
        checkpoints=len(rows),source_files=['common-probe21-probability-checked.jsonl','authentic-training-root-witnesses.jsonl']))
    print(json.dumps(dict(records=count,present=present,checkpoints=len(rows))))

if __name__=='__main__':main()
