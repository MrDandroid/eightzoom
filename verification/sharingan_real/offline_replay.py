"""Repeat actual native queries/games using only verified genuine cached pages; no HTTP."""
import hashlib
import json
import subprocess
import time
from .network import ROOT,DATA,DEADLINE,save
from .reference import parse_header
from .actual_validation import PageReader


def records(path):
    return [json.loads(x)for x in path.read_text(encoding='utf-8').splitlines()if x.strip()]


def repeat(mode,count):
    header=parse_header((ROOT/'real-header.bin').read_bytes())
    reader=PageReader(ROOT,header.file_len)
    reader.manifest[0]=dict(global_offset=0,length=4096,sha256=header.header_sha256)
    prior={r['id']:r for r in records(ROOT/(mode+'-native.jsonl'))if r.get('event')=='result'}
    refs={r['id']:r['reference']for r in records(ROOT/(mode+'-independent.jsonl'))}
    args=[str(ROOT/'target/release/sharingan-real-native.exe'),mode,str(DATA/'real-range-cache.plcp'),str(DATA/'buckets-200'),str(count)]
    if mode=='drive':args.append('32')
    p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(ROOT/('offline-'+mode+'-stderr.log')).open('xb'),text=True,encoding='utf-8',bufsize=1)
    n=0;latencies=[];wall=time.perf_counter();batch_start=None
    try:
        with (ROOT/('offline-'+mode+'-native.jsonl')).open('x',encoding='utf-8')as out,(DATA/'real-range-cache.plcp').open('rb',buffering=0)as sparse:
            for line in p.stdout:
                if time.time()>=DEADLINE:raise TimeoutError('original2hourdeadline')
                row=json.loads(line);out.write(json.dumps(row)+'\n')
                if row.get('event')=='requests':
                    batch_start=time.perf_counter();pages={0}
                    for request in row['requests']:
                        ref=refs[request['id']]
                        for span in ref['read_ranges']:
                            if span['length']:pages.update(range(span['offset']//4096*4096,(span['offset']+span['length']+4095)//4096*4096,4096))
                    intervals=[]
                    for start in sorted(pages):
                        size=reader.manifest[start]['length'];actual=reader.read(start,size)
                        sparse.seek(start)
                        if sparse.read(size)!=actual:raise ValueError('sparse bytes differ from verified downloaded page')
                        if intervals and intervals[-1][1]==start:intervals[-1][1]=start+size
                        else:intervals.append([start,start+size])
                    p.stdin.write(json.dumps(dict(ready=True,ranges=intervals))+'\n');p.stdin.flush()
                elif row.get('event')=='result':
                    original=prior[row['id']]
                    fields=['key','history','bucket','hole','board','actions','public_history','index','status','raw_q','probs','f32_bits','final_normalized_action_probs','final_concrete_actions','selected_index','selected_action','sample_uniform']
                    if any(row.get(k)!=original.get(k)for k in fields):raise ValueError('repeat differs for '+row['id'])
                    n+=1;latencies.append((time.perf_counter()-batch_start)*1000)
                elif row.get('event')=='settlement':
                    old=next(x for x in records(ROOT/(mode+'-native.jsonl'))if x.get('event')=='settlement'and x['hand']==row['hand'])
                    if old!=row:raise ValueError('repeat settlement differs')
                elif row.get('event')=='summary':summary=row
                elif row.get('event')=='error':raise RuntimeError(row)
            if p.wait(timeout=10):raise RuntimeError('repeat native nonzero exit')
        if n!=len(prior):raise ValueError('repeat decision count differs')
        ordered=sorted(latencies)
        result=dict(mode=mode,equal_input_output_records=n,all_equal=True,summary=summary,network_bytes=0,
            elapsed_seconds=time.perf_counter()-wall,cache_verified_pages=len(reader.used),
            cached_batch_response_ms={f'p{p}':ordered[(len(ordered)*p+99)//100-1]for p in(50,95,99)},
            latency_scope='per result from receipt of32-way(192forquery)batch request; includes offline page verification, ack, native proof/map/lookup and IPC; all required real pages cached')
        save(ROOT/('offline-'+mode+'-result.json'),result);return result
    finally:
        if p.poll()is None:p.kill();p.wait(timeout=10)


if __name__=='__main__':
    print(json.dumps(repeat('query',8)),flush=True)
    print(json.dumps(repeat('drive',200)),flush=True)
