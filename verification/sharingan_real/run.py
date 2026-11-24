"""Only real-byte hydration and actual upstream inference; missing hands never replaced."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
import psutil
from .network import ROOT,DATA,DEADLINE,save
from .cache import RealCache
from .reference import decode_key,verify_native

EXE=ROOT/'target/release/sharingan-real-native.exe'


def run_mode(cache,mode,count,batch=32):
    args=[str(EXE),mode,str(cache.path),str(DATA/'buckets-200'),str(count)]
    if mode=='drive':args.append(str(batch))
    output=ROOT/(mode+'-native.jsonl');proofs=ROOT/(mode+'-independent.jsonl')
    if output.exists():raise RuntimeError('do not overwrite real run')
    before=psutil.disk_io_counters(perdisk=True);started=time.time();pending={};found=0;missing=0;rounds=0
    process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(ROOT/(mode+'-stderr.log')).open('wb'),text=True,encoding='utf-8',bufsize=1)
    native=psutil.Process(process.pid);rss=0;cpu=None
    def resolve(row):
        cache.local.touched=set();t=time.perf_counter()
        reference=decode_key(cache.header,row['key'],cache.read,expected_actions=len(row['actions']))
        d=reference['directory'];span=(d['hi']-d['lo'])*8
        if span>1_000_000:raise RuntimeError('unexpected oversized key bucket; stop without downloading huge metadata')
        cache.read(cache.header.offsets[1]+d['lo']*8,span)
        return row['id'],reference,set(cache.local.touched),time.perf_counter()-t
    try:
        with ThreadPoolExecutor(max_workers=24)as pool,output.open('x',encoding='utf-8')as log,proofs.open('x',encoding='utf-8')as prooflog:
            for line in process.stdout:
                if time.time()>=DEADLINE:raise TimeoutError('original2hourdeadline')
                row=json.loads(line);log.write(json.dumps(row)+'\n');log.flush()
                if row.get('event')=='requests':
                    rounds+=1;t=time.perf_counter();touched={0};pending={}
                    for key,ref,pages,seconds in pool.map(resolve,row['requests']):
                        pending[key]=ref;touched.update(pages)
                        prooflog.write(json.dumps(dict(id=key,reference=ref,range_fetch_seconds=seconds))+'\n')
                    prooflog.flush()
                    process.stdin.write(json.dumps(dict(ready=True,ranges=cache.batch_ranges(touched)))+'\n');process.stdin.flush()
                    try:rss=max(rss,native.memory_info().rss);cpu=native.cpu_times()._asdict()
                    except psutil.NoSuchProcess:pass
                    print(json.dumps(dict(event='hydrated',mode=mode,round=rounds,batch=len(row['requests']),pages=len(cache.pages),download_bytes=cache.fetcher.received,seconds=round(time.perf_counter()-t,3))),flush=True)
                elif row.get('event')=='result':
                    ref=pending[row['id']];check=verify_native(ref,row.get('index'),row.get('raw_q'))
                    if row['status']=='found':
                        if ref['status']!='ok' or not ref['valid_quantized_mass']:raise ValueError('real record independent validation failed')
                        if row['final_normalized_action_probs']!=ref['normalized_action_probs']:
                            if max(abs(a-b)for a,b in zip(row['final_normalized_action_probs'],ref['normalized_action_probs']))>1e-12:raise ValueError('normalized real probabilities mismatch')
                        found+=1
                    else:missing+=1
                elif row.get('event')=='summary':summary=row
                elif row.get('event')=='error':raise RuntimeError(row)
            code=process.wait(timeout=10)
            if code:raise RuntimeError(f'native exit{code}')
        after=psutil.disk_io_counters(perdisk=True)
        result=dict(summary=summary,found=found,missing_or_invalid=missing,wall_seconds=time.time()-started,
            peak_native_rss_observed_bytes=rss,cpu_last_sample=cpu,download_body_bytes=cache.fetcher.received,
            actual_cached_pages=len(cache.pages),rounds=rounds,
            physical_device_deltas={k:{field:getattr(v,field)-getattr(before[k],field)for field in ('read_bytes','write_bytes','read_count','write_count')}for k,v in after.items()if k in before})
        save(ROOT/(mode+'-result.json'),result);print(json.dumps(dict(event='mode_complete',mode=mode,**result)),flush=True)
        return result
    finally:
        if process.poll()is None:process.kill();process.wait(timeout=10)


def main():
    cache=RealCache()
    first=run_mode(cache,'query',8)
    if first['found']<100:print(json.dumps(dict(event='fewer_than100_real_context_hits',found=first['found'])),flush=True)
    second=run_mode(cache,'drive',200,32)
    save(ROOT/'run-result.json',dict(query=first,drive=second,download_body_bytes=cache.fetcher.received))


if __name__=='__main__':main()
