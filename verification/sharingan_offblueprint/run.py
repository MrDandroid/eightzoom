"""Bounded offline interaction experiment. No download paths or network requests."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import threading
import time

from .audit import CachedOracle

ROOT=Path('experiments/generated/sharingan-offblueprint-v1')
PRIOR=Path('experiments/generated/sharingan-real-v1')
DATA=Path('E:/eightzoom-real-v1-20261124')
DEADLINE=datetime.fromisoformat('2026-11-24T14:11:45+00:00').timestamp()


def save(path,data):Path(path).write_bytes((json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode())
def rows(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def run(mode,repeat=False):
    oracle=CachedOracle(PRIOR)
    prefix=mode+('-repeat' if repeat else '')
    args=[str(PRIOR/'target/release/sharingan-offblueprint-native.exe'),mode,str(DATA/'real-range-cache.plcp'),str(DATA/'buckets-200')]
    started=time.perf_counter();counts=Counter();last=None;received=0;latency=[]
    prior={r['id']:r for r in rows(PRIOR/'query-native.jsonl') if r.get('event')=='result'} if mode=='probes' else {}
    comparison={r['id']:r for r in rows(ROOT/(mode+'-native.jsonl')) if r.get('event')=='result'} if repeat else {}
    proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(ROOT/(prefix+'-stderr.log')).open('xb'),text=True,encoding='utf-8',bufsize=1)
    timer=threading.Timer(max(0,min(300,DEADLINE-time.time())),proc.kill);timer.start()
    try:
        with (ROOT/(prefix+'-native.jsonl')).open('x',encoding='utf-8') as out,(ROOT/(prefix+'-references.jsonl')).open('x',encoding='utf-8') as refs,(DATA/'real-range-cache.plcp').open('rb',buffering=0) as sparse:
            for line in proc.stdout:
                if time.time()>=DEADLINE:raise TimeoutError('original two-hour deadline')
                r=json.loads(line);out.write(json.dumps(r,ensure_ascii=False)+'\n')
                if r['event']=='request':
                    last=time.perf_counter();q=r['request'];result=oracle.query(q)
                    if result['status']!='DATA_UNAVAILABLE':
                        for lo,hi in result['ranges']:
                            sparse.seek(lo)
                            if sparse.read(hi-lo)!=oracle.reader.read(lo,hi-lo):raise ValueError('native cache differs from authenticated real fragments')
                    refs.write(json.dumps(dict(id=q['id'],**result))+'\n')
                    proc.stdin.write(json.dumps(dict(status=result['status'],ranges=result['ranges']))+'\n');proc.stdin.flush()
                elif r['event']=='result':
                    received+=1;counts[r['cache_status']]+=1;counts[r['wrapper_origin']]+=1
                    if r['cache_status'] not in ('SHADOW_DESYNC','EXTERNAL_SEAT_NO_POLICY'):
                        latency.append(dict(id=r['id'],status=r['cache_status'],request_to_response_ms=(time.perf_counter()-last)*1000))
                    source=r.get('native_source')
                    if source:
                        expected=result['reference']
                        assert source['index']==expected['index']
                        assert source['found']==(expected['status']=='ok')
                        if source['found']:
                            assert source['raw_q']==expected['u8_weights']
                            assert source['model_probs']==expected['compact_f32_weights']
                    if mode=='probes':
                        old=prior[r['id']]
                        assert all(r[k]==old[k] for k in ('history','bucket','key','actions','hole','board'))
                        assert r['cache_status']==('FOUND' if old['status']=='found' else 'MISSING_KEY')
                    if repeat:
                        old=comparison[r['id']]
                        for k in ('history','bucket','key','actions','hole','board','cache_status','wrapper_origin','wrapper_actions','wrapper_probs','executed_action','observer_mapping'):
                            assert r.get(k)==old.get(k),(r['id'],k)
                    if r.get('external_chose_zero_probability_model_action'):counts['external_zero_probability_actions']+=1
                elif r['event']=='settlement':counts['completed_trajectories']+=1;assert r['sum_payoffs']==0
                elif r['event']=='summary':summary=r
                elif r['event']=='error':raise RuntimeError(r)
        if proc.wait(timeout=5):raise RuntimeError('native failed, see stderr')
        expected=192 if mode=='probes' else None
        if expected:assert received==expected
        result=dict(mode=mode,repeat=repeat,wall_seconds=time.perf_counter()-started,counts=dict(counts),
            results=received,summary=summary,additional_weight_download_bytes=0,repeat_identical=True if repeat else None,
            physical_cold_cache_measured=False,latency_scope='serial request receipt to response includes authenticated cached-byte decode, sparse-byte check, IPC, native guarded lookup, wrapper fallback if used',
            authenticated_pages_used=len(oracle.reader.used))
        save(ROOT/(prefix+'-result.json'),result);save(ROOT/(prefix+'-latencies.json'),latency)
        print(json.dumps(result));return result
    finally:
        timer.cancel()
        if proc.poll() is None:proc.kill();proc.wait(timeout=5)


def main():
    global ROOT
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('probes','trajectories'),required=True);p.add_argument('--repeat',action='store_true');p.add_argument('--tag',choices=('detailed-timing',));a=p.parse_args()
    if a.tag:ROOT=ROOT/a.tag
    ROOT.mkdir(parents=True,exist_ok=True)
    run(a.mode,a.repeat)


if __name__=='__main__':main()
