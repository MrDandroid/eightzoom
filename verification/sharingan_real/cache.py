"""Address-preserving sparse cache; only downloaded, verified real pages can be read."""
from concurrent.futures import Future
import hashlib
import json
import math
import threading
import time
from urllib.error import HTTPError, URLError
from .network import Fetcher,ROOT,DATA,BASE,save,DEADLINE
from .reference import parse_header

PAGE=4096
PART=26843545600


class RealCache:
    def __init__(self):
        self.header=parse_header((ROOT/'real-header.bin').read_bytes())
        self.path=DATA/'real-range-cache.plcp';self.fetcher=Fetcher()
        self.pages={0:(ROOT/'real-header.bin').read_bytes()};self.pending={};self.lock=threading.RLock()
        self.local=threading.local();self.units={0};self.base_disk=700_000_000
        (ROOT/'real-pages').mkdir(exist_ok=True)
        (ROOT/'real-pages/0.bin').write_bytes(self.pages[0])
        self.provenance=[]

    def block(self,start):
        with self.lock:
            if start in self.pages:return self.pages[start]
            future=self.pending.get(start)
            if future is None:
                # NTFS sparse writes can allocate64KiB units even for4KiB data.
                bound=self.base_disk+(len(self.units)+1)*65536+(len(self.pending)+len(self.pages)+1)*8192+64*1024*1024
                if bound>5_000_000_000:raise RuntimeError('5GB conservative disk bound')
                self.units.add(start//65536);future=Future();self.pending[start]=future;owner=True
            else:owner=False
        if not owner:return future.result()
        try:
            part=start//PART;off=start%PART;length=min(PAGE,self.header.file_len-start,PART-off)
            url=BASE+f'sharingan-2.plcp.part-{part:02d}?download=true&range_start={off}&range_end={off+length-1}'
            for attempt in range(3):
                try:data,response=self.fetcher.fetch(url,length,offset=off,length=length);break
                except (URLError,TimeoutError,OSError)as exc:
                    if isinstance(exc,HTTPError)and exc.code not in(408,429,500,502,503,504):raise
                    if attempt==2 or time.time()+2>=DEADLINE:raise
                    time.sleep(.25*(attempt+1))
            digest=hashlib.sha256(data).hexdigest()
            # No mmap exists during hydration; every writer handle closes before ack.
            with self.path.open('r+b',buffering=0)as f:
                f.seek(start);written=f.write(data)
                if written!=len(data):raise OSError('short sparse-cache write')
            (ROOT/'real-pages'/f'{start}.bin').write_bytes(data)
            with self.lock:
                self.pages[start]=data;self.provenance.append(dict(global_offset=start,part=part,part_offset=off,length=len(data),sha256=digest))
                with (ROOT/'page-provenance.jsonl').open('a',encoding='utf-8')as f:f.write(json.dumps(self.provenance[-1])+'\n')
            future.set_result(data);return data
        except BaseException as exc:future.set_exception(exc);raise

    def read(self,offset,length):
        if offset<0 or length<0 or offset+length>self.header.file_len:raise ValueError('range outside real model')
        result=bytearray();end=offset+length
        for start in range(offset//PAGE*PAGE,end,PAGE):
            data=self.block(start)
            touched=getattr(self.local,'touched',None)
            if touched is not None:touched.add(start)
            lo=max(offset,start);hi=min(end,start+len(data));result.extend(data[lo-start:hi-start])
        if len(result)!=length:raise ValueError('cache short read')
        return bytes(result)

    def batch_ranges(self,starts):
        values=sorted(set(starts)|{0});ranges=[]
        for start in values:
            end=start+len(self.pages[start])
            if ranges and ranges[-1][1]==start:ranges[-1][1]=end
            else:ranges.append([start,end])
        return ranges
