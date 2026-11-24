"""Only network owner: bounded response-body accounting and strict HTTP ranges."""
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import urllib.request
from datetime import datetime

WORK=Path(__file__).resolve().parents[2]
ROOT=WORK/'experiments/generated/sharingan-real-v1'
DATA=Path('E:/eightzoom-real-v1-20261124')
DEADLINE=datetime.fromisoformat('2026-11-24T12:34:36+00:00').timestamp()
CAP=1_000_000_000
REV='c97c4736260db5b34d5e6ebd0a1544fccb401cf1'
BASE='https://huggingface.co/markokraemer/sharingan-2/resolve/'+REV+'/'


def save(path,value):
    Path(path).write_bytes((json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8'))


class Fetcher:
    def __init__(self,root=ROOT):
        self.root=Path(root);self.lock=threading.Lock();self.received=0;self.reserved=0
        self.root.mkdir(parents=True,exist_ok=True)
        if (self.root/'download-ledger.jsonl').exists():
            for line in (self.root/'download-ledger.jsonl').read_text(encoding='utf-8').splitlines():
                self.received+=json.loads(line).get('body_bytes',0)

    def fetch(self,url,limit,offset=None,length=None,destination=None):
        if time.time()>=DEADLINE:raise TimeoutError('original 2-hour deadline')
        expected=length if offset is not None else limit
        with self.lock:
            if self.received+self.reserved+expected+1>CAP:raise RuntimeError('1GB download cap')
            self.reserved+=expected+1
        started=time.time();body=bytearray();count=0;error=None;status=None;headers={};out=None
        try:
            h={'User-Agent':'eightzoom-real-blueprint-v1','Accept-Encoding':'identity'}
            if offset is not None:h['Range']=f'bytes={offset}-{offset+length-1}'
            req=urllib.request.Request(url,headers=h)
            with urllib.request.urlopen(req,timeout=35)as response:
                status=response.status;headers=dict(response.headers.items())
                if offset is not None:
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if status!=206 or not match or int(match[1])!=offset or int(match[2])!=offset+length-1:
                        raise ValueError('server did not honor exact Range; body not consumed')
                size=response.headers.get('Content-Length')
                if size and int(size)>expected:raise ValueError('body Content-Length exceeds permitted request')
                if response.headers.get('Content-Encoding','identity')not in('identity',''):raise ValueError('unexpected compressed response')
                if destination:out=Path(destination).open('xb')
                while True:
                    if time.time()>=DEADLINE:raise TimeoutError('original 2-hour deadline')
                    block=response.read(min(1024*1024,expected-count+1))
                    if not block:break
                    count+=len(block)
                    if count>expected:raise ValueError('response exceeded reserved length')
                    if out:out.write(block)
                    else:body.extend(block)
                if offset is not None and count!=length:raise ValueError('short Range response')
            return bytes(body),dict(status=status,headers=headers,body_bytes=count)
        except BaseException as exc:error=repr(exc);raise
        finally:
            if out:out.close()
            with self.lock:
                self.reserved-=expected+1;self.received+=count
                record=dict(epoch=started,end_epoch=time.time(),url=url,offset=offset,length=length,
                    status=status,headers={k:v for k,v in headers.items()if k.lower()not in('set-cookie','location')},
                    body_bytes=count,total_body_bytes=self.received,error=error)
                with (self.root/'download-ledger.jsonl').open('a',encoding='utf-8')as f:f.write(json.dumps(record)+'\n')
                save(self.root/'download-status.json',dict(body_bytes=self.received,reserved_bytes=self.reserved,cap=CAP))
