"""Independent PLCP1 writer/reader. Fixtures contain synthetic probabilities, no training."""
import bisect
import mmap
import os
from pathlib import Path
import struct

MASK=(1<<64)-1
PAGE=4096
def infoset_key(history,bucket):
    z=history^(((bucket+1)*0x9e3779b97f4a7c15)&MASK)
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&MASK
    z=((z^(z>>27))*0x94d049bb133111eb)&MASK
    return (z^(z>>31))|1

def align(n):return (n+PAGE-1)//PAGE*PAGE
def layout(n,blob_len,dir_bits):
    offsets=[PAGE]
    for size in [8*((1<<dir_bits)+1),8*n,n,8*((n+63)//64)]:offsets.append(align(offsets[-1]+size))
    return offsets,align(offsets[-1]+blob_len)

def header(n,blob_len,bits,offsets,size):
    data=bytearray(PAGE);data[:8]=b'PLCP1\0\0\0'
    struct.pack_into('<14Q',data,8,n,bits,blob_len,*offsets,n,0,1,0,0,size)
    return data

def write_policy(path,entries,dir_bits=4):
    entries=sorted(entries);n=len(entries)
    if len({k for k,_ in entries})!=n or any(not(1<=len(q)<=64) or sum(q)!=255 for _,q in entries):
        raise ValueError('duplicate key, zero/oversized action menu, or invalid probability mass')
    keys=[k for k,_ in entries];blob=b''.join(q for _,q in entries)
    off,size=layout(n,len(blob),dir_bits)
    with Path(path).open('xb') as f:
        f.write(header(n,len(blob),dir_bits,off,size));f.truncate(size)
        f.seek(off[0]);f.write(struct.pack('<'+'Q'*((1<<dir_bits)+1),*[bisect.bisect_left(keys,b<<(64-dir_bits)) for b in range((1<<dir_bits)+1)]))
        f.seek(off[1]);f.write(struct.pack('<'+'Q'*n,*keys))
        f.seek(off[2]);f.write(bytes(len(q) for _,q in entries))
        cumulative=0;bases=[]
        for i,(_,q) in enumerate(entries):
            if i%64==0:bases.append(cumulative)
            cumulative+=len(q)
        f.seek(off[3]);f.write(struct.pack('<'+'Q'*len(bases),*bases))
        f.seek(off[4]);f.write(blob);f.flush();os.fsync(f.fileno())
    return {'n':n,'bytes':size,'offsets':off,'dir_bits':dir_bits}

class PolicyReference:
    def __init__(self,path):
        self.file=Path(path).open('rb');self.map=None
        try:
            raw=self.file.read(PAGE)
            if len(raw)!=PAGE or raw[:8]!=b'PLCP1\0\0\0':raise ValueError('invalid magic/header')
            h=struct.unpack_from('<14Q',raw,8);n,bits,blob_len=h[:3];off=h[3:8];size=h[13]
            if not(1<=bits<32) or size!=os.fstat(self.file.fileno()).st_size:raise ValueError('invalid file length/bits')
            lengths=[8*((1<<bits)+1),8*n,n,8*((n+63)//64),blob_len]
            if any(a%PAGE or a<PAGE or a+s>size for a,s in zip(off,lengths)):raise ValueError('bad section bounds/alignment')
            if any(off[i]+lengths[i]>off[i+1] for i in range(4)):raise ValueError('overlapping sections')
            self.header={'n':n,'dir_bits':bits,'blob_len':blob_len,'offsets':off,'file_len':size}
            self.map=mmap.mmap(self.file.fileno(),0,access=mmap.ACCESS_READ)
        except BaseException:
            self.file.close();raise
    def close(self):
        if self.map is not None:self.map.close();self.map=None
        self.file.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def lookup_key(self,key):
        h=self.header;off=h['offsets'];b=key>>(64-h['dir_bits'])
        lo,hi=struct.unpack_from('<QQ',self.map,off[0]+8*b)
        if not(0<=lo<=hi<=h['n']):raise ValueError('invalid directory')
        while lo<hi:
            mid=(lo+hi)//2;k=struct.unpack_from('<Q',self.map,off[1]+8*mid)[0]
            if k<key:lo=mid+1
            else:hi=mid
        if lo==h['n'] or struct.unpack_from('<Q',self.map,off[1]+8*lo)[0]!=key:return None
        na=self.map[off[2]+lo];block=lo//64
        start=struct.unpack_from('<Q',self.map,off[3]+8*block)[0]+sum(self.map[off[2]+block*64:off[2]+lo])
        if not(1<=na<=64) or start+na>h['blob_len']:raise ValueError('bad entry')
        q=list(self.map[off[4]+start:off[4]+start+na])
        if sum(q)!=255:raise ValueError('invalid mass')
        return q

def write_dense_stress(path):
    """1GiB fully written PLCP1, 2^26 entries, three actions, no sparse set_len shortcut."""
    from array import array
    import sys
    if sys.byteorder!='little':raise RuntimeError('fixture generator requires little endian')
    n=1<<26;bits=21;off,used=layout(n,3*n,bits);size=1<<30
    def words(values):
        a=array('Q',values);return a.tobytes()
    with Path(path).open('xb') as f:
        # Dense writes, including padding, preserve the declared layout.
        f.write(header(n,3*n,bits,off,size));position=PAGE
        def seek_dense(target):
            nonlocal position
            while position<target:
                count=min(1<<20,target-position);f.write((bytes(range(256))*4096)[:count]);position+=count
        for section,total,chunk_fn in [
            (off[0],(1<<bits)+1,lambda a,b:words(i*32 for i in range(a,b))),
            (off[1],n,lambda a,b:words(i<<38 for i in range(a,b))),
            (off[2],n,lambda a,b:bytes([3])*(b-a)),
            (off[3],(n+63)//64,lambda a,b:words(i*192 for i in range(a,b))),
            (off[4],n,lambda a,b:bytes([51,76,128])*(b-a))]:
            seek_dense(section)
            for a in range(0,total,1<<17):
                chunk=chunk_fn(a,min(total,a+(1<<17)));f.write(chunk);position+=len(chunk)
        seek_dense(size);assert f.tell()==size;f.flush();os.fsync(f.fileno())
    return {'n':n,'bytes':size,'used_section_end':off[4]+3*n,'offsets':off,'synthetic':True,'dense':True}
