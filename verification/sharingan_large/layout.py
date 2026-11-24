"""Independent PLCP1 synthetic layout, bounded reader and address fixture.

The sparse fixture proves 64-bit addressing only. Its large artificial holes
are not real weights and provide no evidence of physical memory pressure.
No production policy, full weights, training or algorithm change is involved.
"""
import ctypes
import os
from pathlib import Path
import random
import struct

PAGE = 4096
GIB = 1 << 30
HOST_PHYSICAL_RAM = 34052079616
DENSE_BYTES = 40 * GIB
SPARSE_BYTES = 169906172488
SPARSE_PATH = Path('E:/eightzoom-large-v2-20261124/address.plcp')
SEED = 20261124
MAGIC = b'PLCP1\0\0\0'


def align(n):
    return (n + PAGE - 1) // PAGE * PAGE


def _offsets(n, bits):
    off = [PAGE]
    for size in [8 * ((1 << bits) + 1), n * 8, n, (n // 64) * 8]:
        off.append(align(off[-1] + size))
    return off


def make_plan(path, n, bits, mode='pressure'):
    """Small pure layout helper; does not create any file."""
    off = _offsets(n, bits)
    p = dict(path=str(path), mode=mode, n=n, groups=n//64,
             dir_bits=bits, offsets=off, blob_len=n*64,
             file_bytes=align(off[4]+n*64), seed=SEED, batch_queries=8192,
             output_bitmap_prefix=str(path)+'.trace')
    validate_plan(p)
    return p


def dense_plan(path):
    lo, hi = 0, (1 << 30)//64
    while lo < hi:
        mid = (lo+hi+1)//2
        off = _offsets(mid*64, 25)
        if off[4]+mid*PAGE <= DENSE_BYTES: lo = mid
        else: hi = mid-1
    p = make_plan(path, lo*64, 25)
    p['file_bytes'] = DENSE_BYTES
    p['rows'] = selected_rows(p)
    p['synthetic'] = True
    p['physical_pressure_fixture'] = True
    validate_plan(p)
    assert p['groups']*PAGE > max(HOST_PHYSICAL_RAM, 32*GIB)
    return p


def sparse_plan(path=SPARSE_PATH):
    p = make_plan(path, 1024, 4, 'sparse')
    p.update(file_bytes=SPARSE_BYTES,
             offsets=[PAGE, 4*GIB-PAGE, 32*GIB, 64*GIB, 128*GIB],
             blob_len=SPARSE_BYTES-128*GIB,
             synthetic=True, physical_pressure_fixture=False,
             limitation='Artificial sparse padding; address proof only, not real-weight physical pressure.')
    p['rows'] = list(range(1024))
    p['markers'] = [dict(name=name, offset=offset) for name,offset in [
        ('magic_at_zero',0), ('keys_before_4GiB',4*GIB-PAGE),
        ('keys_cross_4GiB',4*GIB), ('keys_after_4GiB',4*GIB+PAGE-8),
        ('actions_at_32GiB',32*GIB), ('bases_at_64GiB',64*GIB),
        ('probabilities_at_128GiB',128*GIB),
        ('final_probability_block',SPARSE_BYTES-PAGE), ('last_byte',SPARSE_BYTES-1)]]
    validate_plan(p)
    return p


def validate_plan(p):
    n, bits, size = p['n'], p['dir_bits'], p['file_bytes']
    if not (0 < n < 1 << 30 and n % 64 == 0 and p['groups'] == n//64
            and 1 <= bits <= 25 and p['mode'] in ('pressure','sparse')):
        raise ValueError('invalid cardinality, bits or mode')
    off = p['offsets']
    lengths = [8*((1 << bits)+1), 8*n, n, 8*p['groups'], p['blob_len']]
    if len(off) != 5 or p['blob_len'] < n*64:
        raise ValueError('invalid sections/blob length')
    if any(a < PAGE or a % PAGE or a+s > size for a,s in zip(off,lengths)):
        raise ValueError('section alignment or bounds')
    if any(off[i]+lengths[i] > off[i+1] for i in range(4)):
        raise ValueError('overlapping sections')
    if p['mode'] == 'pressure' and p['blob_len'] != n*64:
        raise ValueError('dense probability blob must be packed')
    return True


def group_base(p, g):
    if not 0 <= g < p['groups']: raise ValueError('group out of bounds')
    if p['mode'] == 'pressure': return g*PAGE
    last = p['blob_len']-PAGE
    if g == p['groups']-1: return last
    return (g*last//(p['groups']-1)//PAGE)*PAGE


def expected_q(row):
    q = bytes((row >> (5*i)) & 31 for i in range(6))
    return q + bytes([255-sum(q)]) + bytes(57)


def _header(p):
    b = bytearray(PAGE)
    b[:8] = MAGIC
    struct.pack_into('<14Q', b, 8, p['n'],p['dir_bits'],p['blob_len'],
                     *p['offsets'],p['n'],0,1,0,0,p['file_bytes'])
    return b


def _write_sections(f, p):
    f.seek(0); f.write(_header(p))
    n,bits = p['n'],p['dir_bits']
    f.seek(p['offsets'][0])
    for b in range((1 << bits)+1):
        f.write(struct.pack('<Q',min(b*(1 << (30-bits)),n)))
    f.seek(p['offsets'][1])
    for row in range(n): f.write(struct.pack('<Q',(row << 34)|1))
    f.seek(p['offsets'][2]); f.write(bytes([64])*n)
    f.seek(p['offsets'][3])
    for g in range(p['groups']): f.write(struct.pack('<Q',group_base(p,g)))
    for g in range(p['groups']):
        f.seek(p['offsets'][4]+group_base(p,g))
        f.write(b''.join(expected_q(row) for row in range(g*64,g*64+64)))


def write_small_fixture(p):
    """Test helper; hard cap prevents accidental large Python generation."""
    validate_plan(p)
    if p['file_bytes'] > 1_000_000: raise ValueError('small fixture cap exceeded')
    with open(p['path'],'xb') as f:
        f.truncate(p['file_bytes']); _write_sections(f,p)


def create_sparse(p):
    """Exclusive new file only; parent must have been explicitly created first."""
    validate_plan(p)
    if os.name != 'nt': raise RuntimeError('Windows sparse creation required')
    path = Path(p['path'])
    parent = path.parent.resolve(strict=True)
    allowed_parent = SPARSE_PATH.parent.resolve(strict=True)
    if (parent != allowed_parent or path.name != SPARSE_PATH.name
            or parent != SPARSE_PATH.parent.absolute()):
        raise ValueError('sparse output must be the explicit approved new path')
    expected = sparse_plan(path)
    if any(p[k] != expected[k] for k in ['n','groups','dir_bits','offsets','blob_len','file_bytes','mode']):
        raise ValueError('sparse plan differs from approved layout')
    with path.open('xb') as f:
        _set_sparse_length(f,p['file_bytes'])
        _write_sections(f,p); f.flush(); os.fsync(f.fileno())
    return dict(path=str(path), file_bytes=path.stat().st_size,
                physical_bytes=physical_bytes(path), markers=p['markers'],
                limitation=p['limitation'])


def _set_sparse_length(owned_file, length):
    """Resize an already owned Windows handle without CRT zero extension.

    Python FileIO.truncate uses the Windows CRT _chsize_s path, which writes
    zeros when growing a file, allocating sparse clusters as it goes. Marking
    sparse and moving EOF with Win32 preserves an unallocated extension.
    The caller owns exclusive file creation and path authorization.
    """
    if os.name != 'nt': raise RuntimeError('Windows sparse EOF API required')
    if not 0 <= length < 1 << 63: raise ValueError('invalid sparse length')
    import msvcrt
    owned_file.flush()
    handle = msvcrt.get_osfhandle(owned_file.fileno())
    kernel = ctypes.WinDLL('kernel32',use_last_error=True)
    ioctl = kernel.DeviceIoControl
    ioctl.argtypes = [ctypes.c_void_p,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_uint32,
                      ctypes.c_void_p,ctypes.c_uint32,ctypes.POINTER(ctypes.c_uint32),ctypes.c_void_p]
    ioctl.restype = ctypes.c_int
    returned = ctypes.c_uint32()
    if not ioctl(handle,0x900c4,None,0,None,0,ctypes.byref(returned),None):
        raise ctypes.WinError(ctypes.get_last_error())
    seek = kernel.SetFilePointerEx
    seek.argtypes = [ctypes.c_void_p,ctypes.c_longlong,ctypes.POINTER(ctypes.c_longlong),ctypes.c_uint32]
    seek.restype = ctypes.c_int
    end = kernel.SetEndOfFile
    end.argtypes = [ctypes.c_void_p]
    end.restype = ctypes.c_int
    if not seek(handle,length,None,0): raise ctypes.WinError(ctypes.get_last_error())
    if not end(handle): raise ctypes.WinError(ctypes.get_last_error())
    # Reset the Python buffer's position after direct handle manipulation.
    owned_file.seek(0)


def physical_bytes(path):
    if os.name != 'nt':
        s = os.stat(path)
        return s.st_blocks*512
    kernel = ctypes.WinDLL('kernel32',use_last_error=True)
    fn = kernel.GetCompressedFileSizeW
    fn.argtypes = [ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = ctypes.c_uint32
    high = ctypes.c_uint32()
    ctypes.set_last_error(0)
    low = fn(str(Path(path).absolute()),ctypes.byref(high))
    if low == 0xffffffff and ctypes.get_last_error(): raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32)|low


def selected_rows(p, random_count=1024):
    n = p['n']
    rows = {0,1,31,32,63,64,n-1,n-2,n//2}
    # Metadata and probability block transitions, including last 4GiB key boundary.
    for boundary in [PAGE//8, (4*GIB-p['offsets'][1])//8]:
        rows.update([boundary-1,boundary,boundary+1])
    rng = random.Random(p['seed'])
    rows.update(rng.sample(range(n),min(n,random_count)))
    return sorted(row for row in rows if 0 <= row < n)


def verify_file(p, rows=None):
    """Seek/read decoder independent of native parser; never maps the full file."""
    validate_plan(p)
    checked = 0
    samples = []
    with open(p['path'],'rb') as f:
        size = os.fstat(f.fileno()).st_size
        def read_at(offset, length):
            if offset < 0 or length < 0 or offset+length > size: raise ValueError('read bounds')
            f.seek(offset); result = f.read(length)
            if len(result) != length: raise ValueError('short read')
            return result
        raw = read_at(0,PAGE)
        if raw[:8] != MAGIC: raise ValueError('magic mismatch')
        h = struct.unpack_from('<14Q',raw,8)
        if h != (p['n'],p['dir_bits'],p['blob_len'],*p['offsets'],p['n'],0,1,0,0,size):
            raise ValueError('little-endian fixed header mismatch')
        if size != p['file_bytes']: raise ValueError('file length mismatch')
        n,bits = h[:2]; off = h[3:8]
        def word(offset): return int.from_bytes(read_at(offset,8),'little')
        for row in selected_rows(p) if rows is None else rows:
            if not 0 <= row < n: raise ValueError('row out of bounds')
            key = word(off[1]+row*8)
            if key != row*17179869184+1: raise ValueError('key mismatch')
            bucket = key//(1 << (64-bits))
            lo,hi = word(off[0]+bucket*8),word(off[0]+(bucket+1)*8)
            if (lo != min(bucket*(1 << (30-bits)),n)
                    or hi != min((bucket+1)*(1 << (30-bits)),n)
                    or not lo <= row < hi): raise ValueError('directory mismatch')
            block,row_in_block = divmod(row,64)
            nas = read_at(off[2]+block*64,row_in_block+1)
            if nas != bytes([64])*(row_in_block+1): raise ValueError('action count mismatch')
            base = word(off[3]+block*8)
            # Independent arithmetic for the synthetic sparse scatter / dense packing.
            if p['mode'] == 'pressure': expected_base = block*4096
            elif block == p['groups']-1: expected_base = p['blob_len']-4096
            else: expected_base = ((p['blob_len']-4096)*block//(p['groups']-1)) & ~4095
            if base != expected_base: raise ValueError('base mismatch')
            start = base+sum(nas[:-1])
            if start+64 > p['blob_len']: raise ValueError('probability bounds')
            q = read_at(off[4]+start,64)
            digits = [(row//(32**i)) % 32 for i in range(6)]
            wanted = bytes(digits+[255-sum(digits)]+[0]*57)
            if q != wanted or sum(q) != 255: raise ValueError('probability mismatch')
            samples.append(dict(row=row, key=key, na=nas[-1], base=base,
                                absolute_probability_offset=off[4]+start,
                                qbytes=list(q), dirlo=lo, dirhi=hi))
            checked += 1
    return dict(verified_rows=checked,header_little_endian=True,file_bytes=size,
                read_mode='bounded seek/read; no whole-file mmap', samples=samples)


def verify_trace_bitmap(path, groups):
    """Count EVERY bitmap bit, including rejecting out-of-range tail bits."""
    expected_bytes = (groups+7)//8
    if groups < 1 or os.stat(path).st_size != expected_bytes: raise ValueError('bitmap length')
    count = 0
    with open(path,'rb') as f:
        remaining = expected_bytes
        while remaining:
            chunk = f.read(min(1 << 20,remaining))
            if not chunk: raise ValueError('truncated bitmap')
            remaining -= len(chunk)
            if remaining == 0 and groups % 8 and chunk[-1] >> (groups % 8):
                raise ValueError('out-of-range bitmap bits')
            count += sum(byte.bit_count() for byte in chunk)
    covered = count*PAGE
    return dict(distinct_groups=count,distinct_probability_bytes=covered,
                exceeds_host_ram=covered>HOST_PHYSICAL_RAM,
                exceeds_32_gib=covered>32*GIB,bitmap_bytes=expected_bytes,
                verification='all bitmap bits independently counted')
