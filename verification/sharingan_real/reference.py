"""Independent PLCP1 byte auditor, never a production inference implementation.

No file or network I/O is performed here. Supply a read_at(offset, length) callback
backed by authenticated fetched bytes (e.g. VerifiedRanges.read), NEVER an unchecked
sparse file: a filesystem hole is indistinguishable from genuine zero bytes.
Native upstream Compact.find/entry remain authoritative; use verify_native to compare.
"""
from bisect import bisect_left
from dataclasses import dataclass
import hashlib
import struct
from typing import Callable

PAGE = 4096
MAGIC = b'PLCP1\0\0\0'


@dataclass(frozen=True)
class Header:
    n: int
    dir_bits: int
    blob_len: int
    offsets: tuple[int, ...]
    src_infosets: int
    src_slots: int
    used_snapshots: bool
    min_visits: int
    dropped: int
    file_len: int
    header_sha256: str

    @property
    def section_lengths(self):
        return (8*((1 << self.dir_bits)+1), 8*self.n, self.n,
                8*((self.n+63)//64), self.blob_len)


def parse_header(raw: bytes, file_size: int | None = None) -> Header:
    """Validate the 4096-byte header independently, including native alignment assumptions.

    Native reader allows trailing bytes after blob; preserve that behavior. Section
    alignment and lower bounds are checked more strictly than Compact::open because
    its subsequent unsafe u64 views rely on those layout assumptions.
    """
    if len(raw) != PAGE or raw[:8] != MAGIC:
        raise ValueError('invalid PLCP1 magic or header length')
    w = struct.unpack_from('<14Q', raw, 8)
    h = Header(w[0], w[1], w[2], tuple(w[3:8]), w[8], w[9], bool(w[10]&1),
               w[11], w[12], w[13], hashlib.sha256(raw).hexdigest())
    if not 1 <= h.dir_bits < 40 or h.file_len < PAGE:
        raise ValueError('invalid directory bits or file length')
    if file_size is not None and file_size != h.file_len:
        raise ValueError('actual file length differs from header')
    for offset, length in zip(h.offsets, h.section_lengths):
        if offset < PAGE or offset % PAGE or offset + length > h.file_len:
            raise ValueError('section bounds/alignment invalid')
    if any(h.offsets[i] + h.section_lengths[i] > h.offsets[i+1] for i in range(4)):
        raise ValueError('overlapping sections')
    return h


class VerifiedRanges:
    """Small in-memory fetched fragments with mandatory digest and overlap checks.

    Digests prove local byte consistency with the caller's supplied manifest, not
    remote authenticity by themselves. Retain HTTP response/version metadata outside
    this class. Adjacent fragments jointly cover a read; missing intervals fail shut.
    """
    def __init__(self, file_size: int):
        if file_size < 0:
            raise ValueError('negative file size')
        self.file_size = file_size
        self.fragments = []

    def add(self, offset: int, data: bytes, *, sha256: str):
        data = bytes(data)
        if offset < 0 or not data or offset + len(data) > self.file_size:
            raise ValueError('fragment outside file or empty')
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha256.lower():
            raise ValueError('fragment SHA256 mismatch')
        end = offset + len(data)
        for old_offset, old_data, _ in self.fragments:
            lo, hi = max(offset, old_offset), min(end, old_offset+len(old_data))
            if hi > lo and data[lo-offset:hi-offset] != old_data[lo-old_offset:hi-old_offset]:
                raise ValueError('conflicting verified fragments')
        self.fragments.append((offset, data, digest))
        self.fragments.sort(key=lambda item: item[0])
        return {'offset': offset, 'length': len(data), 'sha256': digest}

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.file_size:
            raise ValueError('read outside file')
        cursor, end, parts = offset, offset+length, []
        for start, data, _ in self.fragments:
            if start > cursor:
                break
            if start+len(data) > cursor:
                stop = min(end, start+len(data))
                parts.append(data[cursor-start:stop-start])
                cursor = stop
            if cursor == end:
                return b''.join(parts)
        if cursor == end:
            return b''.join(parts)
        raise ValueError(f'unfetched bytes: [{cursor}, {end})')


def _f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def decode_key(h: Header, key: int, read_at: Callable[[int, int], bytes],
               expected_actions: int | None = None, *, max_bucket_keys: int = 4096) -> dict:
    """Audit a key using only required ranges; emit exact bytes and float32 semantics.

    Normal buckets are fetched in one range; unusually large ones use bounded binary
    probes. A successful result is verification evidence only. It must be compared
    with actual native find/entry. Zero mass and empty records never create a policy.
    normalized_action_probs refers to abstract menu indices, before real-action merging.
    """
    if not 0 <= key < 1 << 64 or max_bucket_keys < 1:
        raise ValueError('invalid key or bucket limit')
    if expected_actions is not None and not 0 <= expected_actions <= 64:
        raise ValueError('invalid expected action count')
    reads = []
    def read(offset, length):
        if offset < 0 or length < 0 or offset+length > h.file_len:
            raise ValueError('planned read outside file')
        if length == 0:
            return b''
        data = bytes(read_at(offset, length))
        if len(data) != length:
            raise ValueError('short fragment read')
        reads.append({'offset':offset, 'length':length,
                      'sha256':hashlib.sha256(data).hexdigest()})
        return data
    result = {'key':key, 'index':None, 'status':'absent', 'record_offset':None,
              'length':None, 'u8_weights':None, 'compact_f32_weights':None,
              'probs_div255':None, 'normalized_action_probs':None,
              'read_ranges':reads, 'header_sha256':h.header_sha256,
              'authoritative':False}
    bucket = key >> (64-h.dir_bits)
    directory_offset = h.offsets[0] + 8*bucket
    lo, hi = struct.unpack('<QQ', read(directory_offset, 16))
    result['directory'] = {'bucket':bucket, 'offset':directory_offset, 'lo':lo, 'hi':hi}
    if not 0 <= lo <= hi <= h.n:
        raise ValueError('directory index outside key section')
    if lo == hi:
        return result
    if hi-lo <= max_bucket_keys:
        raw = read(h.offsets[1]+8*lo, 8*(hi-lo))
        keys = struct.unpack('<'+'Q'*(hi-lo), raw)
        if any(a >= b for a,b in zip(keys, keys[1:])):
            raise ValueError('bucket keys not strictly increasing')
        if any(k >> (64-h.dir_bits) != bucket for k in keys):
            raise ValueError('directory bucket contains keys with different prefix')
        position = bisect_left(keys, key)
        if position == len(keys) or keys[position] != key:
            return result
        index = lo+position
    else:
        low, high = lo, hi
        found = None
        while low < high:
            mid = (low+high)//2
            value, = struct.unpack('<Q', read(h.offsets[1]+8*mid, 8))
            if value >> (64-h.dir_bits) != bucket:
                raise ValueError('probed key has wrong directory prefix')
            if value == key:
                found = mid
                break
            if value < key:
                low = mid+1
            else:
                high = mid
        if found is None:
            return result
        index = found
    group_start = (index//64)*64
    na = read(h.offsets[2]+group_start, index-group_start+1)
    if any(v > 64 for v in na):
        raise ValueError('action count exceeds Compact MAX_N')
    base_offset = h.offsets[3]+8*(index//64)
    base, = struct.unpack('<Q', read(base_offset, 8))
    blob_position = base + sum(na[:-1])
    length = na[-1]
    if blob_position+length > h.blob_len:
        raise ValueError('record outside blob')
    q = list(read(h.offsets[4]+blob_position, length))
    weights = [_f32(v*_f32(1/255)) for v in q]
    result.update(index=index, record_offset=h.offsets[4]+blob_position,
                  length=length, u8_weights=q, compact_f32_weights=weights,
                  probs_div255=[v/255 for v in q], weight_sum=sum(q),
                  valid_quantized_mass=sum(q)==255,
                  group={'start_index':group_start, 'base_offset':base_offset,
                         'blob_relative_base':base, 'na_prefix':list(na[:-1])})
    if not length:
        result['status'] = 'empty_record'
    elif not sum(q):
        result['status'] = 'zero_mass'
    elif expected_actions is not None and length != expected_actions:
        result['status'] = 'action_count_mismatch'
    else:
        result['status'] = 'ok'
        result['normalized_action_probs'] = [v/sum(weights) for v in weights]
    return result


def verify_native(result: dict, native_index: int | None, native_q) -> dict:
    """Fail unless native upstream exact find/entry equals independently fetched bytes."""
    if result['index'] != native_index:
        raise ValueError('native Compact.find differs from independent index')
    q = None if native_q is None else list(native_q)
    if result['u8_weights'] != q:
        raise ValueError('native Compact.entry differs from independent bytes')
    return {'native_find_equal':True, 'native_entry_equal':True,
            'index':native_index, 'record_offset':result['record_offset'],
            'length':result['length']}
