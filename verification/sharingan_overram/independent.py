"""Read-only, bounded independent evidence checks; no permutation implementation.

A complete bitmap proves address coverage only to the extent that the native
runner set each bit after a successful checked query. It is not a disk-I/O trace
or evidence that every addressed page was simultaneously resident.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct

PAGE = 4096
GIB = 1 << 30
MAX_HASH_BYTES = 32 << 20


def dense_arithmetic(file_bytes=40 * GIB, dir_bits=25):
    """Solve capacity independently by monotone integer bisection, in pages."""
    def sections(groups):
        sizes = [8 * (2 ** dir_bits + 1), groups * 64 * 8,
                 groups * 64, groups * 8, groups * PAGE]
        starts, cursor = [], PAGE
        for size in sizes:
            starts.append(cursor)
            cursor += ((size + PAGE - 1) // PAGE) * PAGE
        return starts, cursor
    low, high = 0, file_bytes // PAGE
    while low < high:
        guess = (low + high + 1) // 2
        if sections(guess)[1] <= file_bytes:
            low = guess
        else:
            high = guess - 1
    starts, used = sections(low)
    return dict(groups=low, rows=64 * low, page_bytes=PAGE,
                unique_payload_page_bytes=low * PAGE,
                unique_payload_gib=low * PAGE / GIB,
                offsets=starts, aligned_used_bytes=used,
                file_bytes=file_bytes, next_group_fits=sections(low + 1)[1] <= file_bytes)


def verify_bitmap(path, groups, expected_count=None):
    """Hash and popcount every byte; reject length errors and nonzero tail bits."""
    if type(groups) is not int or groups < 1:
        raise ValueError('positive integer group count required')
    path = Path(path)
    required = (groups + 7) // 8
    if required > MAX_HASH_BYTES or path.stat().st_size != required:
        raise ValueError('bitmap size/cap mismatch')
    digest, count, seen, last = hashlib.sha256(), 0, 0, 0
    # Deliberately use a lookup table rather than the native count_ones path.
    population = [bin(value).count('1') for value in range(256)]
    with path.open('rb') as stream:
        while chunk := stream.read(65536):
            seen += len(chunk)
            if seen > required:
                raise ValueError('bitmap grew during validation')
            digest.update(chunk)
            count += sum(population[value] for value in chunk)
            last = chunk[-1]
    if seen != required:
        raise ValueError('bitmap truncated during validation')
    if groups % 8 and last & (255 << (groups % 8)):
        raise ValueError('nonzero out-of-domain tail bits')
    if expected_count is not None and count != expected_count:
        raise ValueError('bitmap count differs from claim')
    return dict(path=str(path.resolve()), sha256=digest.hexdigest(), bitmap_bytes=seen,
                distinct_pages=count, distinct_page_address_bytes=count * PAGE,
                full_coverage=count == groups,
                limitation='coverage relies on native post-query bit recording; not resident bytes or disk reads')


def allocation_snapshot(path):
    """Metadata query only: physical allocation is not whole-file integrity."""
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    if os.name == 'nt':
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        fn = kernel.GetCompressedFileSizeW
        fn.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
        fn.restype = ctypes.c_uint32
        upper = ctypes.c_uint32()
        ctypes.set_last_error(0)
        lower = fn(str(path), ctypes.byref(upper))
        if lower == 0xffffffff and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        allocated = (upper.value << 32) + lower
        attributes = stat.st_file_attributes
    else:
        allocated, attributes = stat.st_blocks * 512, None
    return dict(path=str(path), logical_bytes=stat.st_size,
                actual_allocation_bytes=allocated, file_attributes=attributes,
                sparse_attribute=bool(attributes & 0x200) if attributes is not None else None,
                compressed_attribute=bool(attributes & 0x800) if attributes is not None else None)


def verify_order_stream(path, groups, bitmap_path=None, stage=None, require_complete=True):
    """Stream actual uint32LE page IDs; no generator/permutation reuse.

    At most a 64 KiB chunk and one bit per domain page are held. The stream
    comes from the checked-query recorder, so trust in that instrumentation
    remains necessary. A failed/partial run can use require_complete=False.
    """
    path = Path(path)
    before = path.stat()
    if type(groups) is not int or not 0 < groups <= 2 ** 32:
        raise ValueError('uint32 page domain required')
    if before.st_size % 4 or before.st_size > groups * 4:
        raise ValueError('order stream is truncated or exceeds a single cycle')
    seen = bytearray((groups + 7) // 8)
    digest, count, page_sum, page_xor = hashlib.sha256(), 0, 0, 0
    trace_hash, first, last = 0xcbf29ce484222325, [], []
    domain_buckets = [0] * 64
    with path.open('rb') as stream:
        while chunk := stream.read(65536):
            if len(chunk) % 4:
                raise ValueError('partial uint32 in stream')
            digest.update(chunk)
            for (page,) in struct.iter_unpack('<I', chunk):
                if page >= groups:
                    raise ValueError('page ID outside domain')
                byte_index, shift = divmod(page, 8)
                bit = 1 << shift
                if seen[byte_index] & bit:
                    raise ValueError('duplicate queried page')
                seen[byte_index] |= bit
                count += 1
                page_sum += page
                page_xor ^= page
                domain_buckets[page * 64 // groups] += 1
                trace_hash = ((trace_hash ^ page) * 0x100000001b3) % 2 ** 64
                if len(first) < 16:
                    first.append(page)
                last.append(page)
                if len(last) > 16:
                    del last[0]
    after = path.stat()
    if count * 4 != before.st_size or (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError('order stream changed while checking')
    if require_complete and count != groups:
        raise ValueError('incomplete order stream')
    if bitmap_path is not None:
        bitmap = verify_bitmap(bitmap_path, groups, count)
        with Path(bitmap_path).open('rb') as stream:
            if stream.read(len(seen) + 1) != seen:
                raise ValueError('order-derived bitmap differs from saved bitmap')
    else:
        bitmap = None
    if stage is not None:
        claims = dict(queries=count, unique_pages=count, page_sum=page_sum % 2 ** 64,
                      page_xor=page_xor, trace_hash_fnv1a_pages=trace_hash,
                      checksum_all_64_bytes=count * 255 % 2 ** 64)
        if any(stage[key] != value for key, value in claims.items()):
            raise ValueError('order stream differs from native stage counters/hashes')
        for key in ('domain_bucket_query_counts', 'domain_bucket_unique_counts'):
            if key in stage and stage[key] != domain_buckets:
                raise ValueError('order stream differs from domain bucket counts')
    return dict(path=str(path.resolve()), queries=count, distinct_pages=count,
                complete=count == groups, page_sum=page_sum, page_xor=page_xor,
                trace_hash_fnv1a_pages=trace_hash, sha256=digest.hexdigest(),
                first_pages=first, last_pages=last, bitmap=bitmap,
                domain_bucket_counts=domain_buckets,
                verification='all recorded page IDs independently range/duplicate checked; no permutation recreation')


def hash_manifest(paths, max_bytes=MAX_HASH_BYTES):
    """Hash explicitly selected small artifacts, fail before reading if over cap.

    Never pass the dense file: this cap intentionally precludes hashing weights
    or the 40 GiB generated fixture. Hashes anchor the preserved evidence, not
    the truth of claims inside that evidence.
    """
    if not 0 <= max_bytes <= MAX_HASH_BYTES:
        raise ValueError('invalid manifest cap')
    selected = [Path(path).resolve(strict=True) for path in paths]
    if len(set(selected)) != len(selected):
        raise ValueError('duplicate artifact paths')
    if sum(path.stat().st_size for path in selected) > max_bytes:
        raise ValueError('manifest total byte cap exceeded')
    result, consumed = [], 0
    for path in selected:
        before = path.stat()
        digest, size = hashlib.sha256(), 0
        with path.open('rb') as stream:
            while chunk := stream.read(min(65536, max_bytes - consumed + 1)):
                consumed += len(chunk)
                size += len(chunk)
                if consumed > max_bytes:
                    raise ValueError('artifact grew beyond manifest cap')
                digest.update(chunk)
        after = path.stat()
        if (size != before.st_size or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns):
            raise ValueError('artifact changed while hashing')
        result.append(dict(path=str(path), bytes=size, sha256=digest.hexdigest()))
    return dict(algorithm='sha256', total_hashed_bytes=consumed, files=result)


def legacy_query_checksum(rows, positioned_rows=()):
    """Old V2 word-sum checksum for explicit row lists, without Feistel/mix reuse.

    Full-run verification needs independently preserved queried-row evidence;
    a bitmap alone omits which of 64 rows per page was selected and read order.
    """
    def word(row):
        if type(row) is not int or not 0 <= row < 2 ** 30:
            raise ValueError('synthetic row out of bounds')
        digits = [(row // 32 ** index) % 32 for index in range(6)]
        return sum(value * 256 ** index for index, value in enumerate(digits)) + (255 - sum(digits)) * 256 ** 6
    total = sum(word(row) + row for row in rows)
    total += sum(word(row) for row in positioned_rows)
    return total % 2 ** 64


def verify_stage(stage, groups):
    """TrueOverRAM sums bytes (255 per synthetic row), independent of order.

    This detects a bad claimed count/checksum relation; it is not a proof of
    page contents, distinct queries or ordering by itself.
    """
    count = stage['queries']
    if type(count) is not int or count < 0:
        raise ValueError('invalid query count')
    if any(stage[field] != count for field in ('compact_find_calls', 'compact_entry_calls')):
        raise ValueError('find/entry call count mismatch')
    if stage['checksum_all_64_bytes'] != count * 255 % 2 ** 64:
        raise ValueError('byte checksum mismatch')
    bitmap = verify_bitmap(stage['bitmap_path'], groups, stage['unique_pages'])
    if bool(stage['full_global_coverage']) != bitmap['full_coverage']:
        raise ValueError('full-coverage claim mismatch')
    if count < bitmap['distinct_pages']:
        raise ValueError('more distinct pages than queries')
    histograms = {name: verify_histogram(stage[name]) for name in ('compact', 'query_end_to_end')}
    if any(result['operations'] != count for result in histograms.values()):
        raise ValueError('histogram operation count differs from queries')
    return dict(bitmap=bitmap, histograms=histograms,
                verified_checksum_all_64_bytes=count * 255 % 2 ** 64)


def verify_histogram(value):
    counts = value['bins_counts']
    operations, maximum = value['operations'], value['max_ns_exact']
    if (len(counts) != 39902 or any(type(n) is not int or n < 0 for n in counts)
            or type(operations) is not int or sum(counts) != operations):
        raise ValueError('histogram cardinality/count mismatch')
    if (type(maximum) is not int or maximum < 0
            or (counts[-1] and maximum <= 3_000_000_000)
            or (not counts[-1] and maximum > 3_000_000_000)):
        raise ValueError('histogram maximum/overflow mismatch')
    computed = {}
    for percentile in (50, 95, 99):
        rank, cumulative, bound = (operations * percentile + 99) // 100, 0, None
        if operations:
            for index, count in enumerate(counts):
                cumulative += count
                if cumulative >= rank:
                    bound = maximum if index == 39901 else (index * 1000 if index <= 10000 else 10_000_000 + (index - 10000) * 100_000)
                    break
        key = f'p{percentile}_ns_upper_bound'
        if value[key] != bound:
            raise ValueError(f'{key} differs from independently calculated rank')
        computed[key] = bound
    return dict(operations=operations, **computed)


if __name__ == '__main__':
    print(json.dumps(dense_arithmetic(), indent=2))
