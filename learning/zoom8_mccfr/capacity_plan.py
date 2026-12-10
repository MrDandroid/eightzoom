"""Size a resident V7 table after a committed capacity stop and child exit.

All byte counts are integers. ZOOM8 geometry uses decimal GB and describes
addressable training cells, not resident bytes. Output RAM is an estimate;
live trainer guards remain authoritative as values and other users change.
"""
import math


GIB = 1 << 30
MIB = 1 << 20
GB = 10**9
MAX_SLOTS = 1 << 46  # packed Slot::offset
MAX_BYTES = (1 << 63) - 1


def _ceil(n, d):
    return (n + d - 1) // d


def _integer(n):
    if type(n) is not int or not 0 <= n <= MAX_BYTES:
        raise ValueError("invalid byte or count field: {!r}".format(n))
    return n


def _from_gb(value):
    if isinstance(value, bool):
        raise ValueError("invalid GB value")
    n = float(value) * GB
    if not math.isfinite(n) or not 0 < n < MAX_BYTES:
        raise ValueError("invalid GB value: {!r}".format(value))
    return max(1, int(round(n)))


def _gb_string(n):
    whole, fraction = divmod(n, GB)
    return '{}.{:09d}'.format(whole, fraction).rstrip('0').rstrip('.')


def _table(index_bytes):
    # Same two truncations and floating-point conversions as Runtime::resolve
    # followed by Store::with_packed_index.
    n = float(_gb_string(index_bytes)) * 1e9
    return max(16, int(n / 16.0 * .7) * 10 // 7)


def _arena_slots(n):
    return int(float(_gb_string(n)) * 1e9 / 4.0)


def _index_base(entries):
    return 192 * _ceil(entries, 16) + 56  # 16 entries/block + alignment


def _soft(hard, batch):
    return max(0, hard - max(_ceil(hard, 10), 2 * batch))


def _hard_needed(target, batch):
    # A batch can start only when the current count is STRICTLY below soft.
    need = target + 1
    return max(_ceil(need * 10, 9), need + 2 * batch)


def growth_plan(marker, env, available_bytes, free_bytes, checkpoint_bytes, *,
                ram_floor=64*GIB, disk_floor=50*GIB):
    """Return resize overrides, or a reason a complete next batch cannot fit.

    available_bytes must be sampled after the previous child exits. The caller
    supplies only verified reclaimable exclusive, same-filesystem bytes of the
    previous main blueprint in checkpoint_bytes. Extra files, sparse holes and
    shared extents do not count. Optional _growth_observed_peak_bytes is the
    previous child's VmHWM; _growth_fill_bytes is the preflop sidecar's length.
    _growth_restore_copy_bytes is new disk consumption, if restoring the old
    average needs to materialize a working copy in place of a shared hard link.
    """
    try:
        return _growth_plan(marker, env, *map(_integer, (available_bytes, free_bytes,
                            checkpoint_bytes, ram_floor, disk_floor)))
    except (ArithmeticError, KeyError, TypeError, ValueError) as error:
        return dict(ok=False, reason='invalid_capacity_evidence', detail=str(error), environment={})


def _growth_plan(m, env, available, free, credit, ram_floor, disk_floor):
    guard = m['capacity_guard']
    if (m['rules'] != 'zoom8-mixed-depth-v7' or m['runtime_storage_layout'] != 'v7-lossless-packed'
            or m['snapshot_storage_mode'] != 'v7_timed_lossless'
            or m['checkpoint_reason'] != 'capacity_checkpoint' or guard['stop_before_next_batch'] is not True
            or m.get('full') or m.get('collisions', 0)):
        raise ValueError('expected a clean resident timed V7 capacity checkpoint')
    rows, slots = _integer(m['infosets']), _integer(m['slots'])
    batch_rows = _integer(guard['max_batch_new_rows'])
    batch_slots = _integer(guard['max_batch_new_slots'])
    pct, threads = _integer(m['runtime_index_guard_pct']), _integer(m['runtime_threads'])
    if (not 0 < rows <= slots <= min(MAX_SLOTS, 16*rows)
            or (rows, slots) != (_integer(guard['rows']), _integer(guard['slots']))
            or not (rows >= _integer(guard['soft_index_rows']) or slots >= _integer(guard['soft_arena_slots']))
            or not 0 < batch_rows <= rows or not 0 < batch_slots <= slots
            or threads < 1 or not 0 < pct <= (80 if threads == 1 else 65)):
        raise ValueError('invalid capacity stop counts or guard settings')
    old_index = _from_gb(m['runtime_index_gb'])
    old_arena = _from_gb(m['runtime_arena_gb'])
    budget = _from_gb(m['runtime_store_budget_gb'])
    actual_index = _from_gb(m['runtime_allocated_index_gb'])
    actual_arena = _from_gb(m['runtime_allocated_arena_gb'])
    old_table = _table(old_index)
    old_limit = _arena_slots(old_arena)
    if not (old_table >= rows and slots <= old_limit <= MAX_SLOTS):
        raise ValueError('checkpoint exceeds current address space')
    old_base = _index_base(old_table)
    if actual_index + 1 < old_base:
        raise ValueError('allocated index smaller than its packed blocks')
    exceptions = max(0, actual_index - old_base)
    snapshots = _integer(m['snapshot_count'])
    copy_bytes = _integer(m.get('_growth_restore_copy_bytes', 0))
    if copy_bytes > 32 + 8*snapshots + 8*slots:
        raise ValueError('invalid snapshot working-copy size')
    # A v7_timed_lossless save can promote to wide sums on the 258th fold.
    # Match TrainingCheckpoints::timed_save_space at the current boundary.
    width = 8 if snapshots >= 257 else 2
    old_raw = 24 + 18*rows + 4*slots
    if m.get('checkpoint_encoding') not in (None, 'zstd-1'):
        raise ValueError('unknown checkpoint encoding')
    if m.get('checkpoint_encoding'):
        if _integer(m['checkpoint_uncompressed_bytes']) != old_raw:
            raise ValueError('wrong blueprint logical size')
        old_payload = _integer(m['checkpoint_storage_bytes'])
    else:
        old_payload = old_raw
    credit = min(credit, old_payload)
    encoding = env.get('ZOOM8_CHECKPOINT_ZSTD', '0')
    if encoding not in ('0', '1'):
        raise ValueError('invalid checkpoint encoding override')
    fill_bytes = _integer(m.get('_growth_fill_bytes', 16))
    if fill_bytes < 16 or (fill_bytes-16) % 16 or fill_bytes-16 > 16*slots:
        raise ValueError('invalid preflop-fill.bin length')
    if 'preflop_fill_sha256' in m and '_growth_fill_bytes' not in m:
        raise ValueError('missing preflop-fill.bin length for this checkpoint')
    fill = fill_bytes - 16
    peak = _integer(m.get('_growth_observed_peak_bytes', 0))
    # Include loaded bucket tables, runtime, work stacks and allocator overhead.
    # Prefer observed process peak. The fallback includes a 1 GiB working
    # allowance when a process was already gone before monitoring began.
    old_flags = 8*_ceil(slots,32)
    other = max(64*MIB + threads*2*MIB, peak-actual_index-actual_arena-old_flags-fill) if peak else GIB + threads*2*MIB
    # Grow towards half the observed working set; never use that preference as
    # an admission threshold. Binary search falls back to one observed batch.
    desired = max(1, min(rows//(2*batch_rows), slots//(2*batch_slots)))

    def candidate(batches):
        r, s = rows + batches*batch_rows, slots + batches*batch_slots
        # Stop checks occur *before* the next batch. Size for the final
        # batch's entry point; reserve RAM and save space for its endpoint.
        before_rows, before_slots = r-batch_rows, s-batch_slots
        entries = _ceil(_hard_needed(before_rows, batch_rows)*100, pct)
        # Only enlarge a dimension when its existing soft bound is inadequate.
        index = old_index if _soft(old_table*pct//100, batch_rows) > before_rows else max(old_index, 16*entries + 64)
        needed_slots = _ceil(_hard_needed(before_slots, batch_slots)*5, 4)
        arena = max(old_arena, 4*needed_slots)
        if _arena_slots(arena) < needed_slots:
            arena += 4
        limit = _arena_slots(arena)
        table = _table(index)
        soft_rows = _soft(table*pct//100, batch_rows)
        soft_slots = _soft(limit*4//5, batch_slots)
        stats = dict(planned_batches=batches, requested_batches=desired, target_rows=r, target_slots=s,
                     soft_rows=soft_rows, soft_slots=soft_slots, index_nominal_bytes=index, arena_nominal_bytes=arena,
                     available_bytes=available, free_bytes=free, ram_floor_bytes=ram_floor, disk_floor_bytes=disk_floor,
                     reclaimable_bytes=credit, observed_peak_bytes=peak)
        def result(reason, updates=None):
            return dict(stats, ok=(reason=='fits'), reason=reason, environment=updates or {})
        if (limit > MAX_SLOTS or index+arena >= MAX_BYTES or soft_rows <= before_rows or soft_slots <= before_slots):
            return result('address_limit')
        base = _index_base(table)
        overflow = _ceil(exceptions*r, rows)
        # Chunk directory is address-space dependent; compressed pages and
        # exception vectors grow with actual touched slots and rows. Account
        # separately for extra arena/street directory space of larger geometry.
        packed_arena = _ceil(actual_arena*s,slots) + 24*(_ceil(limit,8192)-_ceil(old_limit,8192))
        flags = 256+8*_ceil(s,32)+_ceil(s,32768)
        projected_fill = 16*_ceil((fill//16)*s,slots)
        resident = base + overflow + packed_arena + flags + projected_fill + other
        # The row-validation bitmap is temporary during load; checkpoint IO
        # streams rows and values in independent bounded buffers. Full logical
        # raw bytes NEVER have to be in RAM. Native fold buffers self-throttle
        # to 1/4 of headroom above the physical reserve, with a 1 MiB minimum.
        restore = 8*_ceil(slots,64) + 18*min(rows,1 << 20)
        save = max(36*min(r,1 << 20), 4*min(s,1 << 22)) + 16*MIB
        fold = min(s*width,max(MIB,(available-ram_floor-resident-16*MIB)//4))
        # SlotCoverage drops before packed arena contents and the street
        # flags are restored. Do not charge that bitmap atop a fully grown
        # resident model; on a large checkpoint those phases differ by GiB.
        restore_peak = base + exceptions + 24*_ceil(limit,8192) + other + restore
        peak_estimate = max(resident + max(save, fold), restore_peak)
        raw = 24 + 18*r + 4*s
        sums = 32 + 8*snapshots + width*s
        full = raw + flags + projected_fill + 16*MIB + sums
        if encoding == '1':
            full += raw//256 + MIB
        working = sums + GIB
        required = copy_bytes + max(0, full-credit) + working
        stats.update(packed_index_base_bytes=base, index_exception_bytes=overflow,
                     observed_arena_bytes_per_slot=actual_arena/slots, observed_index_extra_bytes_per_row=exceptions/rows,
                     estimated_arena_bytes=packed_arena, estimated_peak_ram_bytes=peak_estimate,
                     estimated_other_ram_bytes=other, restore_buffer_bytes=restore,
                     raw_checkpoint_bytes=raw, save_disk_bytes=full, working_disk_bytes=working,
                     restore_copy_disk_bytes=copy_bytes,
                     disk_required_bytes=required)
        if available <= ram_floor + peak_estimate:
            return result('ram_floor')
        if free <= disk_floor + required:
            return result('disk_save_reserve')
        values = {'ZOOM8_INDEX_GB':index, 'ZOOM8_ARENA_GB':arena,
                  'ZOOM8_STORE_GB':max(budget, index+arena)}
        return result('fits',{key:_gb_string(n) for key,n in values.items()
                              if key not in env or _from_gb(env[key]) != n})

    small = candidate(1)
    if not small['ok'] or desired == 1:
        return small
    full = candidate(desired)
    if full['ok']:
        return full
    lo, hi = 1, desired
    while hi-lo > 1:
        middle = (lo+hi)//2
        attempt = candidate(middle)
        if attempt['ok']:
            lo, small = middle, attempt
        else:
            hi = middle
    return small
