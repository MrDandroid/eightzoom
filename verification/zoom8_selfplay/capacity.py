"""Lossless live Store geometry planning; allowances are not peak guarantees.

Only unused allocation changes. Every saved row, arena offset, regret and
average accumulator is retained by the native streamed checkpoint loader.
"""
from pathlib import Path
import struct

from .resource_estimator import GIB, MIB


class CapacityBudgetError(ValueError):
    """The saved learning state plus safe growth does not fit this budget."""


def checkpoint_shape(path):
    path = Path(path)
    with path.open('rb') as f:
        header = f.read(24)
    if len(header) != 24:
        raise ValueError('训练检查点头部不完整')
    magic, infosets, used = struct.unpack('<8sQQ', header)
    if (magic != b'PLBP4\0\0\0' or not 0 < infosets <= used
            or path.stat().st_size != 24+18*infosets+4*used):
        raise ValueError('训练检查点格式、记录数量或文件长度不一致')
    return infosets, used


def plan_capacity(*, infosets, used_slots, archive_bytes, bucket_bytes, workers, budget_bytes,
                  segmented_history=False, capture_rows=0, capture_file_bytes=0,
                  protection_only=False, disk_averages=False):
    values = (infosets, used_slots, archive_bytes, bucket_bytes, workers, budget_bytes)
    if any(type(x) is not int or x <= 0 for x in values) or infosets > used_slots:
        raise ValueError('容量规划需要有效的检查点、历史归档、线程数及内存预算')
    if (type(capture_rows) is not int or not 0 <= capture_rows <= infosets
            or type(capture_file_bytes) is not int or capture_file_bytes<0):
        raise ValueError('快照结构数量无效')
    # The archive is decoded into a growing Builder; save verification also holds
    # an Archive. Allow four times its current bytes plus explicit growth slack.
    reserves = dict(history_bytes=2*GIB+16*MIB if segmented_history else max(2*GIB, 4*archive_bytes),
                    worker_bytes=workers*64*MIB, io_ui_bytes=384*MIB,
                    growth_margin_bytes=GIB if protection_only else max(GIB, budget_bytes//10))
    # Sorted key/Slot cache, merge peak (two 24-byte vectors), plus new keys.
    # Row value storage is already in the history/capture allowance. Preserve
    # the independent growth margin instead of silently spending it twice.
    reserves['capture_structure_bytes'] = (max(48*capture_rows,
        40*capture_rows+2*capture_file_bytes,24*capture_rows+4*capture_file_bytes)+128*MIB
        if capture_rows else 0)
    reserves['native_minimum_extra_bytes'] = max(0,4*GIB-sum(reserves.values()))
    overhead = sum(reserves.values())
    # Protection-only runs have no extra RSS/forecast ceiling. Retain the native
    # mandatory allocation preflight (complete arrays+4GiB non-array work), and
    # record the broader forecast for information only. Actual host RAM/disk
    # guards decide runtime stopping, including unpredictable transient peaks.
    admission_overhead=4*GIB if protection_only else overhead

    # The disk folder uses bounded chunks covered by the I/O allowance.
    # Earlier runs keep one u64 average value per regret slot in RAM.
    ram_per_slot = 4 if disk_averages else 12

    def geometry(arena, constrained_index=False):
        if constrained_index:
            # Every inserted infoset needs at least one regret slot. Even at
            # one new row per slot, the index won't save before the arena does.
            remaining_slots = arena*3//4 - used_slots
            rows_at_save = infosets + remaining_slots
            min_entries = (5*rows_at_save + 2)//3      # floor(entries*3/5) >= rows_at_save
            max_infosets = (7*min_entries + 9)//10     # floor(max_infosets*10/7) >= min_entries
        else:
            max_infosets = max((infosets*105*arena+100*used_slots-1)//(100*used_slots),
                               (infosets*14+10)//11)
        index = max(16, max_infosets*10//7)
        arrays = ram_per_slot*arena+16*index+bucket_bytes
        return max_infosets, index, arrays

    # Require useful runway rather than repeatedly restoring a full checkpoint.
    # Continuous mode must not stop just because a legacy large-runway target
    # cannot fit.74% is still below the unchanged75% save /80% native guard;
    # short sessions can save and resize again without dropping learning data.
    minimum = max(1 << 26, (used_slots*100+73)//74 if protection_only else (used_slots*10+6)//7)
    mi, ix, arrays = geometry(minimum)
    constrained_index = False
    if protection_only and arrays + admission_overhead > budget_bytes:
        compact = geometry(minimum, constrained_index=True)
        if compact[2] < arrays:
            mi, ix, arrays = compact
            constrained_index = True
    required = arrays+admission_overhead
    if required > budget_bytes:
        if protection_only:
            raise CapacityBudgetError(
                f'按系统保留4GiB可用内存保护，完整恢复及临时分配预计至少需要 {required/GIB:.2f}GiB；'
                f'当前可安全分配 {budget_bytes/GIB:.2f}GiB。最近检查点已保留，不能丢弃学习数据。')
        raise CapacityBudgetError(
            f'保留全部学习数据并预留继续训练空间，规划至少需要 {required/GIB:.2f}GiB；'
            f'本轮上限为 {budget_bytes/GIB:.2f}GiB。原检查点已保留，不能靠丢弃策略继续。')
    lo, hi = minimum, (budget_bytes-admission_overhead-bucket_bytes)//ram_per_slot+1
    if protection_only:
        # Do not fill spare RAM with empty index/arena capacity. Start with a
        # useful70% occupancy target, then resize at durable recovery points.
        # When that target cannot fit, the74% minimum still permits progress.
        desired=max(1<<26,(used_slots*10+6)//7)
        hi=min(hi,desired+1)
    while lo+1 < hi:
        mid = (lo+hi)//2
        if geometry(mid, constrained_index)[2]+admission_overhead <= budget_bytes:
            lo = mid
        else:
            hi = mid
    mi, ix, arrays = geometry(lo, constrained_index)
    return dict(format='zoom8-lossless-live-capacity-v1', allocation_slots=lo,
                index_max_infosets=mi, index_capacity=ix, array_bytes=arrays,
                index_sizing='one_new_row_per_remaining_slot' if constrained_index else 'density_headroom',
                planned_bytes=arrays+admission_overhead, budget_bytes=budget_bytes, disk_averages=disk_averages,
                estimated_peak_bytes=arrays+overhead,
                estimated_peak_is_stop_limit=not protection_only,
                source_infosets=infosets, source_used_slots=used_slots,
                arena_save_slots=lo*3//4, index_save_infosets=ix*3//5,
                allowances=reserves, guaranteed_peak_bound=False,
                history_storage='segmented' if segmented_history else 'legacy',
                history_cache_bytes=16*MIB if segmented_history else None,
                note='保留完整学习数据；历史增长与分配器峰值仍由实测保护线监控')


def full_frame_size(snapshot):
    if not snapshot.get('identity_format'):
        return snapshot.get('file_bytes', 0)
    # Incremental file_bytes counts only changes in this frame. A full anchor
    # has up to 16 index bytes and MAX_ACTIONS=24 f32 weights per nonuniform
    # row, plus the native 1 MiB metadata limit, prefix and checksum.
    rows = snapshot['rows']
    if type(rows) is not int or not 0 <= rows <= snapshot['total_source_rows']:
        raise ValueError('增量快照有效记录数无效')
    return rows*(16+24*4) + MIB + 44


def plan_from_manifest(manifest, workers, budget_bytes, bucket_bytes, *, protection_only=False, disk_averages=False):
    boundary = manifest['completed_boundary']
    raw = manifest['raw_proofs'][str(boundary)]['path']
    infosets, used = checkpoint_shape(raw)
    archive = Path(manifest['storage_archive']['path']).stat().st_size
    return plan_capacity(infosets=infosets, used_slots=used, archive_bytes=archive,
                         bucket_bytes=bucket_bytes, workers=workers, budget_bytes=budget_bytes,
                         capture_rows=(manifest.get('snapshots') or [{}])[-1].get('total_source_rows',0),
                         capture_file_bytes=full_frame_size((manifest.get('snapshots') or [{}])[-1]),
                         protection_only=protection_only, disk_averages=disk_averages,
                         segmented_history=manifest['storage_archive'].get('format')=='zoom8-segmented-temporal-f32-v1')
