"""Summarize a verified seed-11 checkpoint and its local run logs."""
import json
import os
from pathlib import Path

import psutil


STREETS = (('preflop','翻前'), ('flop','翻牌'), ('turn','转牌'), ('river','河牌'))
TARGET = 300_000_000
GIB = 2**30


def growth_windows(job, iteration, rows):
    points = {0: 0}
    for log in sorted(job.glob('native-*.log')):
        with log.open('rb') as stream:
            for line in stream:
                if not line.startswith(b'{') or not line.endswith(b'\n'):
                    continue
                entry = json.loads(line)
                step = entry.get('progress', entry.get('iteration'))
                count = entry.get('infosets')
                if isinstance(step, int) and isinstance(count, int) and 0 < step < iteration and count <= rows:
                    points[step] = count
    windows = {}
    for name, fraction in [('last_half', 0.5), ('last_quarter', 0.75)]:
        if len(points) < 3:
            continue
        anchor = min(points, key=lambda step: abs(step - iteration*fraction))
        if abs(anchor - iteration*fraction) > iteration*0.1:
            continue
        windows[name] = dict(from_iteration=anchor, to_iteration=iteration,
                             rows_per_iteration=(rows-points[anchor])/(iteration-anchor))
    return windows


def write_report(root, config, checkpoint_path, mark):
    if config['seed'] != 11 or mark['seed'] != 11:
        raise ValueError('容量报告仅适用于种子 11')
    step, rows = mark['iteration'], mark['infosets']
    job = checkpoint_path.parent.parent
    counters = mark['street_stats']
    full_history = counters['baseline_unclassified_rows'] == 0 and counters['coverage_from_iteration'] == 0
    streets = {}
    lines = [f'V7 种子 11 · {step:,} 次迭代 · {rows:,} 个不同局面',
             '街道       只见一次       反复遇到的局面       重复访问次数       遗憾值实际更新过的局面']
    for key, name in STREETS:
        c = counters[key]
        once = c['new_rows'] - c['repeat_rows'] if full_history else None
        if once is not None and once < 0:
            raise ValueError('分街首次和重复计数不一致')
        streets[key] = dict(c, seen_once=once)
        lines.append(f"{name}       {once if once is not None else '历史不完整'}       {c['repeat_rows']:,}       "
                     f"{c['repeat_visits']:,}       {c['updated_rows']:,}")
    lines.append('同一局面实际改变一次或多次，在更新列均计一个。')

    growth = growth_windows(job, step, rows)
    total = psutil.virtual_memory().total
    # Packed index alone uses 12 bytes per slot. The soft guard always leaves at least
    # 10% of the hard index guard free. Ignoring the arena, Windows and other allocations
    # gives an intentionally generous ceiling for an in-RAM run on this machine.
    ceiling = max(0, (total-4*GIB)//12) * mark['runtime_index_guard_pct'] * 9 // 1000
    remaining = max(0, TARGET-step)
    allowable = max(0, ceiling-rows)/remaining if remaining else None
    rate = growth.get('last_quarter', {}).get('rows_per_iteration')
    if step >= TARGET:
        verdict = '已在本机达到 3 亿次。'
    elif mark.get('checkpoint_reason') == 'capacity_checkpoint':
        verdict = '这次配置已到策略表容量保护线，原配置无法继续到 3 亿次。'
    else:
        verdict = '已取得完整存档，尚未达到 3 亿次。'
    lines.extend(['', verdict])
    if remaining:
        lines.append(f'按本机 {total/GIB:.2f} GiB 物理内存、预留 4 GiB，把其余空间全给索引，'
                     f'余下迭代平均每次最多还能增加 {allowable:.2f} 个局面。实际可用空间还要扣除数值区等开销。')
        if rate is not None:
            lines.append(f'末四分之一区间实测每次净增 {rate:.2f} 个局面。')
        if rate is not None and rate > allowable:
            lines.append('照末段速度增长，本机内存容纳不了 3 亿次；未来能否大幅放缓尚无实测。')
        else:
            lines.append('现有数据不足以判定 32GB 可以完成全程。')

    resources = [json.loads(path.read_bytes()) for path in job.glob('native-*.resources.json')]
    result = dict(seed=11, iteration=step, infosets=rows, target_iterations=TARGET,
                  checkpoint_path=str(checkpoint_path), checkpoint_reason=mark.get('checkpoint_reason'),
                  coverage_from_iteration=counters['coverage_from_iteration'], streets=streets,
                  growth=growth, capacity_guard=mark['capacity_guard'], physical_ram_bytes=total,
                  optimistic_resident_index_row_ceiling=ceiling, remaining_average_rows_per_iteration=allowable,
                  peak_process_rss_bytes=max((r['peak_rss_bytes'] for r in resources if 'peak_rss_bytes' in r), default=None),
                  min_available_ram_bytes=min((r['min_ram_bytes'] for r in resources if 'min_ram_bytes' in r), default=None))
    dest = Path(root)/'capacity'
    dest.mkdir(exist_ok=True)
    for name, content in [('结果.txt', '\n'.join(lines)), ('summary.json', json.dumps(result, ensure_ascii=False, indent=2))]:
        tmp = dest / (name+'.tmp')
        tmp.write_text(content+'\n', encoding='utf-8')
        os.replace(tmp, dest/name)
