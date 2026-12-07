"""Read-only training memory planner. Does not load policies or run the trainer.

Array geometry follows pinned blueprint::Store and ResidentSnapshots. Thread,
history, I/O and allocator allowances are planning assumptions, not measured
upper bounds. Live continuation accepts the selected worker count; legacy
commands retain their original single-worker behavior.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

GIB = 1024**3
MIB = 1024**2
REPO = Path(__file__).resolve().parents[2]
BUCKETS = REPO.parent.parent / 'data/eightzoom-real-v1-20261124/buckets-200'


@dataclass(frozen=True)
class Config:
    threads: int = 0
    slots: int = 1 << 29
    models: int = 1
    per_thread_mib: int = 64
    history_mib: int = 2048
    io_mib: int = 128
    margin_percent: int = 25


@dataclass(frozen=True)
class HostInfo:
    cpus: int
    total_bytes: int
    available_bytes: int
    bucket_bytes: int
    disk_free_bytes: int | None = None


def host_info(buckets=BUCKETS):
    import psutil
    from .cpu_workers import available_workers
    cpus=available_workers()
    try:
        size = sum((Path(buckets) / f'{street}.u16').stat().st_size
                   for street in ('flop', 'turn', 'river'))
    except OSError as exc:
        raise ValueError(f'无法读取真实桶表的文件大小：{exc}') from exc
    ram = psutil.virtual_memory()
    try:
        disk_free = psutil.disk_usage(str(REPO)).free
    except OSError:
        disk_free = None
    return HostInfo(cpus, ram.total, ram.available, size, disk_free)


def estimate(config, host, rss_limit_bytes=14*GIB, *, disk_averages=False):
    bounds = {'threads': (-1, 4096), 'slots': (1 << 20, 1 << 36),
              'models': (1, 64), 'per_thread_mib': (1, 65536),
              'history_mib': (0, 1048576), 'io_mib': (1, 65536),
              'margin_percent': (0, 200)}
    for name, (lo, hi) in bounds.items():
        value = getattr(config, name)
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f'{name} 必须是 {lo} 到 {hi} 之间的整数')
    if config.slots & (config.slots - 1):
        raise ValueError('策略表容量必须是 2 的整数次幂')
    if (host.cpus < 1 or host.bucket_bytes <= 0 or host.total_bytes <= 0
            or not 0 <= host.available_bytes <= host.total_bytes):
        raise ValueError('CPU、内存或桶表大小缺失，不能生成完整估算')
    workers = host.cpus if config.threads in (0, -1) else config.threads
    if type(rss_limit_bytes) is not int or rss_limit_bytes < 4*GIB:
        raise ValueError('训练内存保护线至少为4GiB')
    index_slots = max(16, (config.slots // 2) * 10 // 7)
    components = {
        'index_bytes': index_slots * 16,
        'regret_bytes': config.slots * 4,
        'post_sums_bytes': 0 if disk_averages else config.slots * 8,
        'bucket_bytes': host.bucket_bytes,
        'worker_allowance_bytes': workers * config.per_thread_mib * MIB,
        'history_allowance_bytes': config.history_mib * MIB,
        'io_allowance_bytes': max(config.io_mib, 132 if disk_averages else 0) * MIB,
    }
    store = components['index_bytes'] + components['regret_bytes']
    arrays = store + components['post_sums_bytes'] + host.bucket_bytes
    subtotal = sum(components.values())
    peak = (subtotal * (100 + config.margin_percent) + 99) // 100
    total = peak * config.models
    # Existing admission check is a separate conservative preflight policy,
    # not an exact allocation total or a promise that all other checks pass.
    gate = store + host.bucket_bytes + 4*GIB if disk_averages else store*2 + 4*GIB
    required_available = max(total, gate * config.models) + 4 * GIB
    admitted = (workers <= host.cpus and config.models == 1
                and config.slots in (1 << 26, 1 << 27, 1 << 28, 1 << 29))
    return {
        'format': 'zoom8-readonly-resource-estimate-v1',
        'config': asdict(config), 'host': asdict(host),
        'resolved_threads_per_model': workers,
        'total_worker_threads': workers * config.models,
        'cpu_oversubscribed': workers * config.models > host.cpus,
        'components_per_model': components,
        'disk_averages': disk_averages,
        'array_capacity_per_model_bytes': arrays,
        'subtotal_per_model_bytes': subtotal,
        'planning_peak_per_model_bytes': peak,
        'planning_peak_all_models_bytes': total,
        'native_preflight_per_model_bytes': gate,
        'required_available_with_floor_bytes': required_available,
        'available_ram_shortfall_bytes': max(0, required_available - host.available_bytes),
        'owned_process_budget_bytes': rss_limit_bytes,
        'owned_budget_exceeded': total > rss_limit_bytes,
        'available_ram_floor_bytes': 4 * GIB,
        'production_entry_compatible': admitted,
        'assumptions': {
            'per_thread_mib': config.per_thread_mib,
            'history_mib': config.history_mib,
            'io_mib': config.io_mib,
            'margin_percent': config.margin_percent,
            'status': 'planning allowances, not measured multi-thread peak',
        },
        'limitations': [
            '主要数组按完整容量计费，区别于实际已触碰页面的 RSS。',
            '每线程临时空间、历史快照/归档和 I/O 预留为假设；未实测多线程峰值。',
            '归档、临时对象及分配器可能超出预留；该结果不是严格内存上界。',
            '保存恢复峰值包含在预留及余量中，需真实工作负载验证。',
            '0/-1 表示全部可用线程；正式续训会从训练进程核对实际线程数。',
            '容量更大不代表支持更多迭代或已经获准训练；现有权限和保护线保持不变。',
        ],
        'guaranteed_upper_bound': False,
        'training_started': False,
        'launch_authorized': False,
    }


def format_report(r):
    def gb(n):
        return f'{n / GIB:.2f} GiB'
    c = r['components_per_model']
    lines = [
        f"每模型线程：{r['resolved_threads_per_model']}　同时训练模型：{r['config']['models']}",
        f"主要数组容量／模型：{gb(r['array_capacity_per_model_bytes'])}",
        f"  信息集索引：{gb(c['index_bytes'])}",
        f"  遗憾值数组：{gb(c['regret_bytes'])}",
        ('  翻后累计使用磁盘分块，工作内存包含在 I/O 预留中。' if r.get('disk_averages')
         else f"  常驻平均策略累计：{gb(c['post_sums_bytes'])}"),
        f"  三街桶表数据：{gb(c['bucket_bytes'])}",
        '',
        f"线程临时预留／模型：{gb(c['worker_allowance_bytes'])}（假设）",
        f"历史／快照预留／模型：{gb(c['history_allowance_bytes'])}（假设）",
        f"保存恢复 I/O 预留／模型：{gb(c['io_allowance_bytes'])}（假设）",
        f"规划峰值／模型：{gb(r['planning_peak_per_model_bytes'])}（含 {r['config']['margin_percent']}% 余量）",
        f"全部模型规划峰值：{gb(r['planning_peak_all_models_bytes'])}",
        '',
        f"现有入口可用内存预检／模型：{gb(r['native_preflight_per_model_bytes'])}",
        f"综合预留后的可用内存需求：{gb(r['required_available_with_floor_bytes'])}",
        f"本机当前可用内存：{gb(r['host']['available_bytes'])}",
        f"可用内存差额：{gb(r['available_ram_shortfall_bytes'])}",
        f"所选进程预算 {gb(r['owned_process_budget_bytes'])}：{'规划值超出' if r['owned_budget_exceeded'] else '规划值未超出'}",
        '现有训练入口线程／容量限制：' + ('符合（仍须其他检查）' if r['production_entry_compatible'] else '不符合，仅作方案估算'),
    ]
    if r['cpu_oversubscribed']:
        lines.append('提示：总线程数超过本机可用 CPU 数。')
    lines += ['', '以下结果只用于规划，不能保证实际峰值低于估算值。']
    lines += r['limitations']
    if r.get('live_capacity_plan'):
        p = r['live_capacity_plan']
        lines = [f"本次自动续训规划：{gb(p['planned_bytes'])}（含预留，非实测峰值）",
                 f"自动存储容量：{p['allocation_slots']:,}；自动索引：{p['index_capacity']:,}",
                 '以下为旧固定容量参考明细；本次实际启动采用上述自动容量。','']+lines
    return '\n'.join(lines)


def historical_peak_range():
    """Existing measured data for explanation only, never used as a peak bound."""
    source = REPO / 'experiments/zoom8-next-training-resources-v1/resource-plan.json'
    try:
        values = json.loads(source.read_text(encoding='utf-8'))['measured']['current1m_training_peak_rss_bytes'].values()
        values = [int(v) for v in values]
        if values and min(values) > 0:
            return min(values), max(values)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def plain_summary(r, historical=None):
    """Explain the same calculation without exposing storage internals."""
    def g(value):
        return f'{value / GIB:.1f} G'
    config = r['config']
    if r.get('live_capacity_plan'):
        p = r['live_capacity_plan']
        admission=(f"建议预留约 {g(p['planned_bytes'])}；当前可用内存对应的容量预算 {g(p['budget_bytes'])}。"
                   if r.get('continuous') else f"建议预留约 {g(p['planned_bytes'])}；所选训练上限 {g(p['budget_bytes'])}。")
        return '\n'.join([
            f"本次使用 {r['resolved_threads_per_model']} 个线程，按最近保存的模型自动安排存储。",
            admission,
            '这是预算估算，不是已经消耗的内存，也不是实际最高用量的保证。', '',
            f"已有 {p['source_infosets']:,} 条策略记录，全部保留。",
            f"主要数组容量约 {g(p['array_bytes'])}，其余预留给历史记录、线程、保存及增长。",
            *(['翻后平均策略按训练日程分次累计，磁盘分块读写。'] if p.get('disk_averages') else []),
            '容量接近上限时先保存，再在预算内自动调整；预算不足时保留进度并停止。',
            ('持续训练只设系统可用内存4GiB、磁盘剩余50GiB保护；不设固定进程内存上限或总迭代/时间上限。'
             if r.get('continuous') else '系统至少保留4GiB可用内存，实际用量会持续监测。'), '',
            f"电脑总内存：{g(r['host']['total_bytes'])}；现在可用：{g(r['host']['available_bytes'])}。",
            f"项目磁盘可用：{g(r['host'].get('disk_free_bytes') or 0)}；磁盘不能替代训练内存。",
            '历史和检查点仍会增长，目前没有可靠的全程磁盘最大值。', '',
            '“仅估算”不会启动训练；点击“估算并开始 / 继续训练”才会实际运行。',
            '内存数字统一按1024进制显示（GiB，页面简称G）。'])
    lines = [
        f"这套设置：{r['resolved_threads_per_model']} 个线程，同时训练 {config['models']} 个任务。",
        f"建议预留约 {g(r['planning_peak_all_models_bytes'])} 内存给训练。",
        '这是预算估算，不是已经消耗的内存，也不是实际最高用量的保证。',
        '', '你的电脑现在够不够？',
        f"电脑总内存：{g(r['host']['total_bytes'])}；现在可用：{g(r['host']['available_bytes'])}。",
        f"开始前建议至少空出 {g(r['required_available_with_floor_bytes'])}。",
        f"这个数字已包含系统预留和现有启动检查，不需要再加一次 {g(r['available_ram_floor_bytes'])}。",
    ]
    if r['available_ram_shortfall_bytes']:
        lines.append(f"按这套保守预算，还需腾出约 {g(r['available_ram_shortfall_bytes'])}；不是要求另外购买这么多内存。")
    else:
        lines.append('按这套保守预算，目前可用内存够用。')
    lines += ['', '目前能不能直接按这个方案训练？']
    reasons = []
    if r['resolved_threads_per_model'] > r['host']['cpus']:
        reasons.append('所选线程数超过本机可用线程数，当前机器不能直接采用。')
    if config['models'] != 1:
        reasons.append('当前训练流程是一个任务结束后再跑下一个，同时训练多个任务还未开放。')
    if config['slots'] > 1 << 29:
        reasons.append('你选择了更大的策略存储容量，当前训练入口还未开放该容量。')
    elif config['slots'] < 1 << 29:
        reasons.append('你选择了比当前模型更小的容量，还需核对已有检查点能否装入。')
    if r['owned_budget_exceeded']:
        reasons.append(f"保守估算超过所选的 {g(r['owned_process_budget_bytes'])} 保护线；启动后仍以实际用量监测为准。")
        reasons.append('保护线是给训练程序设的限额，不是电脑的总内存；可在左侧修改。')
    if reasons:
        lines += reasons
        lines.append('这不等于电脑一定跑不了；需要校准实际用量，并处理相应的程序限制。')
    else:
        lines.append('上述线程和容量符合现有入口限制；实际启动仍由训练程序做检查。')
    if r['resolved_threads_per_model'] > 1:
        lines.append('多线程的实际内存仍需监测；更多线程不保证按比例提速。')
    if historical:
        lines += ['', f'上一轮实际训练峰值约 {g(historical[0])}～{g(historical[1])}。',
                  '那次策略表还没有填满；这里按完整容量和额外余量预留，所以数字更高。']
    if r['host'].get('disk_free_bytes') is not None:
        lines += ['', f"项目所在磁盘可用：{g(r['host']['disk_free_bytes'])}，用于保存模型文件。",
                  '磁盘空间不能替代训练时的电脑内存。',
                  '后续文件占用随训练规模和保留的检查点增加，目前没有可靠的全程最大值。']
    lines += ['', '点击估算不会开始训练，也不会更改训练保护线。',
              '内存数字统一按 1024 进制显示（GiB，页面简称 G）。']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--buckets', type=Path, default=BUCKETS)
    for name in ('threads', 'slots', 'models', 'per_thread_mib', 'history_mib', 'io_mib', 'margin_percent'):
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=getattr(Config(), name))
    args = parser.parse_args(argv)
    config = Config(**{name: getattr(args, name) for name in Config.__dataclass_fields__})
    if args.gui:
        from verification.zoom8_selfplay.resource_estimator_ui import run
        run(config, args.buckets)
    else:
        try:
            result = estimate(config, host_info(args.buckets), disk_averages=True)
        except ValueError as exc:
            parser.error(str(exc))
        # Child processes on Chinese Windows may otherwise emit GBK to a pipe.
        if sys.stdout is not None and hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else format_report(result))


if __name__ == '__main__':
    main()
