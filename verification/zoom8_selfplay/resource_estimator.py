"""Read-only training memory planner. Does not load policies or run the trainer.

Array geometry follows pinned blueprint::Store and ResidentSnapshots. Thread,
history, I/O and allocator allowances are planning assumptions, not measured
upper bounds. The current production entry point remains single-threaded.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

GIB = 1024**3
MIB = 1024**2
REPO = Path(__file__).resolve().parents[2]
BUCKETS = REPO.parents[1] / 'data/eightzoom-real-v1-20261124/buckets-200'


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


def host_info(buckets=BUCKETS):
    import psutil
    cpus = psutil.cpu_count(logical=True) or 1
    try:
        cpus = min(cpus, len(psutil.Process().cpu_affinity()) or cpus)
    except (AttributeError, NotImplementedError, psutil.Error):
        pass
    try:
        size = sum((Path(buckets) / f'{street}.u16').stat().st_size
                   for street in ('flop', 'turn', 'river'))
    except OSError as exc:
        raise ValueError(f'无法读取真实桶表的文件大小：{exc}') from exc
    ram = psutil.virtual_memory()
    return HostInfo(cpus, ram.total, ram.available, size)


def estimate(config, host):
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
    index_slots = max(16, (config.slots // 2) * 10 // 7)
    components = {
        'index_bytes': index_slots * 16,
        'regret_bytes': config.slots * 4,
        'post_sums_bytes': config.slots * 8,
        'bucket_bytes': host.bucket_bytes,
        'worker_allowance_bytes': workers * config.per_thread_mib * MIB,
        'history_allowance_bytes': config.history_mib * MIB,
        'io_allowance_bytes': config.io_mib * MIB,
    }
    store = components['index_bytes'] + components['regret_bytes']
    arrays = store + components['post_sums_bytes'] + host.bucket_bytes
    subtotal = sum(components.values())
    peak = (subtotal * (100 + config.margin_percent) + 99) // 100
    total = peak * config.models
    # Existing admission check is a separate conservative preflight policy,
    # not an exact allocation total or a promise that all other checks pass.
    gate = store * 2 + 4 * GIB
    required_available = max(total, gate * config.models) + 4 * GIB
    admitted = (workers == 1 and config.models == 1
                and config.slots in (1 << 26, 1 << 27, 1 << 28, 1 << 29))
    return {
        'format': 'zoom8-readonly-resource-estimate-v1',
        'config': asdict(config), 'host': asdict(host),
        'resolved_threads_per_model': workers,
        'total_worker_threads': workers * config.models,
        'cpu_oversubscribed': workers * config.models > host.cpus,
        'components_per_model': components,
        'array_capacity_per_model_bytes': arrays,
        'subtotal_per_model_bytes': subtotal,
        'planning_peak_per_model_bytes': peak,
        'planning_peak_all_models_bytes': total,
        'native_preflight_per_model_bytes': gate,
        'required_available_with_floor_bytes': required_available,
        'available_ram_shortfall_bytes': max(0, required_available - host.available_bytes),
        'owned_process_budget_bytes': 14 * GIB,
        'owned_budget_exceeded': total > 14 * GIB,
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
            '0/-1 自动线程仅用于本估算器；正式训练入口仍固定 1 个工作线程。',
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
        f"  u64 平均策略累计：{gb(c['post_sums_bytes'])}",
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
        f"现有 14 GiB 进程预算：{'规划值超出' if r['owned_budget_exceeded'] else '规划值未超出'}",
        '现有训练入口线程／容量限制：' + ('符合（仍须其他检查）' if r['production_entry_compatible'] else '不符合，仅作方案估算'),
    ]
    if r['cpu_oversubscribed']:
        lines.append('提示：总线程数超过本机可用 CPU 数。')
    lines += ['', '以下结果只用于规划，不能保证实际峰值低于估算值。']
    lines += r['limitations']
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
            result = estimate(config, host_info(args.buckets))
        except ValueError as exc:
            parser.error(str(exc))
        # Child processes on Chinese Windows may otherwise emit GBK to a pipe.
        if sys.stdout is not None and hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else format_report(result))


if __name__ == '__main__':
    main()
