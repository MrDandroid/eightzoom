"""Visible status for actual native self-play, separate from formula estimates."""
import math
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from . import live_training as live
from .resource_estimator import GIB

STAGES = dict(starting='正在启动真实训练', verifying_inputs='正在核验原模型和桶表',
              initializing_capture_cache='正在建立可复用快照索引',
              loading_buckets='正在加载真实桶表', loading_checkpoint='正在加载训练检查点',
              restoring_average='正在恢复平均策略累计', restoring_history='正在恢复历史策略快照',
              training='正在进行自我对弈', saving_checkpoint='正在保存可恢复检查点',
              exporting_average='正在导出平均策略', saved='已完成保存',
              resource_stop='资源保护停止', native_error='训练程序报错', controller_error='监控程序报错',
              development_evaluation='正在进行独立牌序开发评估',final_evaluation='正在进行冻结盲测',
              campaign_complete='三种子训练与评估任务已结束')
REASONS = dict(user_stop='按你的要求停止', capacity_save_watermark='当前策略表接近容量上限，已先保存',
               index_save_watermark='索引接近容量上限，已先保存',
               capacity_memory_budget='当前内存预算不足以继续无损扩容，学习进度已保留',
               memory_save_watermark='接近内存保护线，已请求保存',
               available_ram_save_watermark='系统可用内存接近保护线，已请求保存',
               owned_rss_above_memory_limit='触及本轮设置的内存保护线',
               owned_rss_above14GiB='触及14GiB进程内存保护线', available_ram_below4GiB='系统可用内存不足4GiB',
               disk_below80GiB='磁盘剩余空间不足80GiB', target_reached='达到本次迭代上限')
REASONS.update(disk_below50GiB='磁盘剩余空间触及50GiB保护线',
               resident_ack_timeout='检查点已保存，等待控制器确认超时',
               memory_restore_protection='按系统4GiB可用内存保护，下一段无法安全恢复和扩容；最近完整进度已保留',
               disk_checkpoint_reserve50GiB='下一份检查点可能挤占50GiB磁盘安全余量，已保留最近完整进度')


def progress_text(s):
    iteration = s.get('iteration', 0)
    initial = s.get('initial_iteration', 0)
    lines = [f"累计完成迭代：{iteration:,}", f"本次新增迭代：{iteration-initial:,}",
             f"已持久保存至：{s.get('last_saved_iteration', initial):,}",
             f"请求线程：{s.get('requested_workers', s.get('workers', 1))}　实际训练线程：{s.get('workers') or '等待进程确认'}",
             f"训练种子：{s.get('seed', 11)}",
             '规则：八人200BB · 1/2/4活Straddle · 抽水5%封顶10BB', '']
    speed = s.get('iterations_per_second')
    if 'postflop_count' in s:
        next_fold = s.get('next_postflop_boundary')
        line = f"翻后策略已累计 {s['postflop_count']:,} 次（磁盘分块，{s['postflop_sum_bits']} 位）"
        if next_fold is not None:
            line += f"，下次累计在第 {next_fold:,} 次迭代。"
        lines.append(line)
    if s.get('continuous'):
        lines.insert(0,'持续训练：无总时间或迭代上限；触及保护线或手动停止时结束。')
        lines.insert(1,'保护线：系统可用内存保留4GiB；磁盘保留50GiB。')
        if s.get('checkpoint_minutes'):
            on_average = s.get('checkpoint_on_postflop_average', False)
            policy = (f"翻后平均策略更新时存档，最长训练间隔 {s['checkpoint_minutes']} 分钟"
                      if on_average else f"自动存档间隔：{s['checkpoint_minutes']} 分钟")
            lines.insert(2, policy)
            deadline = s.get('next_autosave_time')
            if s.get('state') == 'training' and deadline and not s.get('stop_requested'):
                remaining = math.ceil(deadline - time.time())
                if remaining > 0:
                    minutes, seconds = divmod(remaining, 60)
                    countdown = '距定时存档' if on_average else '距下次自动存档'
                    lines.insert(3, f'{countdown}：约 {minutes} 分 {seconds:02d} 秒')
                else:
                    lines.insert(3, '已到自动存档时间，等待当前训练批次完成。')
        elif s.get('next_autosave_boundary') and s.get('state') in live.ACTIVE:
            lines.insert(2,f"下一自动保存点：{s['next_autosave_boundary']:,}（保存后自动续训）")
    elif s.get('target_iteration',100000000)<100000000:
        lines.insert(0,f"本段目标：{s['target_iteration']:,} 次迭代")
    if s.get('campaign'):
        lines.insert(0,'三种子固定预算续训；各种子独立计数，最终目标各140万次。')
        if s.get('campaign_phase'):lines.insert(0,s['campaign_phase'])
    lines.append(f'最近一批速度：{speed:.1f} 次迭代/秒' if speed else '迭代速度：进入训练后显示实测值')
    if 'infosets' in s:
        lines.append(f"策略记录数：{s['infosets']:,}")
    if s.get('capacity_plan'):
        plan = s['capacity_plan']
        lines += [f"自动策略存储：{s.get('used_slots',plan.get('source_used_slots',0)):,} / {plan['allocation_slots']:,} 个存储单元",
                  f"自动索引：{plan['index_capacity']:,} 个位置",
                  f"本段容量规划：{plan['planned_bytes']/GIB:.2f} GiB（含预留，不是实测用量）",
                  '接近容量时先保存，再在内存预算内自动调整；不丢弃已有策略。']
    if s.get('capacity_message'):
        lines.append(s['capacity_message'])
    if s.get('history_storage')=='zoom8-segmented-temporal-f32-v1':
        lines += [f"历史策略：磁盘分段，当前段最多 {s['history_window_frames']} 个快照",
                  f"历史查询缓存上限：{s['history_cache_limit_bytes']/1024**2:.0f} MiB（当前段和模型内存另计）"]
    if 'rss_bytes' in s:
        lines += [f"训练及监控进程内存：{s['rss_bytes']/GIB:.2f} GiB",
                  f"已观察内存峰值：{s.get('rss_peak_bytes', 0)/GIB:.2f} GiB",
                  f"系统当前可用内存：{s['available_ram_bytes']/GIB:.2f} GiB",
                  f"磁盘剩余空间：{s['disk_free_bytes']/GIB:.1f} GiB"]
        if not s.get('protection_only'):
            lines.append(f"本轮内存上限：{s.get('rss_limit_bytes',14*GIB)/GIB:.2f} GiB（启动时确定）")
    if 'cpu_seconds_this_session' in s:
        lines.append(f"本段已消耗 CPU 时间：{s['cpu_seconds_this_session']:.1f} 秒")
    if 'cpu_cores_sampled' in s:
        lines.append(f"最近采样 CPU 使用：约 {s['cpu_cores_sampled']:.1f} 个逻辑核")
    if s.get('started'):
        end = time.time() if s.get('state') in live.ACTIVE else s.get('updated', time.time())
        lines.append(f"本次已运行：{max(0, end-s['started'])/60:.1f} 分钟")
    if s.get('stop_requested') and s.get('state') in live.ACTIVE:
        lines += ['', '正在等待训练程序保存后停止；尚未显示停止完成。']
    if s.get('stop_reason'):
        lines += ['', '停止原因：'+REASONS.get(s['stop_reason'], s['stop_reason'])]
    lines += ['', '累计迭代包括尚未保存的更新；“已持久保存至”才是可恢复进度。',
              '迭代次数不是完整牌局数量，也不代表牌力已经提升。',
              '关闭此窗口不会停止训练；使用“保存后停止”按钮结束任务。']
    if s.get('last_saved_manifest'):
        lines += ['', '最近保存：'+s['last_saved_manifest']]
    return '\n'.join(lines)


class TrainingProgressPanel:
    def __init__(self, parent, root):
        self.root = Path(root)
        self.frame = panel = ttk.Frame(parent, padding=18)
        panel.pack(fill='both', expand=True)
        self.title = ttk.Label(panel, text='正在连接真实训练进程…', font=('Microsoft YaHei UI', 18, 'bold'))
        self.title.pack(anchor='w')
        ttk.Label(panel, text='按所选线程续训 · 保留原模型 · 下方数据来自实际训练日志').pack(anchor='w', pady=(8, 12))
        self.bar = ttk.Progressbar(panel, mode='indeterminate')
        self.bar.pack(fill='x', pady=(0, 12))
        self.bar.start(20)
        box = ttk.Frame(panel)
        box.pack(fill='both', expand=True)
        self.output = tk.Text(box, wrap='word', font=('Microsoft YaHei UI', 11), relief='flat', padx=15, pady=12, height=12)
        scrollbar = ttk.Scrollbar(box, command=self.output.yview)
        self.output.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.output.pack(fill='both', expand=True)
        self.stop = ttk.Button(panel, text='保存后停止', command=self.request_stop)
        self.stop.pack(anchor='e', pady=(12, 0))
        self.pin = ttk.Button(panel, text='保留最近存档为里程碑', command=self.pin_saved)
        self.pin.pack(anchor='e')
        self.timer = self.frame.after(0, self.refresh)
        self.frame.bind('<Destroy>', self._destroyed)

    def _destroyed(self, event):
        if event.widget is self.frame and self.timer is not None:
            try:
                self.frame.after_cancel(self.timer)
            except tk.TclError:
                pass
            self.timer = None

    def request_stop(self):
        live.request_stop(self.root)
        self.stop.configure(state='disabled', text='已请求保存，请等待…')

    def pin_saved(self):
        try:
            path = live.read(self.root/'status.json')['last_saved_manifest']
            number = live.pin_saved_checkpoint(path)
            self.pin.configure(text=f'已保留 {number:,} 次迭代存档')
        except (KeyError, OSError, ValueError) as exc:
            from tkinter import messagebox
            messagebox.showerror('无法保留存档', str(exc), parent=self.frame)

    def refresh(self):
        if not self.frame.winfo_exists():
            return
        try:
            current=live.active_run()
            if current is not None and current!=self.root:
                self.root=current
                self.stop.configure(state='normal',text='保存后停止')
                self.bar.start(20)
            s = live.read(self.root/'status.json')
            self.title.configure(text=STAGES.get(s.get('stage'), s.get('stage', '等待进度')))
            self.output.configure(state='normal')
            self.output.delete('1.0', 'end')
            self.output.insert('1.0', progress_text(s))
            self.output.configure(state='disabled')
            if s['state'] not in live.ACTIVE:
                self.bar.stop()
                self.stop.configure(state='disabled', text='任务已结束')
            elif not s.get('stop_requested'):
                self.stop.configure(state='normal',text='保存后停止')
        except (OSError, ValueError) as exc:
            self.title.configure(text='等待状态更新：'+str(exc))
        self.timer = self.frame.after(2000, self.refresh)


class TrainingProgressWindow:
    """Compatibility wrapper; the main application embeds TrainingProgressPanel."""
    def __init__(self, parent, root, standalone=False):
        self.window = parent if standalone else tk.Toplevel(parent)
        self.window.title('eightzoom · 正式自我对弈训练进度')
        self.window.geometry('900x700')
        self.panel = TrainingProgressPanel(self.window, root)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=None)
    args = parser.parse_args()
    from .resource_estimator import Config, BUCKETS
    from .resource_estimator_ui import run
    run(Config(threads=0 if args.threads is None else args.threads), BUCKETS)


if __name__ == '__main__':
    main()
