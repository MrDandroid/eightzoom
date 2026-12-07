"""Native resource planner with plain-language defaults and optional details."""
from dataclasses import fields
import tkinter as tk
from tkinter import ttk

from .resource_estimator import (Config, GIB, estimate, format_report,
                                 historical_peak_range, host_info, plain_summary)

LABELS = dict(threads='线程数', slots='策略存储容量', models='同时训练任务数',
              per_thread_mib='每线程临时预留', history_mib='历史记录预留',
              io_mib='保存恢复预留', margin_percent='安全余量')


def configure_window(root):
    root.title('eightzoom · 训练控制台')
    root.geometry('1210x840')
    root.minsize(1040, 740)
    root.configure(background='#f3f5f8')
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', font=('Microsoft YaHei UI', 10))
    style.configure('TFrame', background='#f3f5f8')
    style.configure('TLabel', background='#f3f5f8')
    style.configure('Title.TLabel', font=('Microsoft YaHei UI', 20, 'bold'))
    style.configure('Number.TLabel', font=('Microsoft YaHei UI', 24, 'bold'), foreground='#2456b8')
    style.configure('Accent.TButton', foreground='white', background='#2456b8', padding=(14, 10))
    style.map('Accent.TButton', background=[('active', '#1e499e')])


class EstimatorWindow:
    def __init__(self, root, config, buckets, memory_gib=None, *, parent=None, launch_allowed=None):
        self.root, self.buckets, self.report = root, buckets, None
        self.launch_allowed = launch_allowed
        self.advanced_window = None
        self.historical = historical_peak_range()
        from .live_training import CONTROL, DEFAULT_CHECKPOINT_MINUTES, read
        try:
            settings = read(CONTROL/'settings.json')
        except (OSError, ValueError):
            settings = {}
        if memory_gib is None:
            memory_gib = settings.get('memory_gib', 0)
        self.memory_gib = tk.StringVar(root, str(memory_gib))
        minutes = settings.get('checkpoint_minutes')
        if type(minutes) is not int or minutes < 1:
            minutes = DEFAULT_CHECKPOINT_MINUTES
        self.checkpoint_minutes = tk.StringVar(root, str(minutes))
        self.checkpoint_on_postflop_average = tk.BooleanVar(root, settings.get('checkpoint_on_postflop_average') is True)
        self.progress_panel = None
        self.variables = {f.name: tk.StringVar(root, str(getattr(config, f.name))) for f in fields(Config)}
        if parent is None:
            configure_window(root)
        container = ttk.Frame(parent or root, padding=24)
        container.pack(fill='both', expand=True)
        ttk.Label(container, text='旧版持续训练', style='Title.TLabel').pack(anchor='w')
        ttk.Label(container, text='接着最近检查点持续续训；保留原模型，不设总时间或迭代上限。').pack(anchor='w', pady=(6, 12))
        self.host_label = ttk.Label(container, text='正在读取本机信息…')
        self.host_label.pack(anchor='w', pady=(0, 18))
        body = ttk.Frame(container)
        body.pack(fill='both', expand=True)
        left = ttk.Frame(body, padding=(0, 0, 24, 0))
        left.pack(side='left', fill='y')
        self.notebook = ttk.Notebook(body)
        self.notebook.pack(side='left', fill='both', expand=True)
        right = ttk.Frame(self.notebook, padding=14)
        self.progress_tab = ttk.Frame(self.notebook)
        self.notebook.add(right, text='资源估算')
        self.notebook.add(self.progress_tab, text='实际训练进度')
        ttk.Label(self.progress_tab, text='尚未启动。点击左侧“估算并开始训练”，进度会显示在这里。', padding=20).pack(anchor='w')
        ttk.Label(left, text='1. 使用多少 CPU？').pack(anchor='w')
        self.cpu_choice = ttk.Combobox(left, state='readonly', width=32)
        self.cpu_choice.pack(fill='x', pady=(6, 4))
        self.cpu_choice.bind('<<ComboboxSelected>>', self._choose_cpu)
        ttk.Label(left, text='估算和训练使用相同线程数。', foreground='#596579').pack(anchor='w', pady=(0, 12))
        ttk.Label(left, text='2. 持续训练保护线').pack(anchor='w')
        ttk.Label(left, text='系统可用内存保留 4GiB\n磁盘剩余空间保留 50GiB', foreground='#596579').pack(anchor='w', pady=(6, 12))
        ttk.Label(left, text='3. 同时训练几个任务？').pack(anchor='w')
        self.model_choice = ttk.Combobox(left, state='readonly', width=32)
        self.model_choice.pack(fill='x', pady=(6, 4))
        self.model_choice.bind('<<ComboboxSelected>>', self._choose_models)
        ttk.Label(left, text='每个并行任务占用一份内存。', foreground='#596579').pack(anchor='w', pady=(0, 12))
        ttk.Label(left, text='自动存档间隔（分钟）').pack(anchor='w')
        self.checkpoint_entry = ttk.Entry(left, textvariable=self.checkpoint_minutes)
        self.checkpoint_entry.pack(fill='x', pady=(6, 4))
        self.fold_checkpoint_button = ttk.Checkbutton(left, text='翻后平均策略更新时也存档（Sharingan）',
                                                      variable=self.checkpoint_on_postflop_average)
        self.fold_checkpoint_button.pack(anchor='w')
        ttk.Label(left, text='自动保留最近两代，可在进度页另存里程碑。', foreground='#596579').pack(anchor='w', pady=(0, 4))
        self.calculate_button = ttk.Button(left, text='仅估算（不启动）', command=self.calculate)
        self.calculate_button.pack(fill='x', pady=(8, 8))
        self.start_button = ttk.Button(left, text='开始 / 继续旧版持续训练', command=self.start_training, style='Accent.TButton')
        self.start_button.pack(fill='x', pady=(0, 8))
        ttk.Button(left, text='高级设置（通常不用改）', command=self.show_advanced).pack(fill='x')
        self.copy_button = ttk.Button(left, text='复制中文结果', command=self.copy, state='disabled')
        self.copy_button.pack(fill='x', pady=(8, 0))
        self.status = tk.StringVar(root, '预算估算，尚未实测。')
        ttk.Label(right, textvariable=self.status, wraplength=650, foreground='#2456b8').pack(anchor='w')
        self.peak_label = ttk.Label(right, text='—', style='Number.TLabel')
        self.peak_label.pack(anchor='w', pady=(5, 2))
        ttk.Label(right, text='建议为这套训练设置预留的内存，包含安全余量。').pack(anchor='w', pady=(0, 10))
        self.summary_label = ttk.Label(right, text='', wraplength=650)
        self.summary_label.pack(anchor='w', pady=(0, 12))
        box = ttk.Frame(right)
        box.pack(fill='both', expand=True)
        self.output = tk.Text(box, wrap='word', state='disabled', background='white', foreground='#17263e',
                              relief='flat', padx=15, pady=12, font=('Microsoft YaHei UI', 10), width=54, height=12)
        scrollbar = ttk.Scrollbar(box, command=self.output.yview)
        self.output.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.output.pack(fill='both', expand=True)
        ttk.Button(right, text='查看技术明细', command=self.show_details).pack(anchor='e', pady=(8, 0))
        if parent is None:
            root.bind('<Return>', lambda event: self.calculate())
        self.calculate()
        self._attach_latest()

    def _sync_choices(self, host):
        self.cpu_options = {'全部可用 CPU（%s 线程）' % host.cpus: 0,
                            '一半线程（%s 线程）' % max(1, host.cpus//2): max(1, host.cpus//2),
                            '当前训练方式（1 线程）': 1}
        self.model_options = {'依次训练（每次 1 个，当前方式）': 1, '同时训练 2 个任务': 2, '同时训练 3 个任务': 3}
        for key, widget, options in [('threads', self.cpu_choice, self.cpu_options),
                                     ('models', self.model_choice, self.model_options)]:
            value = int(self.variables[key].get())
            if key == 'threads' and value == -1:
                value = 0
            choice = next((name for name, number in options.items() if number == value), None)
            if key == 'threads' and value == 1:
                choice = '当前训练方式（1 线程）'
            if choice is None:
                choice = '自定义设置（见高级设置）'
                options[choice] = value
            widget.configure(values=list(options))
            widget.set(choice)

    def _choose_cpu(self, event=None):
        self.variables['threads'].set(str(self.cpu_options[self.cpu_choice.get()]))
        self._changed()

    def _choose_models(self, event=None):
        self.variables['models'].set(str(self.model_options[self.model_choice.get()]))
        self._changed()

    def _changed(self):
        self.report = None
        self.copy_button.configure(state='disabled')
        self.peak_label.configure(text='待估算')
        self.summary_label.configure(text='当前设置的结果尚未计算。')
        self.status.set('设置已变更，点击“估算内存”刷新结果。')
        self._write('点击左侧“估算内存”，查看当前设置的中文说明。')

    def calculate(self):
        try:
            numbers = {}
            for key, value in self.variables.items():
                try:
                    numbers[key] = int(value.get().strip())
                except ValueError:
                    raise ValueError(f'{LABELS[key]}请填写整数。') from None
            config = Config(**numbers)
            host = host_info(self.buckets)
            self._sync_choices(host)
            from .live_training import continuous_budget, active_run, read
            running = active_run()
            disk_averages = True
            if running:
                # Owned RAM is already subtracted from MemAvailable. Reopening
                # the console must not charge that memory a second time.
                status=read(running/'status.json')
                limit=status.get('allocation_budget_bytes',status['rss_limit_bytes'])
                disk_averages = status.get('postflop_horizon') is not None
            else:
                limit = continuous_budget(host.available_bytes)
            result = estimate(config, host, rss_limit_bytes=limit, disk_averages=disk_averages)
            result['continuous']=True
            if config.models == 1 and config.slots == 1 << 29:
                from .live_training import read, source_manifest
                from .capacity import plan_from_manifest
                result['live_capacity_plan'] = plan_from_manifest(
                    read(source_manifest()), result['resolved_threads_per_model'], limit, host.bucket_bytes,
                    protection_only=True, disk_averages=disk_averages)
        except (ValueError, OSError) as exc:
            self.report = None
            self.copy_button.configure(state='disabled')
            self.status.set('参数需要修改，尚未生成预算估算。')
            self.peak_label.configure(text='—')
            self.summary_label.configure(text='请检查高级设置，修正后重新估算。')
            message = str(exc)
            for key, label in LABELS.items():
                message = message.replace(key, label)
            self._write(message)
            return
        self.report = result
        self._sync_choices(host)
        self.host_label.configure(text=f'最近估算时：{host.cpus} 个可用 CPU 线程 · 总内存 {host.total_bytes/GIB:.1f} G · 可用内存 {host.available_bytes/GIB:.1f} G')
        self.status.set('预算估算 · 不是已经消耗的内存')
        preview = result.get('live_capacity_plan')
        shown = preview['planned_bytes'] if preview else result['planning_peak_all_models_bytes']
        self.peak_label.configure(text=f"约 {shown/GIB:.1f} G")
        if not result['production_entry_compatible']:
            conclusion = '所选组合目前只能先估算，当前训练入口还不能直接采用。'
        elif preview:
            conclusion = '已按最近检查点和当前可用内存规划容量；持续训练只受4GiB/50GiB保护线监测。'
        elif result['owned_budget_exceeded']:
            conclusion = f'保守估算超过所选 {limit/GIB:.1f} G 上限；训练时会继续监测实际用量。'
        elif result['available_ram_shortfall_bytes']:
            conclusion = '按保守预算，需先腾出更多可用内存。'
        else:
            conclusion = '按本次预算，内存余量够用；实际启动仍需检查。'
        self.summary_label.configure(text=conclusion)
        self._write(plain_summary(result, self.historical))
        self.copy_button.configure(state='normal')

    def _write(self, text):
        self.output.configure(state='normal')
        self.output.delete('1.0', 'end')
        self.output.insert('1.0', text)
        self.output.configure(state='disabled')

    def start_training(self):
        from .live_training import start_background, active_run
        if self.launch_allowed is not None and not self.launch_allowed():
            return
        if not active_run():
            self.calculate()
            if self.report is None:
                return
        try:
            if int(self.variables['models'].get()) != 1:
                raise ValueError('正式训练目前一次运行一个任务，请选择“依次训练”。')
            value = self.checkpoint_minutes.get().strip()
            interval = int(value) if value.isdecimal() else 0
            if interval < 1:
                raise ValueError('自动存档间隔请填写正整数，单位为分钟。')
            run = start_background(int(self.variables['threads'].get()), continuous=True,
                                   checkpoint_minutes=interval,
                                   checkpoint_on_postflop_average=self.checkpoint_on_postflop_average.get())
        except (OSError, ValueError, RuntimeError) as exc:
            self.status.set('训练未启动：'+str(exc))
            return
        self.status.set('已按所选线程请求续训；实际线程数由训练进程确认并显示。')
        self._attach_progress(run)
        self.notebook.select(self.progress_tab)

    def _attach_progress(self, run):
        from .training_progress import TrainingProgressPanel
        for child in self.progress_tab.winfo_children():
            child.destroy()
        self.progress_panel = TrainingProgressPanel(self.progress_tab, run)

    def _attach_latest(self):
        from pathlib import Path
        from .live_training import CURRENT, read, active_run
        try:
            run = Path(read(CURRENT)['root'])
            read(run/'status.json')
            self._attach_progress(run)
            if active_run():
                self.notebook.select(self.progress_tab)
        except (OSError, ValueError, KeyError):
            pass

    def copy(self):
        if self.report is not None:
            self.root.clipboard_clear()
            self.root.clipboard_append(plain_summary(self.report, self.historical))
            self.status.set('已复制中文说明；未启动训练。')

    def show_advanced(self):
        if self.advanced_window is not None and self.advanced_window.winfo_exists():
            self.advanced_window.lift()
            return
        window = self.advanced_window = tk.Toplevel(self.root)
        window.title('高级设置 · 只影响估算')
        panel = ttk.Frame(window, padding=20)
        panel.pack(fill='both', expand=True)
        ttk.Label(panel, text='这些是预算假设。修改不会改变正式训练配置。').grid(row=0, column=0, columnspan=2, pady=(0, 12))
        local = {}
        original_values = {key: value.get() for key, value in self.variables.items()}
        for row, (key, original) in enumerate(self.variables.items(), 1):
            local[key] = tk.StringVar(window, original.get())
            unit = '（MiB）' if key.endswith('_mib') else '（%）' if key == 'margin_percent' else ''
            ttk.Label(panel, text=LABELS[key]+unit).grid(row=row, column=0, sticky='w', pady=5)
            ttk.Entry(panel, textvariable=local[key], width=25,
                      state='readonly' if key == 'slots' else 'normal').grid(row=row, column=1, pady=5)

        def apply():
            for key, value in local.items():
                # Preserve newer main-screen choices when this nonmodal dialog
                # has not edited the corresponding field.
                if value.get() != original_values[key]:
                    self.variables[key].set(value.get())
            self.calculate()
            if self.report is not None:
                window.destroy()
        ttk.Button(panel, text='应用并重新估算', command=apply, style='Accent.TButton').grid(row=9, column=0, columnspan=2, sticky='ew', pady=(12, 0))

    def show_details(self):
        if self.report is None:
            return
        window = tk.Toplevel(self.root)
        window.title('计算细节 · 技术参考')
        window.geometry('850x660')
        text = tk.Text(window, wrap='word', padx=15, pady=15, font=('Microsoft YaHei UI', 10))
        bar = ttk.Scrollbar(window, command=text.yview)
        text.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y')
        text.pack(fill='both', expand=True)
        text.insert('1.0', format_report(self.report))
        text.configure(state='disabled')


def run(config, buckets, memory_gib=None):
    import os
    from . import mixed_campaign
    from .fixed_campaign_ui import TrainingConsole
    root = tk.Tk()
    TrainingConsole(root, config, buckets, memory_gib, mixed_campaign=mixed_campaign,
                    mixed_only=os.environ.get('EIGHTZOOM_MIXED_ONLY') == '1')
    root.mainloop()
