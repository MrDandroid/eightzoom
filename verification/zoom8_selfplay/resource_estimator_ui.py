"""Small native window around the read-only resource calculator."""
from dataclasses import fields
import json
import tkinter as tk
from tkinter import ttk

from .resource_estimator import Config, GIB, estimate, format_report, host_info


class EstimatorWindow:
    def __init__(self, root, config, buckets):
        self.root, self.buckets, self.report = root, buckets, None
        root.title('eightzoom · 训练资源估算')
        root.geometry('1050x790')
        root.minsize(850, 650)
        root.configure(background='#f3f5f8')
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font=('Microsoft YaHei UI', 10))
        style.configure('TFrame', background='#f3f5f8')
        style.configure('TLabel', background='#f3f5f8')
        style.configure('Title.TLabel', font=('Microsoft YaHei UI', 19, 'bold'))
        style.configure('Accent.TButton', foreground='white', background='#2456b8', padding=(16, 9))
        style.map('Accent.TButton', background=[('active', '#1e499e')])
        container = ttk.Frame(root, padding=24)
        container.pack(fill='both', expand=True)
        ttk.Label(container, text='训练前，先算清楚内存', style='Title.TLabel').pack(anchor='w')
        ttk.Label(container, text='只读估算工具 · 不启动训练 · 不修改模型或资源限制').pack(anchor='w', pady=(5, 14))
        self.host_label = ttk.Label(container, text='正在读取本机信息…')
        self.host_label.pack(anchor='w', pady=(0, 12))
        body = ttk.Frame(container)
        body.pack(fill='both', expand=True)
        left = ttk.Frame(body, padding=(0, 0, 24, 0))
        left.pack(side='left', fill='y')
        right = ttk.Frame(body)
        right.pack(side='left', fill='both', expand=True)
        self.variables = {field.name: tk.StringVar(root, str(getattr(config, field.name)))
                          for field in fields(Config)}
        rows = [('threads', '每个模型的线程数', '0 或 -1 = 本机可用最大值'),
                ('slots', '策略表容量（slots）', '同一模型各线程共享这张表'),
                ('models', '同时训练的独立模型数', '当前三个种子依次运行，填 1'),
                ('per_thread_mib', '每线程临时预留（MiB）', '规划假设，尚未实测多线程'),
                ('history_mib', '历史／快照预留（MiB）', '每模型；长训练可能超过此值'),
                ('io_mib', '保存恢复预留（MiB）', '每模型；不是额外复制整个策略表'),
                ('margin_percent', '额外安全余量（%）', '应用于上述容量与预留合计')]
        self.inputs = {}
        for row, (name, label, hint) in enumerate(rows):
            ttk.Label(left, text=label).grid(row=row*3, column=0, sticky='w')
            if name == 'slots':
                widget = ttk.Combobox(left, textvariable=self.variables[name], state='readonly',
                                      values=[str(1 << n) for n in range(26, 34)], width=25)
            else:
                widget = ttk.Entry(left, textvariable=self.variables[name], width=27)
            widget.grid(row=row*3+1, column=0, sticky='ew', pady=(3, 2))
            ttk.Label(left, text=hint, foreground='#596579', font=('Microsoft YaHei UI', 9)).grid(
                row=row*3+2, column=0, sticky='w', pady=(0, 9))
            self.inputs[name] = widget
        self.calculate_button = ttk.Button(left, text='计算内存', command=self.calculate, style='Accent.TButton')
        self.calculate_button.grid(row=22, column=0, sticky='ew', pady=(8, 7))
        self.copy_button = ttk.Button(right, text='复制完整结果', command=self.copy, state='disabled')
        self.copy_button.pack(anchor='e', pady=(0, 8))
        self.status = tk.StringVar(root, '选择参数后点击计算。')
        ttk.Label(right, textvariable=self.status, wraplength=620, foreground='#2456b8').pack(anchor='w', pady=(0, 8))
        box = ttk.Frame(right)
        box.pack(fill='both', expand=True)
        self.output = tk.Text(box, wrap='word', state='disabled', background='white', foreground='#17263e',
                              relief='flat', padx=16, pady=14, font=('Microsoft YaHei UI', 10), width=50)
        scrollbar = ttk.Scrollbar(box, command=self.output.yview)
        self.output.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.output.pack(fill='both', expand=True)
        root.bind('<Return>', lambda event: self.calculate())
        self.calculate()

    def calculate(self):
        try:
            config = Config(**{key: int(value.get().strip()) for key, value in self.variables.items()})
            host = host_info(self.buckets)
            result = estimate(config, host)
        except (ValueError, OSError) as exc:
            self.report = None
            self.copy_button.configure(state='disabled')
            self.status.set('参数或数据不完整，请修改后重新计算。')
            self._write(str(exc))
            return
        self.report = result
        self.host_label.configure(text=f'本机可用 CPU：{host.cpus}　总内存：{host.total_bytes/GIB:.2f} GiB　当前可用：{host.available_bytes/GIB:.2f} GiB')
        self.status.set(f"规划峰值合计 {result['planning_peak_all_models_bytes']/GIB:.2f} GiB · 含假设与余量，不是保证上限")
        self._write(format_report(result))
        self.copy_button.configure(state='normal')

    def _write(self, text):
        self.output.configure(state='normal')
        self.output.delete('1.0', 'end')
        self.output.insert('1.0', text)
        self.output.configure(state='disabled')

    def copy(self):
        if self.report is not None:
            self.root.clipboard_clear()
            self.root.clipboard_append(json.dumps(self.report, ensure_ascii=False, indent=2))
            self.status.set('已复制完整 JSON 结果；未启动训练。')


def run(config, buckets):
    root = tk.Tk()
    EstimatorWindow(root, config, buckets)
    root.mainloop()
