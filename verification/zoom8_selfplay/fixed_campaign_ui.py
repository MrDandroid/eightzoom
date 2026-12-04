"""Windows training console shared by the fixed and mixed-stack campaigns."""
import time
import tkinter as tk
from tkinter import ttk

import psutil


STATES = {
    'idle': '尚未开始', 'starting': '正在启动', 'training': '正在训练',
    'saving': '正在保存', 'stopped': '已停止', 'complete': '全部训练已完成',
    'error': '训练中断',
}
ACTIVE = {'starting', 'training', 'saving'}
GIB = 1024**3


def gib(value):
    return '未读取' if value is None else f'{value/GIB:,.2f} GiB'


class FixedCampaignPane(ttk.Frame):
    def __init__(self, parent, campaign, threads=0, *, title='固定 200BB 自我对弈训练',
                 start_block_reason=None, rake_text='抽水 5%，封顶 10BB'):
        super().__init__(parent,padding=24)
        self.campaign = campaign
        self.start_block_reason = start_block_reason
        self.last_status = {}
        self.threads = tk.StringVar(self,str(max(0,threads)))
        self.state_text = tk.StringVar(self)
        self.detail_text = tk.StringVar(self)
        self.target_text = tk.StringVar(self)
        self.seed_text = tk.StringVar(self)
        self.iterations_text = tk.StringVar(self)
        self.saved_text = tk.StringVar(self)
        self.speed_text = tk.StringVar(self)
        self.disk_text = tk.StringVar(self)
        self.memory_text = tk.StringVar(self)
        self.feedback = tk.StringVar(self)
        self.stop_requested = False
        self.start_pending_until = 0
        self.timer = None

        self.title_label = ttk.Label(self,text=title,style='Title.TLabel')
        self.title_label.pack(anchor='w')
        ttk.Label(self,text=f'8 人桌  ·  1/2/4 活 Straddle  ·  无 Ante  ·  {rake_text}').pack(anchor='w',pady=(2,16))
        self.target_label = ttk.Label(self,textvariable=self.target_text)
        self.target_label.pack(anchor='w')
        controls = ttk.Frame(self)
        controls.pack(anchor='w',pady=(10,18))
        ttk.Label(controls,text='CPU 线程数（0 表示全部）').pack(side='left')
        self.thread_entry = ttk.Entry(controls,textvariable=self.threads,width=6)
        self.thread_entry.pack(side='left',padx=(8,16))
        self.start_button = ttk.Button(controls,text='开始训练',command=self.start,style='Accent.TButton')
        self.start_button.pack(side='left',padx=(0,8))
        self.stop_button = ttk.Button(controls,text='保存并停止',command=self.stop)
        self.stop_button.pack(side='left')
        ttk.Label(self,textvariable=self.feedback,wraplength=880,foreground='#70420a').pack(anchor='w')
        ttk.Separator(self).pack(fill='x',pady=(4,18))
        ttk.Label(self,textvariable=self.state_text,style='Number.TLabel').pack(anchor='w')
        ttk.Label(self,textvariable=self.detail_text,wraplength=900).pack(anchor='w')
        ttk.Label(self,textvariable=self.seed_text).pack(anchor='w',pady=(8,3))
        ttk.Label(self,textvariable=self.iterations_text).pack(anchor='w')
        self.progress = ttk.Progressbar(self,maximum=100,mode='determinate')
        self.progress.pack(fill='x',pady=(8,10))
        ttk.Label(self,textvariable=self.saved_text).pack(anchor='w')
        ttk.Label(self,textvariable=self.speed_text).pack(anchor='w',pady=(4,12))
        ttk.Label(self,textvariable=self.disk_text).pack(anchor='w')
        ttk.Label(self,textvariable=self.memory_text).pack(anchor='w',pady=(4,0))
        ttk.Label(self,text='磁盘剩余 52 GiB 时请求存档并停止，50 GiB 为硬保护线。系统可用内存至少保留 4 GiB。',
                  wraplength=880).pack(anchor='w',pady=(4,0))
        self.refresh()
        if self.last_status.get('state') != 'idle' and self.last_status.get('threads'):
            self.threads.set(str(self.last_status['threads']))
        self.timer = self.after(1500,self._tick)

    def refresh(self):
        try:
            data = self.campaign.status()
            state = data['state']
            if state not in STATES:
                raise ValueError(f'无法识别训练状态 {state!r}')
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            self.last_status = {}
            self.state_text.set(f'无法读取任务状态 · {exc}')
            self.speed_text.set('训练速度  状态暂不可读')
            self.start_button.state(['disabled'])
            self.stop_button.state(['disabled'])
            return
        self.last_status = data
        active = bool(data.get('active') or state in ACTIVE)
        if not active:
            self.stop_requested = False
        if active or state == 'complete':
            self.start_pending_until = 0
        waiting = time.monotonic() < self.start_pending_until
        seed = data.get('seed')
        planned = data.get('planned') or 100_000_000
        current = data.get('iteration') or 0
        done = data.get('completed_seeds') or 0
        seeds = data.get('seeds') or (11,22,33)
        target = '1 亿' if planned == 100_000_000 else f'{planned:,}'
        pct = min(100,100*current/planned)
        speed = data.get('speed')
        threads = data.get('threads')
        message = data.get('message')
        self.state_text.set('正在提交启动请求' if waiting else STATES[state])
        self.detail_text.set(str(message or ''))
        self.target_text.set(f'依次训练种子 {"、".join(map(str,seeds))}，每个种子 {target} 次迭代。')
        self.seed_text.set(f'当前种子 {seed if seed is not None else "—"}    ·    已完成 {done} / {len(seeds)} 个种子')
        self.iterations_text.set(f'本种子迭代  {current:,} / {planned:,}  （{pct:.2f}%）')
        self.progress.configure(value=pct)
        self.saved_text.set(f"最近完整存档  {(data.get('saved_iteration') or 0):,} 次")
        if state == 'saving':
            speed_text = '正在保存'
        elif state != 'training' or not active:
            speed_text = '—'
        elif data.get('progress_wait_seconds') is not None:
            speed_text = f"等待进度更新（已 {data['progress_wait_seconds']} 秒）"
        else:
            speed_text = '等待实测' if speed is None else f'{speed:,.1f} 次/秒（近期平均）'
        self.speed_text.set(f'训练速度  {speed_text}    ·    本任务线程  {threads or "—"}')
        self.disk_text.set(f"本任务已占磁盘  {gib(data.get('disk_bytes'))}    ·    磁盘可用  {gib(data.get('disk_free_bytes'))}")
        self.memory_text.set(f'系统可用内存  {gib(psutil.virtual_memory().available)}')
        can_start = not active and state in ('idle','stopped','error') and not waiting
        label = '继续训练' if state in ('stopped','error') or data.get('saved_iteration') else '开始训练'
        self.start_button.configure(text='训练已完成' if state=='complete' else label)
        self.start_button.state(['!disabled'] if can_start else ['disabled'])
        self.thread_entry.state(['!disabled'] if can_start else ['disabled'])
        self.stop_button.state(['!disabled'] if active and not self.stop_requested else ['disabled'])

    def _tick(self):
        self.timer = None
        self.refresh()
        self.timer = self.after(1500,self._tick)

    def destroy(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
        super().destroy()

    def start(self):
        if self.start_button.instate(['disabled']):
            return
        try:
            threads = int(self.threads.get().strip())
            if threads < -1:
                raise ValueError('线程数请填写 0 或正整数。')
            if self.start_block_reason:
                reason = self.start_block_reason(self)
                if reason:
                    self.feedback.set(reason)
                    return
            self.campaign.launch(threads=max(0,threads))
        except (ValueError, RuntimeError, OSError) as exc:
            self.feedback.set(f'启动失败 · {exc}')
            return
        self.feedback.set('')
        self.start_pending_until = time.monotonic()+3
        self.refresh()

    def stop(self):
        if self.stop_button.instate(['disabled']):
            return
        try:
            self.campaign.request_stop()
        except (ValueError, RuntimeError, OSError) as exc:
            self.feedback.set(f'停止请求失败 · {exc}')
            return
        self.stop_requested = True
        self.feedback.set('已请求保存并停止。请以最近完整存档的迭代数为准。')
        self.refresh()


class TrainingConsole:
    def __init__(self,root,config,buckets,memory_gib=None,*,campaign=None,
                 mixed_campaign=None,mixed_only=False):
        from .resource_estimator_ui import EstimatorWindow, configure_window
        configure_window(root)
        self.pages = ttk.Notebook(root)
        self.pages.pack(fill='both',expand=True,padx=10,pady=10)
        self.campaign_panes = []
        self.mixed = self.fixed = self.legacy_tab = None
        self.legacy = None
        if mixed_campaign is not None:
            name = '混合 50–300BB 训练'
            self.mixed = FixedCampaignPane(self.pages,mixed_campaign,config.threads,
                                            title='50–300BB 混合筹码自我对弈训练 · V3',
                                            start_block_reason=self._other_job)
            self.pages.add(self.mixed,text=name)
            self.campaign_panes.append((name,self.mixed))
        if mixed_only:
            if self.mixed is None:
                raise ValueError('需要提供 V3 混合筹码训练任务')
            return
        from .live_training import active_run
        if campaign is None:
            from . import fixed_campaign as campaign
        self.fixed = FixedCampaignPane(self.pages,campaign,config.threads,start_block_reason=self._other_job)
        self.campaign_panes.append(('固定 200BB 训练',self.fixed))
        self.pages.add(self.fixed,text='固定 200BB 训练')
        self.legacy_tab = ttk.Frame(self.pages)
        self.pages.add(self.legacy_tab,text='旧版持续训练')

        def setup_legacy(event=None):
            if self.legacy is None and self.pages.select()==str(self.legacy_tab):
                self.legacy = EstimatorWindow(root,config,buckets,memory_gib,parent=self.legacy_tab,
                                              launch_allowed=self.legacy_start_allowed)

        self.pages.bind('<<NotebookTabChanged>>',setup_legacy)
        for _,pane in self.campaign_panes:
            status = pane.last_status
            if status.get('active') or status.get('state') in ACTIVE:
                self.pages.select(pane)
                return
        if active_run():
            self.pages.select(self.legacy_tab)
            setup_legacy()

    def _other_job(self, starting):
        for name,pane in self.campaign_panes:
            if pane is starting:
                continue
            pane.refresh()
            status = pane.last_status
            if not status:
                return f'无法核对{name}的状态，请先查看该页。'
            if status.get('active') or status.get('state') in ACTIVE or time.monotonic() < pane.start_pending_until:
                return f'请先在“{name}”页保存并停止当前任务。'
        if starting is not None and self.legacy_tab is not None:
            from .live_training import active_run
            if active_run():
                return '请先在“旧版持续训练”页保存并停止当前任务。'
        return ''

    def legacy_start_allowed(self):
        reason = self._other_job(None)
        if reason and self.legacy is not None:
            self.legacy.status.set(reason)
        return not reason
