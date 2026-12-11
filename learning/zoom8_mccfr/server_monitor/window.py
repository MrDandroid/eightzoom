"""Read-only native dashboard for snapshots collected by the SSH worker."""
from datetime import datetime, timedelta, timezone
import math
from queue import Empty
import time
import tkinter as tk
from tkinter import ttk


TITLE = "V7 服务器训练监控"
DASH = "—"
BEIJING = timezone(timedelta(hours=8))
PHASES = {
    "starting": "正在启动", "restoring": "正在恢复检查点", "training": "训练中",
    "saving": "正在保存检查点", "stopped": "已停止", "unknown": "阶段未知",
}
PAGE, WHITE = "#f3f5f8", "#ffffff"
INK, MUTED, BORDER, BLUE = "#172a42", "#53657b", "#d3dce7", "#2456b8"
CONNECTION = {
    "waiting": ("等候连接", "#e4eaf2", "#43566d"),
    "live": ("实时连接", "#e0f2e9", "#126342"),
    "stale": ("数据已过期", "#fff0d4", "#80530a"),
    "offline": ("连接中断", "#fae5e1", "#973f36"),
}


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return value
    return None


def _count(value):
    return DASH if value is None else f"{int(value):,}"


def _bytes(value):
    if value is None:
        return DASH
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if value < 1024 or unit == "PiB":
            return f"{value:,.2f}".rstrip("0").rstrip(".") + f" {unit}"
        value /= 1024


def _duration(seconds):
    if seconds is None:
        return DASH
    days, rem = divmod(int(seconds), 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    clock = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{days} 天 {clock}" if days else clock


def display_values(sample):
    def number(key):
        return _number(sample.get(key))

    def percent(key):
        value = number(key)
        return DASH if value is None else f"{value:.1f}%"

    phase = sample.get("phase")
    iteration, target = number("iteration"), number("target")
    progress = 100 * iteration / target if iteration is not None and target else None
    speed, workers, maximum = number("ips"), number("workers"), number("max_workers")
    worker_label = _count(workers)
    if maximum is not None:
        worker_label += f" / {_count(maximum)}"
    checkpoint = number("checkpoint_iteration")
    growth_iteration = number("growth_iteration")
    growth_seconds = number("growth_seconds")
    growth_label = ""
    if growth_iteration is not None and growth_seconds is not None:
        growth_label = f"最近观测到的扩容　{_count(growth_iteration)} 次时 · {growth_seconds:.3f} 秒"
        if number("growth_generations"):
            growth_label += f" · 新增 {_count(number('growth_generations'))} 段"
    restore, total = number("restore_bytes"), number("restore_total_bytes")
    restore_label = ""
    if phase == "restoring" and restore is not None:
        restore_label = "当前文件已读 " + _bytes(restore)
        if total:
            restore_label += f" / {_bytes(total)}（{100 * restore / total:.1f}%）"
    stamp = number("sampled_at")
    try:
        updated = datetime.fromtimestamp(stamp, BEIJING).strftime("%Y-%m-%d %H:%M:%S") if stamp is not None else DASH
    except (ValueError, OverflowError, OSError):
        updated = DASH
    return {
        "phase": PHASES.get(phase, "阶段未知") if sample else "等待采样",
        "iteration": _count(iteration), "target": "目标 " + _count(target),
        "progress": DASH if progress is None else f"{progress:.2f}%",
        "bar": min(100, progress or 0),
        "elapsed": _duration(number("elapsed_s")),
        "speed": DASH if speed is None else f"{speed:,.1f} 次/秒",
        "speed_5m": DASH if number("ips_5m") is None else f"{number('ips_5m'):,.1f} 次/秒",
        "batch": _count(number("runtime_batch")), "seed": _count(number("seed")),
        "growth": growth_label,
        "workers": worker_label, "cpu": percent("cpu_pct"),
        "process_cpu": percent("process_cpu_pct"), "rss": _bytes(number("rss_bytes")),
        "available": _bytes(number("mem_available_bytes")), "ram": _bytes(number("mem_total_bytes")),
        "used": _bytes(number("disk_used_bytes")), "free": _bytes(number("disk_free_bytes")),
        "disk": _bytes(number("disk_total_bytes")),
        "checkpoint": "" if checkpoint is None else f"最近检查点　{_count(checkpoint)} 次",
        "restore": restore_label, "updated": updated,
    }


class MonitorState:
    """Keep the last snapshot and use the local monotonic clock for freshness."""

    def __init__(self, interval):
        self.stale_after = max(10, 3 * interval)
        self.sample = {}
        self.received = None
        self.disconnected = False
        self.detail = ""

    def accept(self, kind, payload, now):
        if kind == "sample":
            self.sample = payload
            self.received = now
            self.disconnected = False
            self.detail = ""
        elif kind in ("error", "status"):
            self.detail = payload
            if kind == "error":
                self.disconnected = True

    def connection(self, now):
        if self.disconnected:
            return "offline"
        if self.received is None:
            return "waiting"
        if now - self.received >= self.stale_after:
            return "stale"
        return "live"


class MonitorWindow:
    def __init__(self, root, events, stop, interval=5):
        self.root, self.events, self.stop = root, events, stop
        self.state = MonitorState(interval)
        self.labels = {}
        self.last_status = None
        self.timer = None
        root.title(TITLE)
        root.configure(bg=PAGE)
        self.scale = root.winfo_fpixels("1i") / 96
        self.ui_font = "Microsoft YaHei UI"
        self.number_font = "Segoe UI"
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Training.Horizontal.TProgressbar", troughcolor="#e3eaf4",
                        background=BLUE, lightcolor=BLUE, darkcolor=BLUE,
                        bordercolor="#e3eaf4", thickness=self.px(8), borderwidth=0)

        # Keep every row reachable on short laptop screens and at high DPI.
        self.canvas = tk.Canvas(root, bg=PAGE, highlightthickness=0, bd=0, width=1, height=1)
        self.scroll = ttk.Scrollbar(root, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scroll.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.page = tk.Frame(self.canvas, bg=PAGE, padx=self.px(22), pady=self.px(18))
        self.page_id = self.canvas.create_window(0, 0, window=self.page, anchor="nw")
        self.canvas.bind("<Configure>", self._resize)
        self.page.bind("<Configure>", self._scroll_bounds)
        root.bind("<MouseWheel>", self._wheel, add="+")
        root.bind("<Prior>", lambda _: self.canvas.yview_scroll(-1, "pages"), add="+")
        root.bind("<Next>", lambda _: self.canvas.yview_scroll(1, "pages"), add="+")
        self._header()
        self._training()
        self._resources()
        self._show_sample()
        self._show_status(time.monotonic())
        root.update_idletasks()
        width = min(self.px(820), root.winfo_screenwidth() - self.px(28))
        height = min(max(self.px(520), self.page.winfo_reqheight() + self.px(40)),
                     root.winfo_screenheight() - self.px(92))
        root.geometry(f"{width}x{height}")
        root.minsize(min(width, self.px(640)), min(height, self.px(380)))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll()

    def px(self, value):
        return round(value * self.scale)

    def _label(self, parent, text="", *, key=None, size=10, color=INK, bold=False,
               numeric=False):
        font = self.number_font if numeric else self.ui_font
        label = tk.Label(parent, text=text, bg=parent["bg"], fg=color, bd=0, padx=0, pady=0,
                         anchor="w", font=(font, size, "bold" if bold else "normal"))
        if key:
            self.labels[key] = label
        return label

    def _card(self):
        frame = tk.Frame(self.page, bg=WHITE, highlightbackground=BORDER, highlightthickness=1,
                         padx=self.px(18), pady=self.px(13))
        frame.pack(fill="x", pady=(self.px(10), 0))
        return frame

    def _header(self):
        header = tk.Frame(self.page, bg=PAGE)
        header.pack(fill="x")
        self._label(header, TITLE, size=19, bold=True).pack(side="left", anchor="n")
        right = tk.Frame(header, bg=PAGE)
        right.pack(side="right")
        self.badge = self._label(right, size=10, bold=True)
        self.badge.configure(padx=self.px(9), pady=self.px(2))
        self.badge.pack(anchor="e")
        self.timestamp = self._label(right, size=9, color=MUTED)
        self.timestamp.pack(anchor="e", pady=(self.px(3), 0))
        self.notice = self._label(self.page, size=10, color=MUTED)
        self.notice.configure(justify="left")

    def _training(self):
        self.training_card = card = self._card()
        top = tk.Frame(card, bg=WHITE)
        top.pack(fill="x")
        self._label(top, "迭代进度", size=12, bold=True).pack(side="left")
        self._label(top, key="phase", size=10, color=BLUE, bold=True).pack(side="right")
        headline = tk.Frame(card, bg=WHITE)
        headline.pack(fill="x", pady=(self.px(3), 0))
        self._label(headline, key="iteration", size=28, bold=True, numeric=True).pack(side="left")
        self._label(headline, key="target", color=MUTED).pack(side="left", anchor="s",
                    padx=self.px(12), pady=(0, self.px(6)))
        self._label(headline, key="progress", size=15, color=BLUE, bold=True,
                    numeric=True).pack(side="right", anchor="s", pady=(0, self.px(4)))
        self.progress = ttk.Progressbar(card, style="Training.Horizontal.TProgressbar",
                                        maximum=100, mode="determinate")
        self.progress.pack(fill="x", pady=(self.px(4), self.px(14)))
        for row in (
                (("本次进程用时（含恢复）", "elapsed"), ("近 30 秒速度", "speed"), ("近 5 分钟速度", "speed_5m")),
                (("每批迭代次数", "batch"), ("工作线程 / 上限", "workers"), ("训练种子", "seed"))):
            columns = tk.Frame(card, bg=WHITE)
            columns.pack(fill="x", pady=(0, self.px(4)))
            for i, (title, key) in enumerate(row):
                column = self._column(columns, i)
                self._label(column, title, color=MUTED).pack(anchor="w")
                self._label(column, key=key, size=15, bold=True).pack(anchor="w")
        self.details = self._label(card, color=MUTED, size=9)

    def _column(self, parent, index):
        parent.columnconfigure(index, weight=1, uniform="third")
        column = tk.Frame(parent, bg=WHITE)
        column.grid(row=0, column=index, sticky="nsew",
                    padx=(self.px(14) if index else 0, 0))
        return column

    def _resources(self):
        card = self._card()
        self._label(card, "服务器资源", size=12, bold=True).pack(anchor="w")
        columns = tk.Frame(card, bg=WHITE)
        columns.pack(fill="x", pady=(self.px(9), self.px(1)))
        groups = (
            ("整机 CPU 占用", "cpu", (("训练进程占整机", "process_cpu"),)),
            ("系统可用内存", "available", (("进程常驻 (RSS)", "rss"), ("系统总量", "ram"))),
            ("数据盘可用空间", "free", (("已用", "used"), ("总量", "disk"))),
        )
        for i, (title, key, rows) in enumerate(groups):
            column = self._column(columns, i)
            self._label(column, title, color=MUTED).pack(anchor="w")
            self._label(column, key=key, size=20, numeric=True, bold=True).pack(anchor="w")
            for title, key in rows:
                row = tk.Frame(column, bg=WHITE)
                row.pack(anchor="w", pady=(self.px(3), 0))
                self._label(row, title, size=9, color=MUTED).pack(side="left")
                self._label(row, key=key, size=9).pack(side="left", padx=(self.px(5), 0))

    def _resize(self, event):
        self.canvas.itemconfigure(self.page_id, width=event.width)
        self.notice.configure(wraplength=max(1, event.width - self.px(52)))
        self._scroll_bounds()

    def _scroll_bounds(self, event=None):
        bounds = self.canvas.bbox(self.page_id)
        if not bounds:
            return
        self.canvas.configure(scrollregion=bounds)
        if bounds[3] > self.canvas.winfo_height() + 1:
            self.scroll.pack(side="right", fill="y")
        else:
            self.scroll.pack_forget()
            self.canvas.yview_moveto(0)

    def _wheel(self, event):
        if self.scroll.winfo_ismapped() and event.delta:
            self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _show_sample(self):
        values = display_values(self.state.sample)
        for key, label in self.labels.items():
            label.configure(text=values[key])
        self.timestamp.configure(text="上次更新（北京时间）  " + values["updated"])
        self.progress.configure(value=values["bar"])
        details = "     ·     ".join(filter(None, (values["checkpoint"], values["restore"], values["growth"])))
        if details:
            self.details.configure(text=details)
            self.details.pack(anchor="w", pady=(self.px(9), 0))
        else:
            self.details.pack_forget()

    def _show_status(self, now):
        connection = self.state.connection(now)
        observation = (connection, self.state.detail, self.state.received is not None)
        if observation == self.last_status:
            return
        self.last_status = observation
        caption, bg, fg = CONNECTION[connection]
        self.badge.configure(text=caption, bg=bg, fg=fg)
        if self.state.sample and connection in ("offline", "stale"):
            phase = PHASES.get(self.state.sample.get("phase"), "阶段未知")
            self.labels["phase"].configure(text="上次阶段 · " + phase, fg=MUTED)
        else:
            self.labels["phase"].configure(fg=BLUE)
        if connection == "stale":
            message = "采样更新延迟，当前显示上次采样。"
        elif connection == "offline":
            message = self.state.detail
            if self.state.received is not None:
                message += "　当前显示上次采样。"
        elif connection == "waiting":
            message = self.state.detail or "正在等候服务器的首次采样…"
        else:
            message = ""
        if message:
            self.notice.configure(text=message, fg=fg)
            self.notice.pack(before=self.training_card, anchor="w", pady=(self.px(4), 0))
        else:
            self.notice.pack_forget()

    def _poll(self):
        now = time.monotonic()
        changed = False
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except Empty:
                break
            self.state.accept(kind, payload, now)
            changed |= kind == "sample"
        if changed:
            self._show_sample()
        self._show_status(now)
        self.timer = self.root.after(250, self._poll)

    def close(self):
        self.stop.set()
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.root.destroy()
