"""Local V7 disk-training window. Opening the window only reads status."""
import argparse
from collections import deque
import os
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk

from controller import ACTIVE, Campaign, GIB, HERE, START, TARGET, available, guard_reason

if (HERE / "console_shared.py").is_file():
    from console_shared import existing_console
else:
    from learning.zoom8_mccfr.equal_compute.window import existing_console

TITLE = "eightzoom · V7 磁盘续训 · 种子 11"
LABELS = dict(idle="等待手动开始", waiting="等待核验", starting="正在恢复存档",
              training="正在训练", saving="正在存档", stopped="已停止",
              complete="已完成", error="运行中断")


class Console(ttk.Frame):
    def __init__(self, parent, campaign):
        super().__init__(parent, padding=24)
        self.campaign = campaign
        self.worker = None
        self.timer = None
        self.samples = deque()
        self.session = None
        self.text = {key:tk.StringVar(self) for key in (
            "state","message","progress","rate","rows","growth","space","resources","feedback")}
        ttk.Label(self, text="V7 完整下注顺序训练 · 种子 11", style="Title.TLabel").pack(anchor="w")
        ttk.Label(self, text="8 人桌  ·  50–300BB  ·  1/2/4 活 Straddle  ·  无 Ante  ·  翻前免抽，翻后抽 5% 封顶 5BB").pack(anchor="w",pady=(3,12))
        ttk.Label(self, text=f"本机磁盘续训    起始存档 {START:,} 次    ·    目标 {TARGET:,} 次    ·    20 线程").pack(anchor="w",pady=(0,8))
        buttons = ttk.Frame(self)
        buttons.pack(anchor="w",pady=(0,4))
        self.start_button = ttk.Button(buttons, text="开始训练", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left",padx=(0,8))
        self.stop_button = ttk.Button(buttons, text="存档并停止", command=self.stop)
        self.stop_button.pack(side="left",padx=(0,8))
        ttk.Button(buttons,text="打开运行目录",command=lambda: os.startfile(campaign.root)).pack(side="left")
        self.label("feedback",foreground="#70420a")
        ttk.Separator(self).pack(fill="x",pady=(4,9))
        self.label("state",style="Number.TLabel")
        self.label("message")
        self.label("progress")
        self.bar = ttk.Progressbar(self, maximum=100)
        self.bar.pack(fill="x",pady=(3,5))
        self.label("rate")
        self.label("rows")
        self.label("growth")
        self.label("space")
        self.label("resources")
        ttk.Label(self,text="保护线    系统保留 4 GiB 可用内存；E 盘保留 50 GiB。程序会提前为完整存档预留空间。").pack(anchor="w",pady=(6,0))
        self.refresh()

    def label(self,key,**opts):
        ttk.Label(self,textvariable=self.text[key],wraplength=950,**opts).pack(anchor="w",pady=2)

    def start(self):
        if self.start_button.instate(["disabled"]):
            return
        try:
            self.worker = self.campaign.launch()
            self.text["feedback"].set("")
        except (OSError,RuntimeError,ValueError) as exc:
            self.text["feedback"].set(f"启动失败 · {exc}")
        self.refresh()

    def stop(self):
        try:
            self.campaign.stop()
            self.text["feedback"].set("已请求存档后停止。")
        except OSError as exc:
            self.text["feedback"].set(str(exc))
        self.refresh()

    def refresh(self):
        try:
            data = self.campaign.status()
            state, it = data["state"], data["iteration"]
            ram,disk = available(self.campaign.root)
            guard = guard_reason(ram,disk)
            pending = self.worker is not None and self.worker.poll() is None and state not in ACTIVE
            can_start = data["ready"] and not pending and not guard
            self.start_button.configure(text="继续训练" if state in ("stopped","error") else "开始训练")
            self.start_button.state(["!disabled"] if can_start else ["disabled"])
            self.stop_button.state(["!disabled"] if state in ACTIVE and not data.get("stop_pending") else ["disabled"])
            text = self.text
            text["state"].set("正在启动" if pending else LABELS[state])
            text["message"].set(data.get("message") or "点击“开始训练”后从已核验存档续跑。")
            if guard and state not in ACTIVE and state != "complete":
                text["message"].set(f"{guard}。可用资源恢复后可手动开始。")
            if self.worker is not None and self.worker.returncode not in (None,0) and state == "idle":
                text["feedback"].set("控制器未能启动，请查看 runtime/controller.log。")
            text["progress"].set(f"训练进度    {it:,} / {TARGET:,} 次    ·    {100*it/TARGET:.2f}%")
            self.bar["value"] = min(100,it/TARGET*100)
            self.rate(data)
            text["rows"].set(f"已记录不同局面    {data['rows']:,} 条")
            stats = data.get("growth",{})
            if stats.get("span"):
                span = stats["span"]
                label = "最近一段" if stats["complete_interval"] else "本段未满 100 万"
                text["growth"].set(f"每百万次新增    {stats['rows_per_million']:,.0f} 条    ·    "
                                   f"训练目录净占用 {stats['bytes_per_million']/1e9:+.3f} GB\n"
                                   f"{label}    第 {stats['start']:,} 至 {stats['end']:,} 次，按实测 {span:,} 次折算")
            else:
                text["growth"].set("每百万次新增局面 / 磁盘占用    等待恢复后的训练进度")
            text["space"].set("E 盘训练目录累计增长（含运行工作文件）    " +
                              (f"{stats['disk_delta']/1e9:+.3f} GB    ·    当前实占 {stats['allocated']/1e9:.3f} GB"
                               if "allocated" in stats else "等待采集"))
            text["resources"].set(f"系统可用内存    {ram/GIB:.2f} GiB    ·    E 盘剩余    {disk/GIB:.2f} GiB")
        except (OSError,KeyError,ValueError,TypeError) as exc:
            self.text["state"].set("无法读取运行状态")
            self.text["message"].set(str(exc))
            self.start_button.state(["disabled"])
            self.stop_button.state(["disabled"])

    def rate(self,data):
        state,it = data["state"],data["iteration"]
        if state != "training" or self.session != data.get("birth"):
            self.samples.clear()
        self.session = data.get("birth")
        now = time.monotonic()
        if state == "training" and (not self.samples or it > self.samples[-1][1]):
            self.samples.append((now,it))
        while len(self.samples)>2 and self.samples[1][0] < now-30:
            self.samples.popleft()
        if len(self.samples)>=2:
            first, start = self.samples[0]
            speed = f"{(it-start)/max(.01,now-first):,.0f} 次/秒"
        else:
            speed = "等待进度更新" if state == "training" else "—"
        self.text["rate"].set(f"训练速度    {speed}    ·    20 线程")

    def tick(self):
        self.refresh()
        self.timer = self.after(1000,self.tick)

    def destroy(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
        super().destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    args = parser.parse_args()
    root = None
    release = None
    try:
        campaign = Campaign(args.root)
        release, existing = existing_console(campaign.root,TITLE)
        if existing:
            return
        sys.path.insert(0, campaign.protocol["style_root"])
        from verification.zoom8_selfplay.resource_estimator_ui import configure_window
        root = tk.Tk()
        configure_window(root)
        root.title(TITLE)
        view = Console(root,campaign)
        view.pack(fill="both",expand=True)
        view.tick()
        root.after(180,root.lift)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror(TITLE,str(exc),parent=root)
        raise
    finally:
        if release:
            release()


if __name__=="__main__":
    main()
