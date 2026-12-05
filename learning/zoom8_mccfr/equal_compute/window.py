"""Manual Windows console for the frozen local V6/V7 compute-matched experiment."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tkinter as tk
from collections import deque
from tkinter import messagebox, ttk

import psutil


TITLE = "eightzoom · V6 / V7 本机同等算力训练"
ACTIVE = {"checking", "training", "saving", "evaluating"}
STATES = {
    "idle": "尚未开始", "checking": "正在核对配置", "training": "正在训练",
    "saving": "正在保存", "evaluating": "正在独立验收", "complete": "训练与验收已完成",
    "stopped": "已停止", "inconclusive": "证据不足", "error": "任务中断",
}
GIB = 2**30


def read_json(path):
    return json.loads(path.read_bytes())


def cpu_amount(seconds):
    return f"{seconds / 3600:,.2f} 核时"


def job_name(label):
    version, seed = label.split("-")
    return f"{version.upper()}·{seed}"


def existing_console(root_path, title=TITLE):
    """One visible console per experiment. The worker separately owns its run lock."""
    if os.name != "nt":
        return None, False
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    name = hashlib.sha256(os.path.normcase(str(root_path)).encode("utf8")).hexdigest()
    mutex = kernel.CreateMutexW(None, False, "Local\\eightzoom-history-console-" + name)
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        return lambda: kernel.CloseHandle(mutex), False
    kernel.CloseHandle(mutex)
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
    user.FindWindowW.restype = wintypes.HWND
    user.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
    user.SetForegroundWindow.argtypes = (wintypes.HWND,)
    hwnd = user.FindWindowW(None, title)
    if hwnd:
        user.ShowWindow(hwnd, 9)  # SW_RESTORE
        user.SetForegroundWindow(hwnd)
    return None, True


class Campaign:
    title = "50–300BB 混合筹码自我对弈训练 · V6 / V7"

    def __init__(self, root):
        self.root = root.resolve(strict=True)
        self.runtime = self.root / "runtime"
        self.controller = self.root / "code" / "controller.py"
        self.protocol = self.root / "protocol.json"
        self.report = self.root / "evaluation" / "结果.txt"
        self.result = self.root / "evaluation" / "result.json"
        self.plan = read_json(self.protocol)
        self.configure_plan()

    def configure_plan(self):
        self.order = self.plan["order"]
        self.budget = self.plan["cpu_budget_seconds"]
        if (set(self.order) != {f"v{v}-{s}" for v in (6, 7) for s in (11, 22, 33)}
                or len(self.order) != 6 or self.plan["threads"] != 20 or self.budget <= 0):
            raise ValueError("实验配置中的版本、种子、线程或预算无效。")

    def description(self):
        return (f"每组从零开始，固定 {self.plan['threads']} 线程。每组训练预算 {self.budget / 3600:g} CPU 核时，"
                f"六组合计 {6 * self.budget / 3600:g} 核时。CPU 核时累加各线程占用处理器的时间。")

    def progress(self, data):
        used = float(data.get("training_cpu_seconds") or 0)
        return used / self.budget, (f"本组 CPU    {cpu_amount(used)} / {cpu_amount(self.budget)}"
                                    f"    ·    迭代 {int(data.get('iteration') or 0):,} 次")

    def can_start(self, status):
        return status["state"] == "idle"

    def status(self):
        path = self.runtime / "status.json"
        if path.is_file():
            data = read_json(path)
            pid = data.get("worker_pid")
            if data.get("state") in ACTIVE and pid and not psutil.pid_exists(pid):
                return {**data, "state":"error", "message":"控制器已退出。本轮记录保存在实验目录，自动训练已经停止。"}
            return data
        claim = self.runtime / "started.json"
        if claim.is_file():
            pid = read_json(claim).get("pid")
            if pid and psutil.pid_exists(pid):
                return {"state":"checking", "jobs_completed":0, "message":"正在核对本轮任务。"}
            return {"state":"error", "jobs_completed":0, "message":"已有启动记录，控制器已退出。请检查运行日志。"}
        return {"state": "idle", "jobs_completed": 0}

    def launch(self):
        if not self.can_start(self.status()):
            raise ValueError("本轮已有运行记录。")
        if not self.controller.is_file() or not (self.root / "manifest.json").is_file():
            raise FileNotFoundError("缺少已冻结的控制器或文件清单。")
        python = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)
        self.runtime.mkdir(exist_ok=True)
        with (self.runtime / "window-worker.log").open("ab") as log:
            return subprocess.Popen(
                [str(python), "-B", "-X", "utf8", str(self.controller), "--root", str(self.root), "run"],
                cwd=self.root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def request_stop(self):
        if self.status()["state"] not in ("checking", "training", "saving"):
            raise ValueError("当前没有正在运行的训练。")
        (self.runtime / "stop.request").touch(exist_ok=True)


class Console(ttk.Frame):
    def __init__(self, parent, campaign):
        super().__init__(parent, padding=24)
        self.campaign = campaign
        self.worker = None
        self.rate_samples = deque()
        self.current_job = None
        self.stop_sent = False
        self.last_state = None
        self.timer = None
        self.text = {k: tk.StringVar(self) for k in (
            "state", "detail", "job", "current", "overall", "rate", "resources", "feedback", "verdict",
        )}
        def label(key, **kw):
            ttk.Label(self, textvariable=self.text[key], wraplength=950, **kw).pack(anchor="w", pady=2)

        ttk.Label(self, text=campaign.title, style="Title.TLabel").pack(anchor="w")
        ttk.Label(self, text="8 人桌  ·  1/2/4 活 Straddle  ·  无 Ante  ·  翻前结束免抽水，翻后抽 5%，封顶 5BB").pack(anchor="w", pady=(2, 15))
        ttk.Label(self, text="运行顺序    " + "  →  ".join(map(job_name, campaign.order))).pack(anchor="w")
        ttk.Label(self, text=campaign.description(), wraplength=950).pack(anchor="w", pady=(4, 9))
        controls = ttk.Frame(self)
        controls.pack(anchor="w", pady=(0, 3))
        self.start_button = ttk.Button(controls, text="开始训练", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left", padx=(0, 8))
        self.stop_button = ttk.Button(controls, text="停止本轮", command=self.stop)
        self.stop_button.pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="查看冻结方案", command=lambda: self.open_file(campaign.root/"冻结方案.txt")).pack(side="left", padx=(0, 8))
        self.result_button = ttk.Button(controls, text=getattr(campaign, "result_button_text", "查看验收结果"), command=self.open_result)
        self.result_button.pack(side="left")
        label("feedback", foreground="#70420a")
        ttk.Separator(self).pack(fill="x", pady=(2, 12))
        label("state", style="Number.TLabel")
        label("detail")
        label("job")
        label("current")
        self.current_bar = ttk.Progressbar(self, maximum=100)
        self.current_bar.pack(fill="x", pady=(3, 7))
        label("overall")
        self.total_bar = ttk.Progressbar(self, maximum=100)
        self.total_bar.pack(fill="x", pady=(3, 6))
        label("rate")
        label("resources")
        ttk.Label(self, text="资源保护    至少保留 4 GiB 系统可用内存、50 GiB 磁盘空间。").pack(anchor="w", pady=(1, 4))
        label("verdict")
        self.refresh()

    def schedule(self):
        self.timer = self.after(1200, self.tick)

    def tick(self):
        self.refresh()
        self.schedule()

    def destroy(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
        super().destroy()

    def start(self):
        if self.start_button.instate(["disabled"]):
            return
        try:
            self.worker = self.campaign.launch()
            self.stop_sent = False
            self.text["feedback"].set("")
        except (OSError, ValueError, RuntimeError) as exc:
            self.text["feedback"].set(f"启动失败 · {exc}")
        self.refresh()

    def stop(self):
        if self.stop_button.instate(["disabled"]):
            return
        try:
            self.campaign.request_stop()
            self.stop_sent = True
            self.text["feedback"].set("已提交停止请求。请等待控制器完成收尾。")
        except (OSError, ValueError) as exc:
            self.text["feedback"].set(f"请求停止失败 · {exc}")
        self.refresh()

    def open_file(self, path):
        try:
            os.startfile(path)
        except OSError as exc:
            self.text["feedback"].set(f"打开文件失败 · {exc}")

    def open_result(self):
        path = self.campaign.report if self.campaign.report.exists() else self.campaign.result
        if path.is_file():
            self.open_file(path)

    def refresh(self):
        try:
            data = self.campaign.status()
            state = data["state"]
            if state not in STATES:
                raise ValueError(f"未知状态 {state}")
            worker_alive = self.worker is not None and self.worker.poll() is None
            can_start = self.campaign.can_start(data)
            pending = worker_alive and can_start
            if self.worker is not None and self.worker.returncode not in (None, 0) and state == "idle":
                raise ValueError("启动进程已退出，详情见 runtime/window-worker.log。")
            completed = int(data.get("jobs_completed", 0))
            count = len(self.campaign.order)
            job = campaign_job = self.campaign.order[min(completed, count - 1)]
            if data.get("current_seed") is not None and data.get("version"):
                job = f"{data['version'].lower()}-{data['current_seed']}"
            iteration = int(data.get("iteration") or 0)
            complete = state in {"complete", "evaluating"} or completed == count
            fraction, amount = self.campaign.progress(data)
            group_fraction = 1.0 if complete else min(1.0, max(0.0, fraction))
            # After an export the counter may advance before the next row starts.
            credited = group_fraction if job == campaign_job and completed < count else 0.0
            total = 100.0 if complete else min(100.0, 100 * (completed + credited) / count)
            self.current_bar["value"] = 100*group_fraction
            self.total_bar["value"] = total
            state_text = getattr(self.campaign, "complete_text", STATES[state]) if state == "complete" else STATES[state]
            self.text["state"].set("正在启动" if pending else state_text)
            detail = data.get("message") or (f"点击“开始训练”后依次运行 {count} 组，完成后自动验收。" if state == "idle" else "")
            self.text["detail"].set(detail)
            self.text["job"].set(f"{count} 组训练已完成" if complete else
                f"{'下一组' if state == 'idle' else '当前组'}    {job_name(job)}    ·    已完成 {completed} / {count} 组")
            self.text["current"].set(f"{amount}    ·    {100*group_fraction:.1f}%" if not complete else "本组训练已结束")
            self.text["overall"].set(f"总训练进度    {total:.1f}%")
            if job != self.current_job:
                self.rate_samples.clear()
                self.current_job = job
            now = time.monotonic()
            if state == "training" and iteration:
                if not self.rate_samples or iteration > self.rate_samples[-1][1]:
                    self.rate_samples.append((now, iteration))
                while len(self.rate_samples) > 2 and self.rate_samples[1][0] < now-30:
                    self.rate_samples.popleft()
            if state == "training" and len(self.rate_samples) >= 2:
                t, i = self.rate_samples[0]
                elapsed = max(now - t, 0.01)
                rate = f"约 {(iteration-i)/elapsed:,.0f} 次/秒"
            else:
                rate = "等候进度更新" if state == "training" else "—"
            self.text["rate"].set(f"训练速度    {rate}    ·    每组 {self.campaign.plan['threads']} 线程")
            self.text["resources"].set(f"系统可用内存    {psutil.virtual_memory().available/GIB:.1f} GiB"
                f"    ·    磁盘可用    {shutil.disk_usage(self.campaign.root).free/GIB:.1f} GiB")
            self.start_button.configure(text="继续训练" if can_start and state != "idle" else "开始训练")
            self.start_button.state(["!disabled"] if can_start and not pending else ["disabled"])
            self.stop_button.state(["!disabled"] if state in {"checking","training","saving"} and not self.stop_sent else ["disabled"])
            ready = self.campaign.result.is_file()
            self.result_button.state(["!disabled"] if ready else ["disabled"])
            if ready and (self.last_state != state or not self.text["verdict"].get()):
                result = read_json(self.campaign.result)
                metrics = result.get("pooled", {})
                parts = []
                for key, name, unit in (("net", "整手收益", "BB/100"), ("tail", "最差 10% 平均收益", "BB/手")):
                    value = metrics.get(key, {}).get("gain")
                    if value:
                        lo, hi = value["ci95"]
                        parts.append(f"{name}    {value['point']:+.2f} {unit}  （95% 区间 {lo:+.2f} 至 {hi:+.2f}）")
                self.text["verdict"].set("\n".join(parts))
            self.last_state = state
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            self.text["state"].set("无法读取运行状态")
            self.text["detail"].set(str(exc))
            for control in (self.start_button, self.stop_button, self.result_button):
                control.state(["disabled"])


def main(campaign_type=Campaign, title=TITLE):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root_path = args.root.resolve(strict=True)
    root, release = None, None
    try:
        campaign = campaign_type(root_path)
        title = getattr(campaign, "window_title", title)
        release, already_open = existing_console(root_path, title)
        if already_open:
            return
        root = tk.Tk()
        source = Path(__file__).resolve().parents[3]
        base = source if (source/"verification/zoom8_selfplay/resource_estimator_ui.py").is_file() else Path(
            "E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
        sys.path.insert(0, str(base))
        from verification.zoom8_selfplay.resource_estimator_ui import configure_window
        configure_window(root)
        root.title(title)
        window = Console(root, campaign)
        window.pack(fill="both", expand=True)
        window.schedule()
        root.after(180, root.lift)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror(title, f"训练窗口无法打开。\n{exc}", parent=root)
        raise
    finally:
        if release:
            release()


if __name__ == "__main__":
    main()
