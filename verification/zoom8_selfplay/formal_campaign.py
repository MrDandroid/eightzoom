"""Windows console for a new formal-menu, mixed-stack self-play run."""
import shutil
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace

from . import fixed_campaign as desktop
from . import mixed_run
from .fixed_campaign_ui import ACTIVE, FixedCampaignPane

DEFAULT_ROOT = desktop.GENERATED / "zoom8-mixed-v6-desktop"
PROFILE = mixed_run.PROFILES["v6"]


class Campaign(desktop.Campaign):
    module = "verification.zoom8_selfplay.formal_campaign"
    profile_name = "v6"

    def __init__(self, root, planned, seeds=(11,), store_gb=6.0):
        super().__init__(root, planned, seeds, store_gb)
        self.manifest = desktop.ROOT / "windows-bundle.json"
        if self.manifest.is_file():
            self.trainer = desktop.ROOT / "bin/zoom8_mccfr.exe"
            self.buckets = desktop.ROOT / "buckets"
        else:
            self.trainer = desktop.ROOT / "learning/zoom8_mccfr/target/release/zoom8_mccfr.exe"

    def _valid_budget(self, planned):
        return type(planned) is int and 2 <= planned <= (2**64-1)//16

    def _targets(self):
        return (self.planned,)

    def _inputs(self):
        if self.manifest.is_file():
            bundle = desktop._json(self.manifest)
            if bundle["profile"] != PROFILE:
                raise ValueError("请使用 V6 训练程序和对应发布包")
            files = bundle["sha256"]
            trainer = files["bin/zoom8_mccfr.exe"]
            buckets = {name: files["buckets/"+name] for name in ("meta.txt","flop.u16","turn.u16","river.u16")}
        else:
            trainer = desktop._sha(self.trainer)
            receipt = desktop.ROOT / "experiments/zoom8-mixed-local-migration-v1/training.json"
            buckets = desktop._json(receipt)["identities"]["buckets_sha256"]
        identity = dict(profile=PROFILE, trainer_sha256=trainer, bucket_hashes=buckets)
        saved = self.root / "training-inputs.json"
        if saved.exists():
            if desktop._json(saved) != identity:
                raise ValueError("训练器或桶表与本任务首次启动时不一致")
        else:
            desktop._save(saved, identity)
        return trainer, buckets


class Session:
    """Attach to an existing job on opening; allocate resources only on a start click."""
    def __init__(self, root, workspace=None):
        self.root = Path(root)
        self.workspace = workspace
        self.job = None

    def _load(self):
        marker = self.root / "controller.json"
        if marker.is_file():
            record = desktop._json(marker)
            seeds = tuple(record["seeds"])
            planned, store = record["planned"], record["store_gb"]
            if self.job is None or (self.job.planned, self.job.seeds, self.job.store) != (planned, seeds, store):
                self.job = Campaign(self.root, planned, seeds, store)
            return self.job
        return None

    def configure(self, text, threads):
        try:
            goal = int(text.replace(",", "").strip())
        except ValueError as exc:
            raise ValueError("请填写本次总迭代数（整数）") from exc
        existing = self._load()
        if existing:
            if goal != existing.planned:
                raise ValueError("续训须沿用原任务的总迭代数")
            return existing
        plan = mixed_run.host_plan(SimpleNamespace(run=self.root, threads=threads, store_gb=None))
        self.job = Campaign(self.root, goal, (11,), plan["store_gb"])
        return self.job

    def launch(self, threads):
        if self.workspace is None:
            return self.job.launch(threads=threads)
        self.workspace.mkdir(parents=True, exist_ok=True)
        with desktop._commands(self.workspace):
            for marker in self.workspace.glob("run-*/controller.json"):
                if marker.parent != self.root and desktop._json(marker)["state"] in ACTIVE:
                    if Session(marker.parent).status()["active"]:
                        raise ValueError(f"{marker.parent.name} 正在训练，请先保存并停止该任务")
            self.job.launch(threads=threads)

    def request_stop(self):
        if self._load():
            self.job.request_stop()

    def status(self):
        if self._load():
            return self.job.status()
        parent = self.root.resolve()
        while not parent.exists():
            parent = parent.parent
        return dict(state="idle", active=False, planned=None, seeds=[11], seed=11, threads=0,
                    iteration=0, saved_iteration=0, disk_bytes=0, disk_free_bytes=shutil.disk_usage(parent).free)


class FormalPane(FixedCampaignPane):
    def __init__(self, parent, directory=DEFAULT_ROOT):
        self.workspace = Path(directory)
        previous = sorted(self.workspace.glob("run-*/controller.json"),
                          key=lambda p: p.stat().st_mtime_ns, reverse=True)
        selected = next((marker.parent for marker in previous
                         if desktop._json(marker)["state"] in ACTIVE and Session(marker.parent).status()["active"]),
                        previous[0].parent if previous else self.workspace/"run-1")
        self.horizon = tk.StringVar(parent)
        self.schedule_text = tk.StringVar(parent)
        self._schedule_source = None
        self.horizon_input = None
        self.run_name = tk.StringVar(parent, selected.name)
        self.new_button = None
        super().__init__(parent, Session(selected, self.workspace), title="50–300BB 混合筹码自我对弈训练 · V6",
                         rake_text="翻前结束免抽水。发出翻牌后抽 5%，整手最多 5BB（10 筹码）。")
        jobs = ttk.Frame(self)
        jobs.pack(anchor="w", before=self.target_label, pady=(0, 5))
        ttk.Label(jobs, text="训练任务").pack(side="left")
        self.selector = ttk.Combobox(jobs, textvariable=self.run_name, state="readonly", width=16,
                                     postcommand=self._list_runs)
        self.selector.pack(side="left", padx=8)
        self.selector.bind("<<ComboboxSelected>>", lambda event: self.choose_run(self.run_name.get()))
        self.new_button = ttk.Button(jobs, text="新建任务", command=self.new_run)
        self.new_button.pack(side="left")
        row = ttk.Frame(self)
        row.pack(anchor="w", before=self.target_label, pady=(0, 5))
        ttk.Label(row, text="本次总迭代数").pack(side="left")
        self.horizon_input = ttk.Entry(row, textvariable=self.horizon, width=18)
        self.horizon_input.pack(side="left", padx=8)
        self.menu_label = ttk.Label(self, text="翻前无人加注时，跟到 2BB，最小加到 4BB。也可在 2BB 上加跟注后底池的 50%、75%、100%、150%，或全下。\n"
                                    "翻后三街首注 33%、50%、75%、120% 底池或全下。再加注用跟注后底池的 50%、100% 或全下。")
        self.menu_label.pack(anchor="w", before=self.target_label, pady=(0, 4))
        ttk.Label(self, textvariable=self.schedule_text).pack(anchor="w", before=self.target_label)
        self.horizon.trace_add("write", self._show_schedule)
        self.refresh()

    def _show_schedule(self, *_):
        row = self.campaign.root / f"seed-{self.last_status.get('seed', 11)}" / "setup.json"
        try:
            goal = int(self.horizon.get().replace(",", ""))
            if self._schedule_source and self._schedule_source[0] == row:
                _, first, stride = self._schedule_source
            elif row.is_file():
                setup = desktop._json(row)
                first, stride = setup["schedule"]["avg_after"], setup["snapshot_every"]
                self._schedule_source = (row, first, stride)
            else:
                unit = max(goal // 11_520, 1)
                first, stride = 800 * unit, 200 * unit
            if goal < first:
                text = f"首次翻后累计在第 {first:,} 次，本次预算达不到。"
            else:
                text = f"第 {first:,} 次首次记录翻后打法，此后每 {stride:,} 次记录一次。"
        except ValueError:
            text = "填写预算后显示首次记录时点和记录间隔。"
        except (OSError, KeyError):
            text = "暂时无法读取本任务的累计日程。"
        self.schedule_text.set(text + "\n完整存档每 6 小时写一次，累计策略、正常停止或完成时也保存。")

    def _list_runs(self):
        names = {marker.parent.name for marker in self.workspace.glob("run-*/controller.json")}
        self.selector.configure(values=sorted(names | {self.campaign.root.name}))

    def choose_run(self, name):
        if self.campaign.status()["active"]:
            self.run_name.set(self.campaign.root.name)
            return
        if not name.startswith("run-") or not name[4:].isdecimal():
            raise ValueError("无效任务编号")
        self.campaign = Session(self.workspace/name, self.workspace)
        self.run_name.set(name)
        self.horizon.set("")
        self.feedback.set("")
        self.refresh()

    def new_run(self):
        numbers = [int(p.name[4:]) for p in self.workspace.glob("run-*") if p.name[4:].isdecimal()]
        self.choose_run(f"run-{max(numbers, default=0)+1}")

    def refresh(self):
        super().refresh()
        if not self.last_status:
            return
        goal = self.last_status.get("planned")
        if goal is None:
            self.target_text.set("填写总迭代数后点击开始，程序用种子 11 从零训练。")
            self.iterations_text.set("本种子迭代  0")
        elif self.horizon.get() != str(goal):
            self.horizon.set(str(goal))
        self._show_schedule()
        if self.horizon_input is not None:
            self.horizon_input.state(["disabled" if goal is not None else "!disabled"])
        if self.new_button is not None:
            active = self.last_status["active"]
            self.new_button.state(["disabled" if active else "!disabled"])
            self.selector.configure(state="disabled" if active else "readonly")

    def start(self):
        if self.start_button.instate(["disabled"]):
            return
        try:
            self.campaign.configure(self.horizon.get(), int(self.threads.get()))
        except (ValueError, RuntimeError, OSError) as exc:
            self.feedback.set(str(exc))
            return
        super().start()


def main():
    if sys.argv[1:]:
        desktop.run_worker(Campaign)
    else:
        from .resource_estimator_ui import configure_window
        window = tk.Tk()
        configure_window(window)
        FormalPane(window).pack(fill="both", expand=True)
        window.mainloop()


if __name__ == "__main__":
    main()
