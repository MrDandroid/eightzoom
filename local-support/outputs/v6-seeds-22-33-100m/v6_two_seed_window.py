"""Use the published V6 UI, trainer and guards for the two independent seed-11 replications."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BUNDLE = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
sys.path.insert(0, str(BUNDLE))
from verification.zoom8_selfplay import fixed_campaign as desktop, formal_campaign, mixed_run
from verification.zoom8_selfplay.fixed_campaign_ui import FixedCampaignPane
import psutil

# Limit the desktop controller's accepted job root to this dedicated output area.
desktop.GENERATED = HERE
RUN = HERE / "training"
SEEDS = (22, 33)
FIRST, EARLY, END = 6_975_000, 7_000_000, 100_000_000
STORE_EARLY, STORE_LATE, THREADS = 9.5, 9.3, 20
BASE = BUNDLE / "experiments/generated/zoom8-mixed-v6-desktop/run-1/seed-11/setup.json"
BASE_HASH = "599843b931f19bf5bf12c29350762d43856766d7a721cfab7cbd5b09a0ea6cf3"
CHECKFILES = {"blueprint.bin":"checkpoint_sha256","snapshots.sum":"snapshot_sha256","preflop-fill.bin":"preflop_fill_sha256"}
EVAL = HERE / "evaluation/evaluate_seeds.py"
PY = Path("E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe")


def template(seed):
    if seed not in SEEDS or desktop._sha(BASE) != BASE_HASH:
        raise ValueError("种子 11 的基准配置或新种子编号不符")
    path = HERE / "configs" / f"seed-{seed}.json"
    expected = desktop._json(BASE) | {"seed":seed}
    if desktop._json(path) != expected or path.read_bytes() != BASE.read_bytes().replace(b'"seed": 11,', f'"seed": {seed},'.encode()):
        raise ValueError("与种子 11 的正式配置不符")
    return path


def required_ram(store):
    return mixed_run.MIN_RAM + 2*mixed_run.GIB + THREADS*32*1024**2 + int(2*store*10**9)


def ram_message(store):
    return (f"策略表启动预检需 {required_ram(store)/mixed_run.GIB:.2f} GiB 可用内存，"
            f"当前 {psutil.virtual_memory().available/mixed_run.GIB:.2f} GiB。")


def validate_early(job, folder):
    m = desktop._json(folder/"complete.json")
    if (m["iteration"],m["seed"],m["config_sha256"]) != (EARLY,int(job.name[5:]),desktop._sha(job/"setup.json")):
        raise ValueError("700 万次存档的身份校验失败")
    if any(desktop._sha(folder/name) != m[key] for name,key in CHECKFILES.items()):
        raise ValueError("700 万次存档的完整性校验失败")


class Campaign(formal_campaign.Campaign):
    module = "v6_two_seed_window"

    def __init__(self, root=RUN, planned=END, seeds=SEEDS, store_gb=STORE_EARLY):
        if (Path(root).resolve(), planned, tuple(seeds), store_gb) != (RUN.resolve(), END, SEEDS, STORE_EARLY):
            raise ValueError("请使用本次冻结的种子、运行目录和预算")
        super().__init__(root, planned, seeds, store_gb)

    def _targets(self):
        return (EARLY, END)

    def _prepare_job(self, job, seed):
        super()._prepare_job(job, seed)
        src = template(seed)
        dst = job/"setup.json"
        if not dst.exists():
            if any(x.name not in {"STOP", "setup.json.tmp"} for x in job.iterdir()):
                raise ValueError(f"{job} 缺少可验证的原始配置")
            temp = job/"setup.json.tmp"
            shutil.copyfile(src, temp)
            temp.replace(dst)
        if src.read_bytes() != dst.read_bytes():
            raise ValueError(f"{job} 的配置与预设不一致，保持现有数据不动")

    def _plan(self, threads):
        if threads != THREADS:
            raise ValueError("本次为种子 11 的复现，请使用 20 线程")
        if not EVAL.is_file() or not PY.is_file():
            raise ValueError("验收程序或其本机 Python 环境不可用")
        for seed in self.seeds:
            template(seed)
        # Accept a click while waiting for enough RAM. The original capacity check runs
        # with the actual available RAM immediately inside mixed_run.train, before every stage.
        available = psutil.virtual_memory().available
        return mixed_run.capacity(max(available, required_ram(STORE_EARLY)),shutil.disk_usage(HERE).free,
                                  mixed_run.available_workers(),threads,STORE_EARLY)

    def launch(self, threads=THREADS):
        for marker in formal_campaign.DEFAULT_ROOT.glob("run-*/controller.json"):
            if desktop._json(marker)["state"] in {"training","starting","saving"} and formal_campaign.Session(marker.parent).status()["active"]:
                raise ValueError(f"{marker.parent.name} 正在训练，待其结束后再开始")
        super().launch(threads)

    def _stopped(self, job):
        return (self.root/"STOP").exists() or (job/"STOP").exists()

    def _native_stage(self, data, job, seed, target, store):
        args = SimpleNamespace(run=job, trainer=self.trainer, buckets=self.buckets, seed=seed,
                               planned=END,target=target,threads=THREADS,store_gb=store,profile="v6")
        original = mixed_run.host_plan

        def wait_for_capacity(request):
            last_write = 0
            while True:
                if self._stopped(job):
                    raise InterruptedError("已停止等待启动")
                try:
                    plan = original(request)
                except ValueError:
                    available, free = psutil.virtual_memory().available, shutil.disk_usage(job).free
                    if free <= mixed_run.MIN_DISK or mixed_run.available_workers() < THREADS or available >= required_ram(store):
                        raise
                    if time.monotonic() - last_write >= 5:
                        data.update(state="starting",message=ram_message(store)+" 已排队，内存足够后自动开始；可点“保存并停止”取消。")
                        desktop._save(self.state_file,data)
                        last_write = time.monotonic()
                    time.sleep(1)
                    continue
                data.update(state="training",stage_start_ns=time.time_ns(),message=f"种子 {seed} · 20 线程")
                desktop._save(self.state_file,data)
                return plan

        # Change only waiting behaviour before the published resource check. Run the
        # released supervisor itself in this worker so no second launcher races that check.
        mixed_run.host_plan = wait_for_capacity
        try:
            mixed_run.train(args)
        except InterruptedError:
            if not self._stopped(job):
                raise
        except RuntimeError:
            records = [p for p in job.glob("session-*.json") if p.stat().st_mtime_ns >= data.get("stage_start_ns",0)]
            if records:
                raise RuntimeError(desktop._reason(desktop._json(max(records,key=lambda p:p.stat().st_mtime_ns))))
            raise
        finally:
            mixed_run.host_plan = original

    def _train(self, data, job, seed, target):
        saved = self._saved(job,seed)
        if target == EARLY and saved > EARLY:
            validate_early(job, job/"audit-checkpoints"/f"checkpoint-{EARLY}")
            return
        for bound in ((FIRST,EARLY) if target == EARLY else (END,)):
            if self._stopped(job):
                return
            if self._saved(job,seed) < bound:
                self._native_stage(data,job,seed,bound,STORE_EARLY if bound<=EARLY else STORE_LATE)

    def _export(self, job, checkpoint, target):
        if target == EARLY:
            archive = job/"audit-checkpoints"
            archive.mkdir(exist_ok=True)
            dest = archive/f"checkpoint-{EARLY}"
            if not dest.exists():
                validate_early(job,checkpoint)
                size = sum((checkpoint/name).stat().st_size for name in ["complete.json", *CHECKFILES])
                if shutil.disk_usage(job).free - size <= mixed_run.MIN_DISK:
                    raise ValueError("留存早期存档的磁盘余量不足，已保留原存档")
                with tempfile.TemporaryDirectory(dir=archive) as tmp:
                    copied = Path(tmp)/"archive"
                    shutil.copytree(checkpoint,copied)
                    validate_early(job,copied)
                    copied.rename(dest)
            validate_early(job,dest)
            # The original trainer rotates raw checkpoints. The kept copy can be
            # revalidated and exported again when resuming after a manual stop.
            if not (checkpoint/"complete.json").is_file():
                # Validate the already-published policy against the archived marker.
                if not (job/"exports"/str(EARLY)/"policy.bin.export.json").is_file():
                    raise ValueError("缺少与已保留早期存档对应的策略导出")
                checkpoint = dest
        super()._export(job,checkpoint,target)

    def worker(self, token):
        super().worker(token)
        data = self._read()
        if data.get("token") != token or data["state"] != "complete" or self._stopped(self.root):
            return
        data["message"] = "两个种子已完成。正在用同一批新牌序自动验收三个种子。"
        desktop._save(self.state_file,data)
        try:
            with (HERE/"evaluation.log").open("ab") as stream:
                subprocess.run([str(PY),"-X","utf8",str(EVAL),"--run-root",str(self.root)],
                               cwd=HERE,stdout=stream,stderr=subprocess.STDOUT,check=True,creationflags=desktop.HIDDEN)
            data["message"] = f"训练及验收已完成。结果见 {HERE/'evaluation'/'验收结果.txt'}"
        except (OSError,subprocess.SubprocessError) as exc:
            data["message"] = f"模型已保存。验收尚未完成（{exc}），可用“重新执行验收.cmd”重试。"
        desktop._save(self.state_file,data)


def gui():
    import tkinter as tk
    from tkinter import ttk
    from verification.zoom8_selfplay.resource_estimator_ui import configure_window
    os.environ["PYTHONPATH"] = str(HERE)
    root = tk.Tk()
    configure_window(root)
    root.title("eightzoom · V6 两种子训练 · 22 和 33")
    pane = FixedCampaignPane(root, Campaign(),threads=THREADS,title="50–300BB 混合筹码自我对弈训练 · V6",
                             rake_text="翻前结束免抽水，翻后抽 5%，每手封顶 5BB")
    ttk.Label(pane,text="每个种子从零开始，依次独占 20 线程。保留 700 万、1 亿次策略；两个种子跑完后自动验收。"
              ).pack(before=pane.target_label,anchor="w")
    if pane.last_status.get("state") == "idle":
        pane.feedback.set(ram_message(STORE_EARLY)+" 点击一次即可，内存不足时排队等候。")
    pane.pack(fill="both",expand=True)
    root.after(200,root.lift)
    root.mainloop()


if __name__=="__main__":
    if sys.argv[1:]:
        desktop.run_worker(Campaign)
    else:
        gui()
