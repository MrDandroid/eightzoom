"""Open the released V6 training console on the verified 7M resume job."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

BUNDLE = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE))
from verification.zoom8_selfplay import fixed_campaign as desktop, formal_campaign, mixed_run
from verification.zoom8_selfplay.fixed_campaign_ui import FixedCampaignPane

JOB = formal_campaign.DEFAULT_ROOT / "run-1"
END = 100_000_000


class Continuation(formal_campaign.Campaign):
    module = "v6_continue_window"

    def worker(self, token):
        super().worker(token)
        final = self._read()
        if final.get("token") != token or final["state"] != "complete":
            return
        with (HERE / "evaluation.log").open("ab") as log:
            result = subprocess.run([str(Path("E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe")),
                "-X", "utf8", str(HERE / "evaluate_completion.py"), "--job", str(self.root)],
                cwd=HERE, stdout=log, stderr=subprocess.STDOUT, creationflags=desktop.HIDDEN)
        final["message"] = ("训练与对照评估已完成。" if result.returncode == 0
                            else "训练已完成。对照评估未完成，详情见 evaluation.log。")
        desktop._save(self.state_file, final)


class ResumeSession:
    def current(self):
        state = desktop._json(JOB / "controller.json")
        return Continuation(JOB, END, (11,), state["store_gb"])

    def __init__(self):
        self.job = self.current()

    def status(self):
        return self.job.status()

    def launch(self, threads):
        with desktop._commands(JOB):
            job = self.current()
            state = job._read()
            if job.status()["active"] or state["state"] == "complete":
                return
            budget = mixed_run.host_plan(SimpleNamespace(run=JOB, threads=threads, store_gb=None))["store_gb"]
            # Keep runtime allocations within the original capacity and leave a small
            # margin for the UI/worker starting between consecutive resource checks.
            state["store_gb"] = min(9.5, max(0.1, round(budget-0.2, 1)))
            job.store = state["store_gb"]
            desktop._save(job.state_file, state)
            self.job = job
        job.launch(threads)

    def request_stop(self):
        self.job.request_stop()


def main():
    if sys.argv[1:]:
        desktop.run_worker(Continuation)
        return
    import tkinter as tk
    from tkinter import ttk
    from verification.zoom8_selfplay.resource_estimator_ui import configure_window

    os.environ["PYTHONPATH"] = str(HERE)
    root = tk.Tk()
    configure_window(root)
    root.title("eightzoom · V6 本机续训 · 700 万次 → 1 亿次")
    pane = FixedCampaignPane(root, ResumeSession(), threads=20, title="V6 翻前补空版 · 本机续训",
                             rake_text="翻前结束免抽水，翻后抽 5%，每手封顶 5BB")
    ttk.Label(pane, text="从种子 11 的 700 万次存档续训。达到 1 亿次后保存、导出，并与原存档同牌换座对比。").pack(before=pane.target_label, anchor="w")
    pane.pack(fill="both", expand=True)
    root.after(200, root.lift)
    root.mainloop()


if __name__ == "__main__":
    main()
