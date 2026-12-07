"""Run the packaged V6 console with the agreed local stop and restart points."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

BUNDLE = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
sys.path.insert(0, str(BUNDLE))
from verification.zoom8_selfplay import formal_campaign as formal
from verification.zoom8_selfplay import mixed_run
from verification.zoom8_selfplay.fixed_campaign_ui import FixedCampaignPane

HORIZON = 100_000_000
RESTART = 6_975_000
STOP = 7_000_000
JOB = formal.desktop.GENERATED / "v6-local-pilot-700w-seed11"


class Pilot(formal.Campaign):
    module = "v6_local_pilot"

    def _valid_budget(self, planned):
        return planned == STOP

    def _training_horizon(self):
        return HORIZON

    def _targets(self):
        return (RESTART, STOP)

    def launch(self, threads=20):
        if not self.state_file.exists():
            plan = mixed_run.host_plan(SimpleNamespace(run=self.root, threads=threads, store_gb=None))
            self.store = plan["store_gb"]
        return super().launch(threads)


def main():
    if sys.argv[1:]:
        formal.desktop.run_worker(Pilot)
        return
    import tkinter as tk
    from tkinter import ttk
    from verification.zoom8_selfplay.resource_estimator_ui import configure_window

    # The released controller starts its child using -m from the package directory.
    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent)
    saved = JOB / "controller.json"
    store_gb = formal.desktop._json(saved)["store_gb"] if saved.is_file() else 0.3
    job = Pilot(JOB, STOP, (11,), store_gb)
    root = tk.Tk()
    configure_window(root)
    root.title("eightzoom · V6 本机试跑 · 700 万次")
    pane = FixedCampaignPane(root, job, threads=20, title="V6 翻前补空版 · 本机试跑",
                             rake_text="翻前结束免抽水，翻后抽 5%，每手封顶 5BB")
    ttk.Label(pane, text="50–300BB 混合筹码。按 1 亿次日程训练，697.5 万次保存并自动续跑，700 万次保存后结束。").pack(
        before=pane.target_label, anchor="w")
    pane.pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()
