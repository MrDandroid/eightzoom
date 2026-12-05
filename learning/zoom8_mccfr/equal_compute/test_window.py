"""Test the console on a withdrawn test window; no controller or trainer is run."""
import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from window import Campaign, Console


class WindowTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.runtime = self.root/"runtime"
        self.runtime.mkdir()
        plan = {"threads":20, "cpu_budget_seconds":72000,
                "order":["v6-11","v7-11","v7-22","v6-22","v6-33","v7-33"]}
        (self.root/"protocol.json").write_text(json.dumps(plan))
        (self.root/"manifest.json").write_text("{}")
        (self.root/"code").mkdir()
        (self.root/"code/controller.py").touch()
        self.campaign = Campaign(self.root)
        self.app = tk.Tk()
        self.app.withdraw()
        self.addCleanup(self.app.destroy)

    def set_status(self, **values):
        (self.runtime/"status.json").write_text(json.dumps(values))

    @patch("window.subprocess.Popen")
    def test_open_and_refresh_stay_idle_until_one_manual_click(self, popen):
        popen.return_value.poll.return_value = None
        popen.return_value.returncode = None
        pane = Console(self.app, self.campaign)
        pane.refresh()
        popen.assert_not_called()
        self.assertFalse((self.runtime/"stop.request").exists())
        self.assertFalse(pane.start_button.instate(["disabled"]))
        self.assertTrue(pane.stop_button.instate(["disabled"]))
        pane.start()
        pane.start()
        popen.assert_called_once()
        self.assertEqual(popen.call_args.args[0][-3:], ["--root",str(self.root),"run"])
        self.assertEqual(pane.text["state"].get(), "正在启动")

    @patch("window.subprocess.Popen")
    def test_progress_stop_evaluation_and_complete(self, popen):
        self.set_status(state="training", jobs_completed=2, current_seed=22, version="V7",
                        training_cpu_seconds=36000, iteration=1234)
        pane = Console(self.app, self.campaign)
        self.assertEqual(pane.current_bar["value"], 50)
        self.assertAlmostEqual(pane.total_bar["value"], 100 * 2.5 / 6)
        self.assertIn("V7·22", pane.text["job"].get())
        self.assertIn("1,234", pane.text["current"].get())
        self.assertTrue(pane.start_button.instate(["disabled"]))
        pane.stop()
        self.assertTrue((self.runtime/"stop.request").is_file())
        self.set_status(state="evaluating", jobs_completed=6)
        pane.refresh()
        self.assertEqual(pane.total_bar["value"], 100)
        self.assertTrue(pane.stop_button.instate(["disabled"]))
        self.assertTrue(pane.result_button.instate(["disabled"]))
        self.campaign.result.parent.mkdir()
        self.campaign.result.write_text(json.dumps({"pooled":{"net":{"gain":{"point":1,"ci95":[0,2]}}}}))
        self.set_status(state="complete", jobs_completed=6)
        pane.refresh()
        self.assertFalse(pane.result_button.instate(["disabled"]))
        self.assertIn("+1.00 BB/100", pane.text["verdict"].get())
        popen.assert_not_called()

    @patch("window.psutil.pid_exists", return_value=False)
    def test_reopening_interrupted_queue_keeps_start_disabled(self, _pid_exists):
        (self.runtime/"started.json").write_text(json.dumps({"pid":1234}))
        pane = Console(self.app, self.campaign)
        self.assertTrue(pane.start_button.instate(["disabled"]))
        self.assertEqual(pane.text["state"].get(), "任务中断")
        self.set_status(state="saving", jobs_completed=1, worker_pid=1234)
        pane.refresh()
        self.assertTrue(pane.start_button.instate(["disabled"]))
        self.assertEqual(pane.text["state"].get(), "任务中断")


if __name__ == "__main__":
    unittest.main()
