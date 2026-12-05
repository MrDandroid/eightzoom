import json
import tempfile
import tkinter as tk
import unittest
import os
import psutil
from pathlib import Path
from unittest.mock import patch

import window


class FixedIterationWindowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.plan = dict(seeds=[11, 22, 33], threads=20, target_iterations=300_000_000)
        (self.path / "protocol.json").write_text(json.dumps(self.plan))
        (self.path / "manifest.json").write_text("{}")
        (self.path / "code").mkdir()
        (self.path / "code/controller.py").touch()
        self.runtime = self.path / "runtime"
        self.runtime.mkdir()
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)

    def test_opens_idle_with_iteration_target_and_no_training(self):
        with patch("subprocess.Popen") as start:
            view = window.Console(self.root, window.Campaign(self.path))
            view.refresh()
            start.assert_not_called()
            self.assertTrue(view.start_button.instate(["!disabled"]))
            self.assertIn("300,000,000", view.text["current"].get())
            self.assertIn("V7·11", view.text["job"].get())
            self.assertFalse((self.runtime / "started.json").exists())
            start.return_value.poll.return_value = None
            start.return_value.returncode = None
            view.start()
            view.start()
            start.assert_called_once()

    def test_second_seed_uses_global_iteration_on_its_third_stage(self):
        status = dict(state="training", jobs_completed=1, current_seed=22, version="V7",
                      iteration=150_000_000, training_cpu_seconds=700, worker_pid=os.getpid(),
                      worker_create_time=psutil.Process().create_time())
        (self.runtime / "status.json").write_text(json.dumps(status))
        view = window.Console(self.root, window.Campaign(self.path))
        self.assertEqual(float(view.current_bar["value"]), 50)
        self.assertEqual(float(view.total_bar["value"]), 50)
        self.assertIn("V7·22", view.text["job"].get())
        self.assertIn("1 / 3", view.text["job"].get())
        self.assertIn("150,000,000", view.text["current"].get())
        self.assertTrue(view.start_button.instate(["disabled"]))

    def test_seed11_capacity_window_stays_idle_and_opens_its_capacity_report(self):
        plan = self.plan | dict(run_mode="seed11_capacity", seeds=[11], jobs=["v7-11"], order=["v7-11"])
        (self.path / "protocol.json").write_text(json.dumps(plan))
        with patch("subprocess.Popen") as start:
            campaign = window.Campaign(self.path)
            view = window.Console(self.root, campaign)
            self.assertEqual(campaign.order, ["v7-11"])
            self.assertIn("种子 11", campaign.window_title)
            self.assertIn("20 线程", campaign.description())
            self.assertIn("0 / 1", view.text["job"].get())
            self.assertEqual(view.result_button.cget("text"), "查看容量报告")
            self.assertEqual(campaign.result, self.path / "capacity/summary.json")
            self.assertEqual(campaign.report, self.path / "capacity/结果.txt")
            self.assertTrue(view.start_button.instate(["!disabled"]))
            start.assert_not_called()
        (self.path / "protocol.json").write_text(json.dumps(plan | dict(seeds=[11, 22, 33])))
        with self.assertRaises(ValueError):
            window.Campaign(self.path)

    def test_explicit_manual_resume_from_completed_checkpoint(self):
        (self.runtime / "status.json").write_text(json.dumps(
            dict(state="stopped", resumable=True, jobs_completed=1, current_seed=22, iteration=7000000)))
        view = window.Console(self.root, window.Campaign(self.path))
        self.assertTrue(view.start_button.instate(["!disabled"]))
        self.assertIn("继续", view.start_button.cget("text"))

    def test_capacity_pause_does_not_offer_to_restart_with_the_same_limit(self):
        (self.runtime / "status.json").write_text(json.dumps(dict(
            state="stopped", phase="capacity", resumable=True, jobs_completed=0, current_seed=11,
            iteration=512, message="本批已存档")))
        view = window.Console(self.root, window.Campaign(self.path))
        self.assertTrue(view.start_button.instate(["disabled"]))

    def test_pid_reused_after_crash_allows_manual_recovery_only_before_evaluation(self):
        (self.runtime / "status.json").write_text(json.dumps(
            dict(state="training", jobs_completed=0, current_seed=11, iteration=1234567,
                 worker_pid=os.getpid(), worker_create_time=1)))
        view = window.Console(self.root, window.Campaign(self.path))
        self.assertTrue(view.start_button.instate(["!disabled"]))
        self.assertIn("继续", view.start_button.cget("text"))
        (self.runtime / "evaluation-claimed.json").write_text("{}")
        view.refresh()
        self.assertTrue(view.start_button.instate(["disabled"]))

    def test_refuses_old_six_arm_plan(self):
        (self.path / "protocol.json").write_text(json.dumps(dict(
            seeds=[11,22,33], threads=20, cpu_budget_seconds=72000, iteration_ceiling=100_000_000)))
        with self.assertRaises(ValueError):
            window.Campaign(self.path)
