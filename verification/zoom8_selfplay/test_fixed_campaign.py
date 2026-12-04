import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from . import fixed_campaign as campaign
except ImportError:
    campaign = None


class FixedTrainingWindow(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(campaign, "fixed desktop campaign is unavailable")
        self.folder = tempfile.TemporaryDirectory(dir=campaign.GENERATED)
        self.addCleanup(self.folder.cleanup)
        self.job = campaign.Campaign(Path(self.folder.name) / "fresh", planned=256,
                                     seeds=(711, 712), store_gb=0.12)

    def wait(self, test, timeout=90):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            obs = self.job.status()
            if test(obs):
                return obs
            if obs["state"] == "error":
                self.fail(str(obs))
            time.sleep(.1)
        self.fail(str(self.job.status()))

    def test_idle_is_read_only_and_old_training_is_protected(self):
        self.assertEqual(self.job.status()["state"], "idle")
        self.assertFalse(self.job.root.exists())
        with patch.object(campaign.live_training, "active_run", return_value=Path("old")):
            with self.assertRaises(ValueError):
                self.job.launch(1)
        self.assertFalse(self.job.status()["active"])

    def test_status_retries_a_temporarily_locked_checkpoint_marker(self):
        with patch.object(campaign.mixed_run, "latest",
                          side_effect=[PermissionError("temporarily locked"), (23, {})]):
            self.assertEqual(self.job.status()["saved_iteration"], 23)

    def test_speed_tracks_published_progress_across_duplicate_polls_and_stalls(self):
        status = dict(state="training", pid=4, created=1, seed=711, stage_start_ns=3)
        with patch.object(self.job, "_read", return_value=status), \
             patch.object(self.job, "_saved", return_value=0), \
             patch.object(campaign, "_alive", return_value=True), \
             patch.object(campaign, "_native_iteration") as counter, \
             patch.object(campaign.time, "monotonic") as clock:
            def at(t, iteration):
                counter.return_value, clock.return_value = iteration, t
                return self.job.status()

            self.assertIsNone(at(0, 100)["speed"])
            self.assertIsNone(at(1.5, 100)["speed"])
            self.assertEqual(at(3, 130)["speed"], 10.)
            self.assertEqual(at(4.5, 130)["speed"], 10.)
            self.assertEqual(at(6, 190)["speed"], 15.)
            self.assertEqual(at(7.5, 190)["speed"], 15.)
            for t in (9, 12, 15, 18, 21):
                result = at(t, 190 + (t-6)*30)
            self.assertEqual(result["speed"], 30.)
            stalled = at(42, 640)
            self.assertIsNone(stalled["speed"])
            self.assertEqual(stalled["progress_wait_seconds"], 21)
            self.assertIsNone(at(43, 670)["speed"])
            self.assertEqual(at(46, 700)["speed"], 10.)
            t = 49
            for key, value in (("stage_start_ns", 6), ("seed", 712), ("pid", 5)):
                status[key] = value
                self.assertIsNone(at(t, 1000)["speed"])
                self.assertEqual(at(t + 3, 1030)["speed"], 10.)
                t += 6
            self.assertIsNone(at(t, 990)["speed"])
            self.assertEqual(at(t + 3, 1020)["speed"], 10.)
            status["state"] = "saving"
            self.assertIsNone(at(t + 6, 1050)["speed"])
            status["state"] = "training"
            self.assertIsNone(at(t + 9, 1080)["speed"])

    def test_never_adopts_an_existing_experiment_directory(self):
        self.job.root.mkdir()
        old=self.job.root/"seed-711"
        old.mkdir()
        legacy_marker=old/"STOP"
        legacy_marker.write_text("archived")
        with self.assertRaisesRegex(ValueError,"已有"):
            self.job.launch(1)
        self.assertEqual(legacy_marker.read_text(),"archived")
        self.assertFalse(self.job.state_file.exists())

    def test_duplicate_windows_stop_and_resume_export_all_stages(self):
        self.job.launch(1)
        other = campaign.Campaign(self.job.root, planned=256, seeds=(711,712), store_gb=.12)
        pid = self.job.status()["pid"]
        other.launch(1)
        self.assertEqual(other.status()["pid"], pid)
        other.request_stop()
        stop = self.wait(lambda s: not s["active"] and s["state"] == "stopped")
        self.assertLess(stop["completed_seeds"], 2)
        self.job.launch(1)
        done = self.wait(lambda s: not s["active"] and s["state"] == "complete")
        self.assertEqual((done["iteration"], done["saved_iteration"],done["completed_seeds"]), (256,256,2))
        self.assertGreater(done["disk_bytes"], 1000)
        self.assertGreater(done["disk_free_bytes"], 0)
        for seed in (711,712):
            directory=self.job.root/f"seed-{seed}"
            cfg=json.loads((directory/"setup.json").read_text())
            self.assertEqual(cfg["game"]["stacks"], [40000]*8)
            self.assertEqual(cfg["planned_iterations"],256)
            for target in (64,128,256):
                export=directory/"exports"/str(target)/"policy.bin"
                side=json.loads(Path(str(export)+".export.json").read_text())
                self.assertEqual((side["seed"], side["iteration"],side["mode"]), (seed,target,"average_or_uniform"))
        stamp = (self.job.root/"seed-711/exports/64/policy.bin").stat().st_mtime_ns
        self.job.launch(1)
        self.assertFalse(self.job.status()["active"])
        self.assertEqual((self.job.root/"seed-711/exports/64/policy.bin").stat().st_mtime_ns,stamp)

    def test_resource_messages_preserve_recorded_ram_disk_and_table_reasons(self):
        from .mixed_run import GIB
        sample={"stop_reason":"save_before_resource_floor","min_available_ram_bytes":22*GIB,
                "min_free_disk_bytes":51*GIB,"iteration":1113}
        self.assertIn("磁盘",campaign._reason(sample))
        sample.update(stop_reason="resource_floor",min_available_ram_bytes=3*GIB,min_free_disk_bytes=61*GIB)
        self.assertIn("内存",campaign._reason(sample))
        sample.update(stop_reason="trainer_capacity",min_available_ram_bytes=17*GIB)
        self.assertIn("策略表",campaign._reason(sample))

    def test_actual_progress_and_graceful_stop_have_durable_nonzero_iteration(self):
        self.job = campaign.Campaign(self.job.root, planned=524288, seeds=(713,), store_gb=.45)
        self.job.launch(1)
        observed = self.wait(lambda s: s["state"]=="training" and 0<s["iteration"]<131072)
        self.job.request_stop()
        stopped = self.wait(lambda s: not s["active"] and s["state"]=="stopped")
        self.assertGreaterEqual(stopped["saved_iteration"], observed["iteration"])
        self.assertLess(stopped["saved_iteration"],131072)
        self.assertEqual(stopped["saved_iteration"],stopped["iteration"])
        self.job.launch(1)
        self.wait(lambda s: s["iteration"] > stopped["saved_iteration"])
        self.job.request_stop()
        later=self.wait(lambda s: not s["active"] and s["state"]=="stopped")
        self.assertGreater(later["saved_iteration"],stopped["saved_iteration"])


if __name__ == "__main__":
    unittest.main()
