import os
from pathlib import Path
import sys
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import controller as c
import window


class DiskRunTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.source = self.root / "source"
        self.source.mkdir()
        self.marker = dict(iteration=c.START, seed=11, infosets=143426056, slots=615752014,
                           checkpoint_sha256="fixture", rules=c.RULES)
        c.write(self.source / "complete.json", self.marker)
        c.write(self.run / "config.json", dict(seed=11, format=c.RULES, threads=20))
        (self.root / "bin").mkdir()
        (self.root / "bin/zoom8_mccfr.exe").touch()
        c.write(self.root / "protocol-ui.json", dict(source_checkpoint=str(self.source), buckets=str(self.source)))
        self.worker = c.Campaign(self.root)

    def release(self):
        dest = self.run / f"checkpoint-{c.START}"
        dest.mkdir()
        c.write(dest / "complete.json", self.marker)
        c.write(self.root / "restore-verification.json", dict(seed=11, iteration=c.START, passed=True,
                source_complete_sha256=self.worker.source_hash, source_sha256=self.marker["checkpoint_sha256"],
                verified_keys=self.marker["infosets"], verified_i32_counters=self.marker["slots"],
                street_totals_match=True,threads=20,training_iterations=0))

    def test_scope_and_boundaries(self):
        self.assertIsNone(c.guard_reason(4*c.GIB+1, 50*c.GIB+1))
        self.assertIn("内存", c.guard_reason(4*c.GIB, 100*c.GIB))
        self.assertIn("磁盘", c.guard_reason(7*c.GIB, 50*c.GIB))
        self.assertIn("核验", self.worker.status()["message"])
        self.assertFalse(self.worker.status()["ready"])
        self.release()
        self.assertTrue(self.worker.status()["ready"])
        self.assertEqual(self.worker.status()["iteration"], c.START)

    def test_growth_is_measured_on_actual_observations_and_not_volume_free_space(self):
        tracker = c.Growth(c.Point(c.START, 143426056, 6000000000))
        tracker.observe(c.Point(c.START+500000,143426056 + 750000,6_020_000_000))
        partial = tracker.metrics()
        self.assertEqual(partial["span"], 500000)
        self.assertEqual(partial["rows_per_million"], 1500000)
        self.assertEqual(partial["bytes_per_million"], 40000000)
        tracker.observe(c.Point(c.START+1000120, 145426296, 6_100_012_000))
        tracker.observe(c.Point(c.START+1000250, 145426399, 6_100_012_000))
        measured = tracker.metrics()
        self.assertAlmostEqual(measured["rows_per_million"],2e6)
        self.assertEqual(measured["span"], 1000120)
        self.assertEqual(measured["disk_delta"], 100012000)
        self.assertTrue(measured["complete_interval"])

    def test_hardlinks_accounted_once(self):
        (self.run / "x").write_bytes(b"x"*10000)
        initial = c.allocated(self.run)
        os.link(self.run / "x", self.run / "x.link")
        self.assertEqual(c.allocated(self.run), initial)

    def test_source_checkpoint_hardlinks_do_not_count_as_new_space(self):
        initial = c.allocated(self.run)
        (self.source / "frozen.bin").write_bytes(b"x"*16384)
        os.link(self.source / "frozen.bin", self.run / "frozen.bin")
        self.assertEqual(c.allocated(self.run), initial)

    def test_guard_prevents_launch_when_at_memory_limit(self):
        self.release()
        with patch.object(c,"available",return_value=(4*c.GIB,100*c.GIB)), patch.object(c.subprocess,"Popen") as popen:
            self.worker.train()
        popen.assert_not_called()
        self.assertEqual(self.worker.status()["state"],"stopped")
        self.assertIn("内存", self.worker.status()["message"])

    def test_different_restore_receipt_stays_disabled(self):
        self.release()
        receipt_path=self.root/"restore-verification.json"
        c.write(receipt_path, c.read(receipt_path) | dict(verified_i32_counters=1))
        self.assertFalse(self.worker.status()["ready"])

    def test_interrupted_worker_reports_actual_checkpoint_progress(self):
        self.release()
        c.write(self.worker.status_file,dict(state="training",pid=os.getpid(),birth=0,iteration=c.START+99999))
        status = self.worker.status()
        self.assertEqual(status["iteration"],c.START)
        self.assertTrue(status["ready"])

    def test_restoring_scratch_excluded_from_per_million_growth(self):
        self.release()
        fake = self.root / "growth.py"
        fake.write_text(
            "from pathlib import Path\nimport os,sys,json,time\n"
            "p=Path(sys.argv[1]); scratch=p/'working'; extra=p/'new'\n"
            "def say(**fields): print(json.dumps(fields),flush=True)\n"
            "say(phase='restoring',progress=760237,infosets=143426056)\n"
            "scratch.write_bytes(b'x'*65536); say(phase='restored',progress=760237,infosets=143426056)\n"
            "time.sleep(.15);extra.write_bytes(b'x'*4096);say(progress=1760237,infosets=144426056)\n"
            "time.sleep(.12);say(phase='saving',progress=1760237,infosets=144426056,reason='checkpoint')\n"
            "time.sleep(.12);say(progress=1760237,infosets=144426056)\n"
            "time.sleep(.15);m=p/'checkpoint-1760237';m.mkdir()\n"
            "(m/'complete.json').write_text(json.dumps(dict(iteration=1760237,seed=11,infosets=144426056,rules='zoom8-mixed-depth-v7')))\n"
            "scratch.unlink();say(finished_at=1760237,reason='disk_save_reserve')\n")
        states=[]
        real_write=c.write
        def capture(path,data):
            real_write(path,data)
            if path == self.worker.status_file:
                states.append((data["state"],data.get("stop_pending",False)))
        with (patch.object(c,"write",side_effect=capture), patch.object(c,"available",return_value=(8*c.GIB,90*c.GIB)), patch.object(c,"INTERVAL",.02),
              patch.object(self.worker,"command",return_value=[sys.executable,str(fake),str(self.run)])):
            self.worker.train()
        status=self.worker.status()
        self.assertEqual(status["iteration"],1760237)
        self.assertIn("预留", status["message"])
        self.assertEqual(status["growth"]["rows_per_million"],1000000)
        self.assertGreater(status["growth"]["bytes_per_million"],0)
        self.assertLess(status["growth"]["bytes_per_million"],65536)
        saving=states.index(("saving",False))
        self.assertIn(("training",False),states[saving+1:])

    def test_empty_window_does_not_launch_training(self):
        self.release()
        gui = tk.Tk()
        self.addCleanup(gui.destroy)
        gui.withdraw()
        with patch.object(self.worker,"launch") as launch:
            launch.return_value.poll.return_value = None
            launch.return_value.returncode = None
            view = window.Console(gui,self.worker)
            self.assertFalse(launch.called)
            self.assertIn("760,237", view.text["progress"].get())
            self.assertIn("300,000,000", view.text["progress"].get())
            self.assertTrue(view.start_button.instate(["!disabled"]))
            self.assertIn("等待", view.text["growth"].get())
            view.start()
            view.start()
            launch.assert_called_once()

    def test_supervisor_cooperative_stop_with_native_fixture(self):
        self.release()
        fake = self.root / "fake.py"
        fake.write_text(
            "from pathlib import Path\nimport sys,os,json,time\n"
            "p=Path(sys.argv[1]); s=Path(os.environ['ZOOM8_STOP_FILE'])\n"
            "print(json.dumps(dict(phase='restoring',progress=760237,infosets=143426056)),flush=True)\n"
            "print(json.dumps(dict(phase='restored',progress=760237,infosets=143426056)),flush=True)\n"
            "print(json.dumps(dict(progress=760749,infosets=143426060)),flush=True)\n"
            "while not s.exists(): time.sleep(.01)\n"
            "m=p/'checkpoint-760749';m.mkdir()\n"
            "(m/'complete.json').write_text(json.dumps(dict(iteration=760749,seed=11,infosets=143426060,rules='zoom8-mixed-depth-v7')))\n"
            "print(json.dumps(dict(finished_at=760749,reason='stop_file',resumable=True)),flush=True)\n")
        used = 0
        def measure(path):
            nonlocal used
            used += 1
            return (8*c.GIB, 75*c.GIB if used<4 else 50*c.GIB)
        with patch.object(c,"available",measure), patch.object(c,"INTERVAL",.04), patch.object(self.worker,"command",return_value=[sys.executable,str(fake),str(self.run)]):
            self.worker.train()
        state = self.worker.status()
        self.assertEqual(state["state"],"stopped")
        self.assertEqual(state["iteration"],760749)
        self.assertIn("磁盘",state["message"])

if __name__ == "__main__":
    unittest.main()
