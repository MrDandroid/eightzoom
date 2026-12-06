import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import measure_bounded_checkpoint as pilot


class BoundedJobTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "result.json"

    def run_child(self, code, cap_mib=160):
        return pilot.run(self.out, self.root, self.root, cap_mib, [
            sys._base_executable, "-I", "-c", code])

    def test_phases_and_fresh_outputs(self):
        code = ("import time; print('{\"phase\":\"save\"}', flush=True); "
                "x=bytearray(12*1024*1024); time.sleep(.4)")
        result = self.run_child(code)
        self.assertTrue(result["passed"], result)
        self.assertGreater(result["phases"]["save"]["sample_count"], 0)
        self.assertGreater(result["peak_job_commit_bytes"], 12*1024**2)
        self.assertGreater(result["min_available_ram_bytes"], 0)
        self.assertGreater(result["peak_working_set_bytes"], 0)
        self.assertEqual(result, json.loads(self.out.read_text(encoding="utf8")))
        with self.assertRaises(FileExistsError):
            self.run_child(code)

    def test_kernel_denies_excess_private_allocation(self):
        code = ("import sys\ntry: x=bytearray(160*1024*1024)\n"
                "except MemoryError: sys.exit(17)\nsys.exit(0)")
        result = self.run_child(code, cap_mib=64)
        self.assertFalse(result["passed"])
        self.assertEqual(result["child_returncode"], 17, result)
        self.assertLessEqual(result["peak_job_commit_bytes"], 64*1024**2)

    def test_guard_prevents_start_without_real_memory_pressure(self):
        with patch.object(pilot, "available", return_value=(5*pilot.GIB, 70*pilot.GIB)):
            result = self.run_child("raise AssertionError('must not run')")
        self.assertIsNone(result["child_returncode"])
        self.assertEqual(result["stop_reason"], "ram_headroom")

    def test_running_child_is_stopped_when_disk_headroom_disappears(self):
        healthy = (8*pilot.GIB, 51*pilot.GIB)
        low_disk = (8*pilot.GIB, 50*pilot.GIB)
        with patch.object(pilot, "available", side_effect=(healthy, healthy, low_disk)):
            result = self.run_child("import time; time.sleep(60)")
        self.assertEqual(result["stop_reason"], "disk_floor", result)
        self.assertNotEqual(result["child_returncode"], 0)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
