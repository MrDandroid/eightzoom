"""Bounded headroom continuation fixtures with no production model access."""

import importlib
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import psutil

from . import jobs


def worker():
    try:
        return importlib.import_module(".headroom_resume", __package__)
    except ModuleNotFoundError as error:
        if error.name == f"{__package__}.headroom_resume":
            raise AssertionError("headroom continuation worker is missing") from error
        raise


def sample(when, ram=10_500_000_000, disk=500 * 1024**3):
    return dict(monotonic=when, epoch=1000 + when, available_ram=ram,
                free_e=disk, cpu_seconds=0, rss=8_000_000, status="waiting")


class HeadroomWindow(unittest.TestCase):
    def test_continuous_window_requires_full_thirty_seconds(self):
        window = worker().HeadroomWindow()
        for when in range(0, 30, 5):
            self.assertFalse(window.observe(sample(when)))
        self.assertTrue(window.observe(sample(30)))
        self.assertEqual(window.samples, [sample(when) for when in range(0, 31, 5)])

    def test_low_ram_resets_entire_window(self):
        window = worker().HeadroomWindow()
        for when in range(0, 25, 5):
            self.assertFalse(window.observe(sample(when)))
        self.assertFalse(window.observe(sample(25, ram=10_499_999_999)))
        for when in range(30, 60, 5):
            self.assertFalse(window.observe(sample(when)))
        self.assertTrue(window.observe(sample(60)))
        self.assertEqual(window.samples[0]["monotonic"], 30)

    def test_gap_over_eight_seconds_resets_entire_window(self):
        window = worker().HeadroomWindow()
        for when in (0, 5, 10, 15, 20, 28, 33):
            ready = window.observe(sample(when))
        self.assertTrue(ready)
        self.assertFalse(window.observe(sample(42)))
        self.assertEqual(window.samples, [sample(42)])


class Waiting(unittest.TestCase):
    def test_stop_during_wait_never_hands_off(self):
        self.check_wait("stop_requested", request_stop=True)

    def test_wait_timeout_never_hands_off(self):
        self.check_wait("wait_timeout", request_stop=False)

    def check_wait(self, expected, request_stop):
        h = worker()
        with tempfile.TemporaryDirectory() as tmp:
            watch = Path(tmp) / "watch"
            watch.mkdir()
            clock = 0.0

            def sleep(duration):
                nonlocal clock
                clock += duration
                if request_stop:
                    (watch / "STOP").touch()

            with patch.object(h.time, "monotonic", side_effect=lambda: clock), \
                 patch.object(h.time, "sleep", side_effect=sleep):
                reason, accepted = h.wait_for_headroom(watch, 12, lambda: sample(clock))
            self.assertEqual(reason, expected)
            self.assertEqual(accepted, [])
            self.assertFalse((watch / "READY.json").exists())
            self.assertLessEqual(clock, .5 if request_stop else 12)

    def test_watch_directory_cannot_be_reused(self):
        h = worker()
        with tempfile.TemporaryDirectory() as tmp:
            watch = Path(tmp)
            (watch / "status.json").write_text("original")
            with self.assertRaises(FileExistsError):
                h.watch(watch)
            self.assertEqual((watch / "status.json").read_text(), "original")


class ReadyProof(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.watch = Path(tmp.name)
        self.h = worker()
        self.paths = {
            name: self.watch / name
            for name in ("freeze", "attempt1", "controller", "executable", "helper")
        }
        for name, path in self.paths.items():
            path.write_text(name)
        self.coordinator = dict(pid=123, created_epoch=912.0)
        self.samples = [sample(when) for when in range(0, 31, 5)]
        self.h.write_ready(self.watch, self.samples, self.paths, self.coordinator,
                           active_deadline=110, now_epoch=1030.5, now_monotonic=30.5)

    def validate(self, epoch=1032, monotonic=32):
        return self.h.validate_ready(self.watch, self.paths, self.coordinator,
                                     now_epoch=epoch, now_monotonic=monotonic)

    def test_fresh_bound_proof_preserves_full_samples_and_original_runtime(self):
        ready = self.validate()
        self.assertEqual(ready["samples"], self.samples)
        self.assertEqual(ready["runtime_environment"], {
            "ZOOM8_THREADS": "1", "RAYON_NUM_THREADS": "1", "ZOOM8_STORE_GB": "4.45",
            "ZOOM8_INDEX_GB": "2.60", "ZOOM8_ARENA_GB": "1.85",
            "ZOOM8_INDEX_GUARD_PCT": "80",
        })
        with self.assertRaises(FileExistsError):
            self.h.write_ready(self.watch, self.samples, self.paths, self.coordinator,
                               active_deadline=110, now_epoch=1030.5, now_monotonic=30.5)

    def test_corrupted_and_stale_proofs_are_rejected(self):
        with self.assertRaises(self.h.ResumeBlocked):
            self.validate(epoch=1039, monotonic=39)
        ready = self.watch / "READY.json"
        proof = json.loads(ready.read_bytes())
        proof["samples"][2]["available_ram"] = 10_400_000_000
        ready.write_text(json.dumps(proof))
        with self.assertRaises(self.h.ResumeBlocked):
            self.validate()
        ready.write_text("{")
        with self.assertRaises(self.h.ResumeBlocked):
            self.validate()

    def test_replaced_binary_or_controller_rejects_original_proof(self):
        for name in ("executable", "controller"):
            with self.subTest(name=name):
                self.paths[name].write_text("replacement")
                with self.assertRaises(self.h.ResumeBlocked):
                    self.validate()
                self.paths[name].write_text(name)


class RetryEligibility(unittest.TestCase):
    def test_requires_failed_ram_guard_attempt(self):
        h = worker()
        for reason in (None, "bounded_job_time", "E_free_below500GiB"):
            with self.subTest(reason=reason):
                with self.assertRaises(h.ResumeBlocked):
                    h.require_ram_failure(dict(stop_reason=reason, exit_code=15))
        with self.assertRaises(h.ResumeBlocked):
            h.require_ram_failure(dict(stop_reason="available_ram_below4GiB", exit_code=0))
        h.require_ram_failure(dict(stop_reason="available_ram_below4GiB", exit_code=15))

    def test_existing_or_partially_logged_second_attempt_prevents_relaunch(self):
        h = worker()
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            for name in ("result.json", "stdout.log"):
                marker = logs / f"train-11-1000000-attempt2.{name}"
                marker.touch()
                with self.assertRaises(h.ResumeBlocked):
                    h.retry_required(750_000, logs)
                self.assertFalse(h.retry_required(1_000_000, logs))
                marker.unlink()
            self.assertTrue(h.retry_required(750_000, logs))


class FrozenContinuation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.h = worker()
        root = Path(tmp.name)
        self.watch = root / "watch"
        self.watch.mkdir()
        self.logs = root / "logs"
        self.logs.mkdir()
        self.run = root / "training" / "seed-11"
        self.config = root / "seed-11-config.json"
        self.ready = dict(active_deadline_monotonic=100, coordinator={"pid": 123})
        self.checkpoint = 750_000
        self.runtime_ends = {"resource_halt": False, "store_full": False}
        self.main_called = False
        self.command = None
        self.train_spent = 1740
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.multiple(
            self.h.rc, ROOT=root, RUNS=self.run.parent, LOGS=self.logs, EXE=root / "fake.exe",
            train_seconds=lambda: self.train_spent, job_wall=lambda: 100, prepare=lambda: {11: self.config},
            space=self.check_space, main=self.main, execute=self.execute,
        ))
        stack.enter_context(patch.multiple(
            self.h, validate_frozen=lambda *_: None, latest=lambda _: (self.checkpoint, None),
            verify_completion=lambda: None,
        ))
        stack.enter_context(patch.object(self.h.time, "monotonic", return_value=50))
        stack.enter_context(patch.object(self.h.psutil, "disk_usage", return_value=SimpleNamespace(free=600 * 1024**3)))
        self.ram = stack.enter_context(patch.object(
            self.h.psutil, "virtual_memory", return_value=SimpleNamespace(available=10_500_000_000)))

    def check_space(self, reserve):
        self.assertEqual(reserve, 6_300_000_000)

    def execute(self, name, command, seconds, environment):
        self.command = (name, command, seconds, environment)
        (self.logs / f"{name}.stdout.log").write_text(json.dumps(self.runtime_ends))
        self.checkpoint = 1_000_000

    def main(self):
        self.main_called = True

    def test_attempt2_obeys_smaller_wall_and_calls_original_main_after_commit(self):
        self.h.continue_frozen(self.watch, self.ready, {})
        self.assertTrue(self.main_called)
        self.assertEqual(
            self.command,
            ("train-11-1000000-attempt2",
             [self.h.rc.EXE, "train", self.config, self.run, "1000000", "40"],
             50, self.h.rc.RUNTIME),
        )

    def test_seed11_already_complete_skips_retry_even_with_no_training_time(self):
        self.checkpoint = 1_000_000
        self.train_spent = 1800
        self.h.continue_frozen(self.watch, self.ready, {})
        self.assertTrue(self.main_called)
        self.assertIsNone(self.command)

    def test_ram_drift_after_preparation_prevents_handoff(self):
        self.ram.side_effect = [SimpleNamespace(available=10_500_000_000),
                                SimpleNamespace(available=10_499_999_999)]
        with self.assertRaisesRegex(self.h.ResumeBlocked, "RAM fell below"):
            self.h.continue_frozen(self.watch, self.ready, {})
        self.assertIsNone(self.command)
        self.assertFalse((self.watch / "ACTIVE.json").exists())

    def test_ram_drift_in_original_execute_blocks_training_spawn(self):
        spawned = self.watch / "tiny-process-spawned"

        def execute(*_args):
            self.ram.return_value = SimpleNamespace(available=10_499_999_999)
            proc = jobs.subprocess.Popen([
                sys.executable, "-c",
                "from pathlib import Path; import sys; Path(sys.argv[1]).touch()",
                str(spawned),
            ])
            proc.wait(timeout=5)
            self.execute(*_args)

        with patch.object(self.h.rc, "execute", side_effect=execute):
            with self.assertRaisesRegex(self.h.ResumeBlocked, "RAM fell below"):
                self.h.continue_frozen(self.watch, self.ready, {})
        self.assertFalse(spawned.exists())
        self.assertFalse(self.main_called)
        self.assertTrue((self.h.rc.ROOT / "continuation-headroom-resume.claim.json").is_file())

    def test_attempt2_halt_leaves_claim_and_cannot_enter_original_main(self):
        self.runtime_ends["resource_halt"] = True
        with self.assertRaisesRegex(self.h.ResumeBlocked, "resource or store halt"):
            self.h.continue_frozen(self.watch, self.ready, {})
        self.assertFalse(self.main_called)
        self.assertTrue((self.h.rc.ROOT / "continuation-headroom-resume.claim.json").is_file())
        with self.assertRaisesRegex(self.h.ResumeBlocked, "already claimed"):
            self.h.continue_frozen(self.watch, self.ready, {})
        self.assertFalse(self.main_called)


class OwnedHiddenProcess(unittest.TestCase):
    def test_wrapper_monitor_failure_stops_its_real_owned_tree(self):
        h = worker()
        real_job = jobs.job
        process_tree = jobs.ProcessTree
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            marker = directory / "fixture.pid"
            script = (
                "import os, subprocess, sys, time; from pathlib import Path; "
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
            )
            owned = []

            def launch_fixture(name, _command, **kwargs):
                return real_job(name, [sys.executable, "-c", script, marker], **kwargs)

            def fail_monitor(_drive):
                deadline = time.monotonic() + 5
                pid = ""
                while not pid and time.monotonic() < deadline:
                    if marker.exists():
                        pid = marker.read_text()
                    if not pid:
                        time.sleep(.01)
                self.assertTrue(pid, "owned fixture did not start")
                root = psutil.Process(int(pid))
                while root.ppid() != os.getpid():
                    root = root.parent()
                owned.extend(root.children(recursive=True) + [root])
                self.assertGreaterEqual(len(owned), 2)
                raise OSError("injected wrapper monitor failure")

            try:
                with patch.object(jobs, "job", side_effect=launch_fixture), \
                     patch.object(jobs.psutil, "disk_usage", side_effect=fail_monitor):
                    with self.assertRaisesRegex(OSError, "injected wrapper monitor failure"):
                        h.wrapper_job(directory, time.monotonic() + 8, 8)
                self.assertFalse([p.pid for p in owned if process_tree.live(p)])
            finally:
                # Keep the test fixture contained even when the regression is present.
                for process in owned:
                    if process_tree.live(process):
                        try:
                            process.kill()
                        except psutil.NoSuchProcess:
                            pass
                psutil.wait_procs(owned, timeout=2)

    def test_private_worker_identifies_actual_coordinator_through_windows_venv(self):
        h = worker()
        owner = psutil.Process()
        script = (
            "import json; "
            "from verification.zoom8_selfplay.headroom_resume import coordinator_identity; "
            "print(json.dumps(coordinator_identity()))"
        )
        with h.hidden_jobs():
            proc = jobs.subprocess.Popen([sys.executable, "-c", script],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, stderr = proc.communicate(timeout=5)
        self.assertEqual(proc.returncode, 0, stderr.decode())
        self.assertEqual(json.loads(stdout), dict(pid=owner.pid, created_epoch=owner.create_time()))

    def test_owned_monitor_accepts_hidden_popen(self):
        h = worker()
        with h.hidden_jobs():
            proc = jobs.subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            try:
                tree = jobs.ProcessTree(proc)
                self.assertEqual(tree.root_identity[0], proc.pid)
                tree.stop()
                proc.wait(timeout=5)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
        self.assertIs(jobs.subprocess, subprocess)


if __name__ == "__main__":
    unittest.main()
