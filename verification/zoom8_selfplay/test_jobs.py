"""Small owned process trees only; never invokes the campaign or E: resource guards."""
import json
import subprocess
import sys
import time
import unittest

import psutil
from . import jobs


class ProcessTreeMonitoring(unittest.TestCase):
    def launch(self):
        child = (
            'import time; memory=bytearray(24*1024*1024); '
            'stop=time.monotonic()+.4\n'
            'while time.monotonic()<stop: sum(range(1000))\n'
            'time.sleep(30)'
        )
        parent = (
            'import subprocess,sys,time,json; '
            f'p=subprocess.Popen([sys.executable,"-c",{child!r}]); '
            'print(json.dumps({"child":p.pid}),flush=True); time.sleep(30)'
        )
        proc = subprocess.Popen([sys.executable, '-c', parent], stdout=subprocess.PIPE, text=True)
        child_pid = json.loads(proc.stdout.readline())['child']
        return proc, child_pid

    def cleanup(self, proc):
        # Test-fixture ownership is exactly this Popen and its descendants.
        try:
            descendants = psutil.Process(proc.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            descendants = []
        for process in descendants:
            try: process.kill()
            except psutil.NoSuchProcess: pass
        if proc.poll() is None: proc.kill()
        proc.wait(timeout=5)
        if proc.stdout: proc.stdout.close()

    def test_layered_cpu_memory_visible_and_departed_child_cpu_retained(self):
        proc, child_pid = self.launch()
        try:
            tree = jobs.ProcessTree(proc)
            deadline = time.monotonic() + 5
            while True:
                measured = tree.sample()
                if measured['cpu_seconds'] > measured['root_cpu_seconds'] + .08:
                    break
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.03)
            self.assertGreaterEqual(measured['live_processes'], 2)
            self.assertGreater(measured['rss'], measured['root_rss'] + 16 * 1024**2)
            self.assertGreaterEqual(measured['largest_process_rss'], 24 * 1024**2)
            self.assertEqual(measured['metric_scope'], 'owned_process_tree')
            self.assertTrue(measured['rss_shared_pages_may_be_counted_multiple_times'])
            child = psutil.Process(child_pid)
            child.kill()
            child.wait(timeout=5)
            after = tree.sample()
            self.assertGreaterEqual(after['cpu_seconds'], measured['cpu_seconds'])
            self.assertLess(after['rss'], measured['rss'])
        finally:
            self.cleanup(proc)

    def test_stop_owned_tree_leaves_no_child_and_preserves_unrelated_process(self):
        proc, child_pid = self.launch()
        outsider = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            tree = jobs.ProcessTree(proc)
            tree.sample()
            child = psutil.Process(child_pid)
            tree.stop()
            proc.wait(timeout=5)
            deadline = time.monotonic() + 5
            while child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                self.assertLess(time.monotonic(), deadline, 'owned child survived resource stop')
                time.sleep(.03)
            self.assertIsNone(outsider.poll(), 'unrelated process must remain alive')
        finally:
            self.cleanup(proc)
            outsider.kill()
            outsider.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()
