"""Opt-in small live attempt2 collector contract check (1MiB fixture)."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


@unittest.skipUnless(os.environ.get('EIGHTZOOM_ETW_LIVE') == '1', 'requires administrator Windows live probe')
class Attempt2Tests(unittest.TestCase):
    def test_delayed_target_ack_full_object_capture_and_final_drain(self):
        with tempfile.TemporaryDirectory(prefix='etw-attempt2-test-') as tmp:
            root = Path(tmp)
            output, ready, stop, pid = [root / x for x in ('events.jsonl', 'ready.json', 'ETW_STOP', 'target.json')]
            fixture = root / 'probe.bin'
            process = subprocess.Popen([sys.executable, '-m', 'verification.sharingan_overram.etw_attempt2',
                                        '--pid-file', str(pid), '--output', str(output), '--stop', str(stop),
                                        '--ready', str(ready), '--interval', '1'], stderr=subprocess.PIPE, text=True)
            try:
                def wait_for(predicate):
                    deadline = time.monotonic() + 6
                    while time.monotonic() < deadline:
                        if ready.exists():
                            state = json.loads(ready.read_text())
                            if predicate(state):
                                return state
                        if process.poll() is not None:
                            self.fail(process.communicate()[1])
                        time.sleep(0.025)
                    self.fail('ready timeout')
                waiting = wait_for(lambda x: x.get('state') == 'waiting_target')
                self.assertFalse(waiting['session_running'])
                pid.write_text(json.dumps({'pid': os.getpid(), 'thread_id': ctypes.windll.kernel32.GetCurrentThreadId(),
                                           'path': str(fixture)}))
                running = wait_for(lambda x: x.get('session_running') and x.get('target_pid') == os.getpid())
                self.assertEqual(len(running['source_sha256']), 3)
                with fixture.open('wb') as stream:
                    stream.write(b'x' * 1048576)
                    stream.flush()
                    os.fsync(stream.fileno())
                time.sleep(2)
            finally:
                stop.touch()
                _, error = process.communicate(timeout=15)
            self.assertEqual(process.returncode, 0, error)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(rows[0]['kind'], 'start')
            final = rows[-1]
            self.assertEqual(final['kind'], 'final')
            self.assertEqual(final['trace']['events_lost'], 0)
            self.assertEqual(final['trace']['realtime_buffers_lost'], 0)
            self.assertEqual(final['trace']['callback_errors'], 0)
            self.assertEqual(final['trace']['process_trace_status'], 0)
            self.assertEqual(final['joined_counts']['target_file.disk_write_bytes'], 1048576)
            self.assertEqual(sum(obj['counts'].get('disk_write_bytes', 0) for obj in final['target_objects']
                                 if obj['category'] == 'target_file'), 1048576)
            self.assertFalse(json.loads(ready.read_text())['session_running'])
            print(json.dumps({'attempt2_live': 'PASS', 'trace': final['trace'],
                              'joined_target_disk_write_bytes': final['joined_counts']['target_file.disk_write_bytes'],
                              'telemetry_bytes': output.stat().st_size}))


if __name__ == '__main__':
    unittest.main()
