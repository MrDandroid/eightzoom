import struct
import unittest
import os
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from verification.sharingan_overram.etw import Aggregate, DISK, FILE, FAULT, THREAD


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.a = Aggregate()
        self.a.set_target(123, 456, r'\Device\HarddiskVolume9\data\test.plcp')

    def event(self, provider, opcode, data, version=2, tid=900, pid=4):
        self.a.event(provider, opcode, version, 8, tid, pid, data)

    def name(self, obj, name):
        self.event(FILE, 0, struct.pack('<Q', obj) + name.encode('utf-16le') + b'\0\0')

    def disk(self, obj, issuing, flags=2):
        self.event(DISK, 10, struct.pack('<IIIIqQQQI', 3, flags, 4096, 0, 1234, obj, 88, 0, issuing), version=3)

    def test_paging_irp_file_target_is_not_process_proof(self):
        self.name(77, r'\Device\HarddiskVolume9\data\test.plcp')
        self.disk(77, 900)
        c = self.a.snapshot()['counts']
        self.assertEqual(c['disk.read.target_file.bytes'], 4096)
        self.assertEqual(c.get('disk.read.target_process.bytes', 0), 0)
        self.assertEqual(c['disk.read.paging_irp.bytes'], 4096)

    def test_issuing_thread_not_completion_header(self):
        self.disk(77, 456)
        self.assertEqual(self.a.snapshot()['counts']['disk.read.target_process.bytes'], 4096)

    def test_hardfault_uses_payload_tid_and_exact_file(self):
        self.name(77, r'\Device\HarddiskVolume9\data\test.plcp')
        self.event(FAULT, 32, struct.pack('<QQQQII', 0, 0, 0, 77, 456, 8192))
        c = self.a.snapshot()['counts']
        self.assertEqual(c['hardfault.target_process.target_file.events'], 1)
        self.assertEqual(c.get('hardfault.target_process.pagefile.events', 0), 0)

    def test_pagefile_unknown_and_thread_reuse(self):
        self.name(77, r'\Device\HarddiskVolume1\pagefile.sys')
        self.event(THREAD, 1, struct.pack('<II', 999, 456), version=3)
        self.disk(77, 456)
        c = self.a.snapshot()['counts']
        self.assertEqual(c['disk.read.pagefile.bytes'], 4096)
        self.assertEqual(c.get('disk.read.target_process.bytes', 0), 0)

    def test_unsupported_version_is_reported(self):
        self.event(DISK, 10, b'\0' * 100, version=99)
        self.assertEqual(self.a.snapshot()['counts']['decode_unsupported.events'], 1)

    def test_unknown_file_stays_unknown_and_no_completion_process_fallback(self):
        self.event(DISK, 10, struct.pack('<IIIIqQQQ', 3, 0, 4096, 0, 0, 77, 88, 0),
                   version=2, tid=456, pid=123)
        c = self.a.snapshot()['counts']
        self.assertEqual(c['disk.read.unknown_process.unknown_file.bytes'], 4096)
        self.assertEqual(c.get('disk.read.target_process.bytes', 0), 0)

    def test_v3_init_payload_thread_then_v2_completion(self):
        self.event(DISK, 12, struct.pack('<QI', 88, 456), version=3)
        self.event(DISK, 10, struct.pack('<IIIIqQQQ', 3, 0, 4096, 0, 0, 77, 88, 0), version=2)
        self.assertEqual(self.a.snapshot()['counts']['disk.read.target_process.bytes'], 4096)


@unittest.skipUnless(os.environ.get('EIGHTZOOM_ETW_LIVE') == '1', 'opt-in Windows administrator live probe')
class LiveTests(unittest.TestCase):
    def test_cli_start_target_ack_disk_write_and_own_stop(self):
        with tempfile.TemporaryDirectory(prefix='eightzoom-etw-test-') as tmp:
            root = Path(tmp)
            output, ready, stop, pid = [root / x for x in ('events.jsonl', 'ready.json', 'STOP', 'target.json')]
            target = root / 'probe.bin'
            command = [sys.executable, '-m', 'verification.sharingan_overram.etw',
                       '--pid-file', str(pid), '--output', str(output), '--stop-file', str(stop),
                       '--ready-file', str(ready), '--interval', '1']
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                def wait_ready(predicate):
                    end = time.monotonic() + 6
                    while time.monotonic() < end:
                        if ready.exists() and predicate(json.loads(ready.read_text())):
                            return
                        if process.poll() is not None:
                            self.fail('collector exited: ' + process.communicate()[1])
                        time.sleep(0.05)
                    self.fail('ready acknowledgement timeout')
                wait_ready(lambda x: x.get('session_running') is True)
                pid.write_text(json.dumps({'pid': os.getpid(),
                                           'thread_id': ctypes.windll.kernel32.GetCurrentThreadId(),
                                           'path': str(target)}))
                wait_ready(lambda x: x.get('target_pid') == os.getpid())
                with target.open('wb') as stream:
                    stream.write(b'x' * 1048576)
                    stream.flush()
                    os.fsync(stream.fileno())
                time.sleep(3)
            finally:
                stop.touch()
                stdout, stderr = process.communicate(timeout=15)
            self.assertEqual(process.returncode, 0, stderr)
            final = json.loads(output.read_text().splitlines()[-1])
            self.assertEqual(final['kind'], 'final')
            self.assertEqual(final['trace']['process_trace_status'], 0)
            self.assertEqual(final['trace']['events_lost'], 0)
            self.assertEqual(final['trace']['callback_errors'], 0)
            self.assertEqual(final['counts']['disk.write.target_process.target_file.bytes'], 1048576)
            self.assertFalse(json.loads(ready.read_text())['session_running'])
            print(json.dumps({'live_etw_probe': 'PASS', 'trace': final['trace'],
                              'target_disk_write_bytes': final['counts']['disk.write.target_process.target_file.bytes'],
                              'session_name': final['session_name'], 'telemetry_bytes': output.stat().st_size}))


if __name__ == '__main__':
    unittest.main()
