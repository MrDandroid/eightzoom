"""Read-only training probe tests with a synthetic Linux procfs and run directory."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import probe
else:
    import probe


class SampleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.run = self.base / 'runs' / 'job'
        self.logs = self.base / 'logs'
        self.proc = self.base / 'proc'
        self.pid_dir = self.proc / '81'
        for directory in (self.run, self.logs, self.pid_dir):
            directory.mkdir(parents=True)
        self.log = self.logs / 'job.jsonl'
        self.log.touch()
        self.now = 1000.
        self.mono = 400.
        self.json(self.run / 'config.json', dict(seed=11, threads=4))
        self.receipt = dict(name='job', pid=81, supervisor_pid=73, phase='running',
                            target=3000, config_sha256='hash', environment={'ZOOM8_THREADS': '8'})
        self.json(self.logs / 'job.launch.json', self.receipt)
        self.state = dict(pid=81, supervisor_pid=73, phase='running', iteration=400, updated=990.)
        self.json(self.run / '.auto-capacity.json', self.state)
        self.marker(400)
        (self.proc / 'uptime').write_text('100.00 100.00')
        (self.proc / 'stat').write_text('cpu 100 0 0 100 10 0 0 0 60 0\nbtime 900\n')
        (self.proc / 'meminfo').write_text('MemTotal: 2048 kB\nMemAvailable: 1536 kB\n')
        self.command()
        self.stat()
        self.probe = probe.Probe('job', self.base, self.proc, ticks=100, page_size=4096)

    def json(self, path, obj):
        path.write_text(json.dumps(obj))

    def marker(self, iteration):
        directory = self.run / ('checkpoint-%d' % iteration)
        directory.mkdir()
        self.json(directory / 'complete.json', dict(iteration=iteration, seed=11, config_sha256='hash'))

    def event(self, row, when=None):
        with self.log.open('ab') as stream:
            stream.write(json.dumps(row).encode() + b'\n')
        when = self.now if when is None else when
        os.utime(str(self.log), (when, when))

    def command(self, run=None):
        cmd = ['/release/zoom8_mccfr', 'train-v7-timed', str(run or self.run), '3000']
        (self.pid_dir / 'cmdline').write_bytes(b'\0'.join(os.fsencode(arg) for arg in cmd) + b'\0')

    def stat(self, start=9000, cpu=20):
        # Fields 3..24 of /proc/PID/stat, including a space and parenthesis in comm.
        fields = ['0'] * 22
        fields[0], fields[1] = 'S', '73'
        fields[11], fields[19], fields[21] = str(cpu), str(start), '42'
        (self.pid_dir / 'stat').write_text('81 (trainer ) pool) ' + ' '.join(fields))

    def sample(self):
        with patch('time.monotonic', return_value=self.mono), patch('time.time', return_value=self.now):
            return self.probe.sample()

    def test_live_metadata_and_interval_counters(self):
        self.event(dict(progress=500, checkpointed=False, active_workers=4))
        result = self.sample()
        self.assertEqual(['training', 500, 11, 3000, 4, 8, 400, 10., 42*4096],
                         [result[k] for k in ('phase', 'iteration', 'seed', 'target', 'workers',
                          'max_workers', 'checkpoint_iteration', 'elapsed_s', 'rss_bytes')])
        self.assertIsNone(result['ips'])
        self.assertIsNone(result['cpu_pct'])
        self.mono += 5
        self.now += 5
        self.event(dict(progress=600, checkpointed=False, active_workers=8))
        self.stat(cpu=30)
        (self.proc / 'stat').write_text('cpu 150 0 0 150 10 0 0 0 100 0\n')
        result = self.sample()
        self.assertEqual((20., 50., 10., 512*1024), tuple(result[k] for k in
                         ('ips', 'cpu_pct', 'process_cpu_pct', 'mem_used_bytes')))
        self.assertNotIn('street_stats', result)

    def test_dynamic_batch_growth_and_long_window(self):
        self.event(dict(phase='restored', progress=400, runtime_batch=256))
        self.assertEqual(256, self.sample()['runtime_batch'])
        for i in range(1, 61):
            self.mono += 5
            self.now += 5
            self.event(dict(phase='online_growth', progress=400+i, splits=2, seconds=.125))
            self.event(dict(checkpointed=False, progress=400+i*100, active_workers=8, runtime_batch=4096))
            result = self.sample()
            if i < 60:
                self.assertIsNone(result['ips_5m'])
        self.assertEqual((4096, 20., 20., 460, 2, .125), tuple(result[k] for k in
                         ('runtime_batch', 'ips', 'ips_5m', 'growth_iteration', 'growth_splits', 'growth_seconds')))

    def test_sealed_growth_reports_joined_wait(self):
        self.event(dict(phase='online_growth', progress=701, splits=0, generations=1,
                        seconds=.004, joined_growth_seconds=.018, prep_seconds=1.5))
        snap = self.sample()
        self.assertEqual((701, 0, 1, .018),
                         tuple(snap[k] for k in ('growth_iteration', 'growth_splits',
                                                 'growth_generations', 'growth_seconds')))

    def test_latest_switches_to_new_formal_request_without_reusing_rate_or_batch(self):
        self.probe = probe.Probe('latest', self.base, self.proc, ticks=100, page_size=4096)
        def formal(name, started):
            return dict(self.receipt, name=name, started=started,
                        command=['/release/zoom8_mccfr', 'train-v7-timed', str(self.base/'runs'/name), '3000'])
        self.json(self.logs/'job.launch.json', formal('job', 900.))
        self.event(dict(progress=500, checkpointed=False, active_workers=4, runtime_batch=256))
        sample = self.sample()
        self.assertEqual(('job', 500, 256), (sample['run'], sample['iteration'], sample['runtime_batch']))
        self.json(self.logs/'newer-benchmark.launch.json', dict(self.receipt, name='newer-benchmark', started=999.))
        new = self.base/'runs'/'fresh'
        new.mkdir()
        self.json(new/'config.json', dict(seed=22))
        self.json(self.logs/'fresh.launch.json', formal('fresh', 995.))
        self.command(new)
        self.log = self.logs/'fresh.jsonl'
        self.event(dict(progress=16, checkpointed=False, active_workers=8, runtime_batch=65536))
        sample = self.sample()
        self.assertEqual(('fresh', 16, 22, 65536, None), tuple(sample[k] for k in
                         ('run', 'iteration', 'seed', 'runtime_batch', 'ips')))

    def test_stopped_shows_actual_progress_separately_from_checkpoint(self):
        self.event(dict(checkpointed=False, progress=610, runtime_batch=65536))
        self.event(dict(auto_capacity_stop='child_exit_-15', iteration=400))
        self.json(self.logs/'job.launch.json', dict(self.receipt, phase='stopped', pid=None))
        sample = self.sample()
        self.assertEqual(('stopped', 610, 400, None), tuple(sample[k] for k in
                         ('phase', 'iteration', 'checkpoint_iteration', 'workers')))

    def test_restore_supersedes_progress_from_previous_native_process(self):
        self.event(dict(progress=900, checkpointed=False, active_workers=8), when=989.)
        result = self.sample()
        self.assertEqual(('restoring', 400, None), (result['phase'], result['iteration'], result['workers']))
        self.event(dict(phase='restored', progress=400, threads=8, target=3000))
        self.assertEqual('training', self.sample()['phase'])
        self.event(dict(progress=510, checkpointed=False, active_workers=4))
        self.assertEqual(510, self.sample()['iteration'])
        self.stat(start=9900)
        self.state['updated'] = 1001
        self.json(self.run / '.auto-capacity.json', self.state)
        self.now += 1
        (self.proc / 'uptime').write_text('100.10 10.00')
        result = self.sample()
        self.assertEqual(('restoring', 400, None, None, None), tuple(result[k] for k in
                         ('phase', 'iteration', 'ips', 'process_cpu_pct', 'workers')))

    def test_save_breaks_speed_window_and_tracks_committed_marker(self):
        self.event(dict(progress=500, checkpointed=False, active_workers=4))
        self.sample()
        self.mono += 4
        self.event(dict(progress=550, phase='checkpoint_stage', step='prepare'))
        result = self.sample()
        self.assertEqual(('saving', 550, None, 400), tuple(result[k] for k in
                         ('phase', 'iteration', 'ips', 'checkpoint_iteration')))
        (self.run / 'checkpoint-400' / 'complete.json').unlink()
        self.assertIsNone(self.sample()['checkpoint_iteration'])
        self.marker(550)
        self.event(dict(progress=550, phase='checkpoint_stage', step='finished'))
        self.assertEqual(550, self.sample()['checkpoint_iteration'])
        self.mono += 10
        self.event(dict(progress=620, checkpointed=False, active_workers=8))
        self.assertEqual('training', self.sample()['phase'])

    def test_foreign_cmdline_or_missing_pid_never_counts_as_training(self):
        self.event(dict(progress=600, checkpointed=False))
        self.command(self.base / 'other')
        result = self.sample()
        self.assertNotEqual('training', result['phase'])
        self.assertIsNone(result['rss_bytes'])
        self.assertNotEqual(600, result['iteration'])
        self.receipt.update(phase='stopped', pid=None)
        self.json(self.logs / 'job.launch.json', self.receipt)
        self.assertEqual('stopped', self.sample()['phase'])

    def test_partial_and_truncated_log(self):
        self.event(dict(progress=500, checkpointed=False))
        self.sample()
        with self.log.open('ab') as stream:
            stream.write(b'{"progress":5')
        self.assertEqual(500, self.sample()['iteration'])
        with self.log.open('ab') as stream:
            stream.write(b'40,"checkpointed":false}\n')
        self.assertEqual(540, self.sample()['iteration'])
        self.log.write_bytes(b'{"progress":555,"checkpointed":false}\n')
        self.assertEqual(555, self.sample()['iteration'])

    def test_reconnect_during_first_partial_record_of_new_child(self):
        self.event(dict(progress=850, checkpointed=False, active_workers=8), when=980.)
        with self.log.open('ab') as stream:
            stream.write(b'{"phase":"rest')
        # An initial partial write can update the mtime of the entire old log.
        os.utime(str(self.log), (1000., 1000.))
        result = self.sample()
        self.assertEqual(('restoring', 400), (result['phase'], result['iteration']))
        with self.log.open('ab') as stream:
            stream.write(b'ored","progress":400}\n')
        self.assertEqual('training', self.sample()['phase'])

    def test_disk_usage_excludes_reserved_free_blocks(self):
        fs = SimpleNamespace(f_blocks=100, f_bfree=20, f_bavail=15, f_frsize=1024)
        with patch.object(os, 'statvfs', return_value=fs, create=True):
            result = self.sample()
        self.assertEqual((102400, 81920, 15360), tuple(result[k] for k in
                         ('disk_total_bytes', 'disk_used_bytes', 'disk_free_bytes')))

    def test_sampler_own_current_resident_pages(self):
        (self.proc / 'self').mkdir()
        (self.proc / 'self' / 'statm').write_text('3000 90 10 10 10 0 0\n')
        self.assertEqual(90 * 4096, self.sample().get('probe_rss_bytes'))

    def test_large_log_bootstrap_and_incremental_read_budget(self):
        # A long/overlarge record much larger than the sampler's read budget.
        with self.log.open('wb') as stream:
            stream.write(b'x' * (1024 * 1024) + b'\n')
        self.event(dict(progress=505, checkpointed=False, active_workers=8))
        original_open = Path.open
        reads = []

        def track_open(path, mode='r', *args, **kwargs):
            stream = original_open(path, mode, *args, **kwargs)
            if path == self.log and mode == 'rb':
                original_read = stream.read

                def track_read(count=-1):
                    data = original_read(count)
                    reads.append(len(data))
                    return data

                stream.read = track_read
            return stream

        with patch.object(Path, 'open', track_open):
            self.assertEqual(505, self.sample()['iteration'])
            self.assertLessEqual(sum(reads), 32768)
            reads.clear()
            self.assertEqual(505, self.sample()['iteration'])
            self.assertEqual(sum(reads), 0)
        with self.log.open('ab') as stream:
            stream.write(b'x' * (128 * 1024))
        self.assertEqual(505, self.sample()['iteration'])
        with self.log.open('ab') as stream:
            stream.write(b'\n')
        self.event(dict(progress=520, checkpointed=False))
        self.assertEqual(520, self.sample()['iteration'])


if __name__ == '__main__':
    unittest.main()
