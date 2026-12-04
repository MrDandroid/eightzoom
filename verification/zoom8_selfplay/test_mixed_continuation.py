import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from . import mixed_continuation as continuation


class MixedContinuationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / 'frozen'
        self.job = self.root / 'working'
        self.base = self.source / 'checkpoints/checkpoint-64'
        self.base.mkdir(parents=True)
        config = {
            'format': 'zoom8-mixed-depth-v3', 'seed': 11, 'planned_iterations': 64,
            'game': {'players': 8, 'sb': 100, 'bb': 200, 'rake_bps': 500, 'cap_bb': 10,
                     'rake_preflop': False},
            'mixed_depth': {'min_ticks': 10000, 'max_ticks': 60000},
            'snapshot_every': 1, 'schedule': {'avg_after': 1}, 'bucket_hashes': {'flop.u16': 'x'}
        }
        raw = json.dumps(config).encode()
        (self.source / 'setup.json').write_bytes(raw)
        (self.source / 'checkpoints/config.json').write_bytes(raw)
        raw_table, sums = b'raw regrets', b'PLSA1\0\0\0' + (64).to_bytes(8, 'little')
        (self.base / 'blueprint.bin').write_bytes(raw_table)
        (self.base / 'snapshots.sum').write_bytes(sums)
        sha = lambda b: hashlib.sha256(b).hexdigest()
        marker = dict(iteration=64, seed=11, rules=config['format'], mixed_depth=config['mixed_depth'],
                      config_sha256=sha(raw), checkpoint_sha256=sha(raw_table), snapshot_sha256=sha(sums),
                      bucket_hashes=config['bucket_hashes'], snapshot_count=64, last_snapshot_iteration=64)
        encoded = json.dumps(marker).encode()
        (self.base / 'complete.json').write_bytes(encoded)
        self.fingerprint = sha(encoded)

    def prepare(self):
        return continuation.prepare(self.source, self.job, 11, expected_marker_sha256=self.fingerprint)

    def test_preserves_state_and_schedule_and_can_be_reopened(self):
        result = self.prepare()
        self.assertEqual((result['iteration'], result['planned']), (64, 255))
        self.assertEqual(result, self.prepare())
        source = json.loads((self.source / 'setup.json').read_bytes())
        derived = json.loads((self.job / 'setup.json').read_bytes())
        self.assertEqual(source['planned_iterations'], 64)
        self.assertEqual(derived.pop('planned_iterations'), 255)
        source.pop('planned_iterations')
        self.assertEqual(source, derived)
        markers = self.job / 'checkpoints/checkpoint-64'
        self.assertEqual((markers / 'blueprint.bin').read_bytes(), (self.base / 'blueprint.bin').read_bytes())
        (markers / 'blueprint.bin').write_bytes(b'bad copy')
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual((self.base / 'blueprint.bin').read_bytes(), b'raw regrets')

    def test_rejects_wrong_source_and_does_not_publish_partial_job(self):
        with self.assertRaises(ValueError):
            continuation.prepare(self.source, self.job, 22, expected_marker_sha256=self.fingerprint)
        with self.assertRaises(ValueError):
            continuation.prepare(self.source, self.job, 11, expected_marker_sha256='0' * 64)
        (self.base / 'snapshots.sum').write_bytes(b'damaged')
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.job.exists())

    def test_refuses_unrelated_existing_job_or_destination_inside_source(self):
        self.job.mkdir()
        (self.job / 'keep').write_text('untouched')
        with self.assertRaises(ValueError):
            self.prepare()
        with self.assertRaises(ValueError):
            continuation.prepare(self.source, self.source / 'working', 11,
                                 expected_marker_sha256=self.fingerprint)
        self.assertEqual((self.job / 'keep').read_text(), 'untouched')
