import tempfile
import time
import unittest
from pathlib import Path

from . import fixed_campaign as fixed


class MixedDesktopTraining(unittest.TestCase):
    def setUp(self):
        from . import mixed_campaign
        self.mixed = mixed_campaign
        tmp = tempfile.TemporaryDirectory(dir=fixed.GENERATED)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'desktop'

    def test_opening_shows_real_frozen_checkpoint_without_creating_a_job(self):
        job = self.mixed.Campaign(self.root)
        status = job.status()
        self.assertEqual(status['state'], 'idle')
        self.assertFalse(status['active'])
        self.assertEqual(status['saved_iteration'], 4_194_304)
        self.assertEqual(status['iteration'], status['saved_iteration'])
        self.assertEqual(status['seeds'], [11, 22, 33])
        self.assertFalse(self.root.exists())

    def test_short_continuation_exports_real_seed_and_survives_reopening(self):
        baseline = 4_194_304
        job = self.mixed.Campaign(self.root, planned=baseline+256, seeds=(11,))
        job.launch(threads=1)
        job.request_stop()
        self.wait_for(job, 'stopped')
        reopened = self.mixed.Campaign(self.root, planned=baseline+256, seeds=(11,))
        reopened.launch(threads=1)
        done = self.wait_for(reopened, 'complete')
        self.assertEqual(done['saved_iteration'], baseline+256)
        export = self.root / 'seed-11' / 'exports' / str(baseline+256) / 'policy.bin.export.json'
        receipt = fixed._json(export)
        self.assertEqual((receipt['rules'], receipt['seed'], receipt['iteration']),
                         ('zoom8-mixed-depth-v3', 11, baseline+256))

    def wait_for(self, job, state):
        end = time.monotonic()+90
        while time.monotonic()<end:
            data = job.status()
            if not data['active'] and data['state'] == state:
                return data
            if data['state']=='error':
                self.fail(str(data))
            time.sleep(.1)
        self.fail(str(job.status()))
