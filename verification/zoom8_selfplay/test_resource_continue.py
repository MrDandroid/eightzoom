import json
from pathlib import Path
import tempfile
import unittest
from . import resource_continue
from .campaign import sha


class SameTrajectoryPreparation(unittest.TestCase):
    def test_only_operational_storage_config_changes(self):
        before=dict(format='zoom8-selfplay-config-v3',resident_snapshots=True,checkpoint_every=500000,
            planned_iterations=1000000,threads=1,memory_gb=5.3,extra_average_interval=10,snapshot_every=50000,
            seed=11,game={'bb':200},sizing={'max_raises':[3,2,2,2]},schedule={'strategy_interval':1000},bucket_hashes={'x':'a'})
        after=resource_continue.configuration(before)
        self.assertFalse(after['resident_snapshots']);self.assertTrue(after['streamed_sparse_snapshots'])
        for key,value in before.items():
            if key not in resource_continue.CONFIG_IO_FIELDS:self.assertEqual(after[key],value)
        self.assertTrue(before['resident_snapshots'])

    def test_parent_must_be_exact_verified_750k_and_never_overwritten(self):
        with tempfile.TemporaryDirectory()as tmp:
            source=Path(tmp)/'old';source.mkdir();destination=Path(tmp)/'new/checkpoint-750000'
            (source/'blueprint.bin').write_bytes(b'raw');(source/'snapshots.sum').write_bytes(b'sums')
            meta=dict(iteration=750000,snapshot_count=16,last_snapshot_iteration=750000,
                checkpoint_sha256=sha(source/'blueprint.bin'),snapshot_sha256=sha(source/'snapshots.sum'))
            (source/'complete.json').write_text(json.dumps(meta))
            resource_continue.import_parent(source,destination)
            self.assertEqual((destination/'blueprint.bin').read_bytes(),b'raw')
            resource_continue.import_parent(source,destination)
            (destination/'complete.json').write_text('{}')
            with self.assertRaises(AssertionError):resource_continue.import_parent(source,destination)
            self.assertEqual(json.loads((source/'complete.json').read_bytes()),meta)

    def test_wrong_parent_iteration_rejected_before_new_path_creation(self):
        with tempfile.TemporaryDirectory()as tmp:
            source=Path(tmp)/'old';source.mkdir();destination=Path(tmp)/'new'
            (source/'complete.json').write_text(json.dumps({'iteration':500000}))
            with self.assertRaises(AssertionError):resource_continue.import_parent(source,destination)
            self.assertFalse(destination.exists())


if __name__=='__main__':unittest.main()
