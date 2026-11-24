"""Fixtures only: no training, large models or E: writes."""
import json
from pathlib import Path
import tempfile
import unittest
from . import maturation


class ContinuationPreparation(unittest.TestCase):
    def test_resume_copy_is_immutable_hash_bound_and_keeps_source_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source'; source.mkdir()
            (source/'blueprint.bin').write_bytes(b'raw original')
            (source/'snapshots.sum').write_bytes(b'sum original')
            metadata={'iteration':200000,'checkpoint_sha256':maturation.sha(source/'blueprint.bin'),
                      'snapshot_sha256':maturation.sha(source/'snapshots.sum')}
            (source/'complete.json').write_text(json.dumps(metadata))
            destination=Path(tmp)/'run'/'checkpoint-200000'
            result=maturation.import_checkpoint(source,destination)
            self.assertEqual((destination/'blueprint.bin').read_bytes(),b'raw original')
            self.assertEqual(result['checkpoint_sha256'],metadata['checkpoint_sha256'])
            self.assertEqual((source/'snapshots.sum').read_bytes(),b'sum original')
            maturation.import_checkpoint(source,destination)
            (destination/'complete.json').write_text('{}')
            with self.assertRaises(AssertionError):maturation.import_checkpoint(source,destination)

    def test_mismatched_checkpoint_rejected_before_new_directory_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source';source.mkdir()
            (source/'blueprint.bin').write_bytes(b'bad')
            (source/'complete.json').write_text(json.dumps({'iteration':200000,'checkpoint_sha256':'0'*64}))
            destination=Path(tmp)/'destination'
            with self.assertRaises(AssertionError):maturation.import_checkpoint(source,destination)
            self.assertFalse(destination.exists())

    def test_only_operational_fields_change_and_learning_schedule_stays_exact(self):
        original={'format':'zoom8-selfplay-config-v3','seed':11,'threads':1,'memory_gb':1.5,
                  'planned_iterations':200000,'checkpoint_every':50000,'snapshot_every':50000,
                  'extra_average_interval':10,'game':{'bb':200},'sizing':{'fractions':[[1,2]]},
                  'schedule':{'strategy_interval':1000},'batch_size':1000,'buckets':'frozen','bucket_hashes':{'x':'a'}}
        changed=maturation.continuation_config(original)
        for key in original:
            if key not in maturation.OPERATIONAL_FIELDS:self.assertEqual(original[key],changed[key])
        self.assertEqual(changed['snapshot_every'],50000)
        self.assertEqual(changed['extra_average_interval'],10)
        self.assertTrue(changed['resident_snapshots'])
        self.assertEqual(original['planned_iterations'],200000)

    def test_export_reuse_requires_matching_sidecar_and_checkpoint_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'checkpoint-1000000';checkpoint.mkdir()
            (checkpoint/'complete.json').write_text(json.dumps({'iteration':1000000,
                'checkpoint_sha256':'1'*64,'snapshot_sha256':'2'*64}))
            policy=Path(tmp)/'average-dense-1000000.bin';policy.write_bytes(b'export')
            with self.assertRaises(AssertionError):maturation.verify_export(policy,checkpoint)
            sidecar=Path(str(policy)+'.export.json')
            sidecar.write_text(json.dumps({'mode':'average_or_uniform','source':str(checkpoint.resolve()),
                'iteration':1000000,'checkpoint_sha256':'1'*64,'snapshot_sha256':'2'*64,
                'policy_sha256':maturation.sha(policy)}))
            maturation.verify_export(policy,checkpoint)
            if __import__('os').name=='nt':
                data=json.loads(sidecar.read_bytes())
                data['source']='\\\\?\\'+str(checkpoint.resolve())
                sidecar.write_text(json.dumps(data))
                maturation.verify_export(policy,checkpoint)
            policy.write_bytes(b'changed')
            with self.assertRaises(AssertionError):maturation.verify_export(policy,checkpoint)

    def test_incremental_budget_excludes_only_actual_existing_hardlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'new';source=Path(tmp)/'old'
            parent=source/'dense/seed-11/checkpoint-200000';parent.mkdir(parents=True)
            imported=root/'seed-11/checkpoint-200000';imported.mkdir(parents=True)
            (parent/'blueprint.bin').write_bytes(b'original')
            import os
            os.link(parent/'blueprint.bin',imported/'blueprint.bin')
            (root/'new.bin').write_bytes(b'new data')
            self.assertEqual(maturation.incremental_bytes(root,source,(11,)),8)


if __name__=='__main__':unittest.main()
