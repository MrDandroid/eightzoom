"""Small synthetic file fixtures only; these are not playing-strength evidence."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from .score import RECORD, digest, mix_keys, provenance, read_state


class RawPolicyScoring(unittest.TestCase):
    def fixture(self, root, mode):
        checkpoint=root/'checkpoint-20';checkpoint.mkdir()
        queries=[dict(field='rank_price_tree',history=i+50,bucket=i,street=0 if i<2 else 1,n_actions=2,count=3) for i in range(4)]
        keys=mix_keys([q['history']for q in queries],[q['bucket']for q in queries])
        records=np.zeros(4,dtype=RECORD)
        # Preflop average / empty-current; postflop snapshot / empty-uniform.
        for i,(off,avg) in enumerate([(0,1),(4,1),(8,0),(10,0)]):
            records[i]=(keys[i],off,2,avg)
        arena=np.array([4,1,2,3, 4,1,0,0, 2,1, -2,-3],dtype='<i4')
        raw=checkpoint/'blueprint.bin'
        raw.write_bytes(struct.pack('<8sQQ',b'PLBP4\0\0\0',4,len(arena))+records.tobytes()+arena.tobytes())
        snap=checkpoint/'snapshots.sum'
        values=np.zeros(len(arena),dtype='<u2');values[8:10]=[10,20]
        snap.write_bytes(struct.pack('<8sQQQ',b'PLSA1\0\0\0',1,len(arena),len(arena))+values.tobytes())
        committed=dict(checkpoint_sha256=digest(raw),snapshot_sha256=digest(snap))
        (checkpoint/'complete.json').write_text(json.dumps(committed))
        policy=root/f'policy-{mode}.bin';policy.write_bytes(b'synthetic exporter fixture')
        sidecar=dict(mode=mode,source=str(checkpoint),iteration=20,policy_sha256=digest(policy),**committed)
        Path(str(policy)+'.export.json').write_text(json.dumps(sidecar))
        return policy,queries,raw

    def test_raw_average_and_current_are_distinguished(self):
        with tempfile.TemporaryDirectory()as tmp:
            policy,queries,_=self.fixture(Path(tmp),'upstream_average_or_current')
            result=provenance(str(policy),queries,digest(policy))
            counts={r['street']:r['counts']for r in result['groups']}
            self.assertEqual(counts[0],dict(queries=6,AVERAGE_BLUEPRINT=3,AVERAGE_EMPTY_CURRENT=3))
            self.assertEqual(counts[1],dict(queries=6,AVERAGE_BLUEPRINT=3,AVERAGE_EMPTY_UNIFORM=3))
            self.assertTrue(result['evaluation_export_hash_bound'])

    def test_average_only_does_not_claim_current_strategy(self):
        with tempfile.TemporaryDirectory()as tmp:
            policy,queries,_=self.fixture(Path(tmp),'average_or_uniform')
            result=provenance(str(policy),queries,digest(policy))
            self.assertTrue(all('AVERAGE_EMPTY_CURRENT'not in r['counts']for r in result['groups']))

    def test_corrupted_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory()as tmp:
            policy,queries,raw=self.fixture(Path(tmp),'average_or_uniform')
            with raw.open('r+b')as f:f.seek(-1,2);f.write(b'!')
            with self.assertRaises(AssertionError):provenance(str(policy),queries,digest(policy))

    def test_out_of_bounds_slot_rejected_independently(self):
        with tempfile.TemporaryDirectory()as tmp:
            _,_,raw=self.fixture(Path(tmp),'average_or_uniform')
            with raw.open('r+b')as f:f.seek(24+8);f.write(struct.pack('<Q',2**64-1))
            with self.assertRaises(AssertionError):read_state(raw)


if __name__=='__main__':unittest.main()
