import unittest
import tempfile
import struct
from pathlib import Path
from . import growth50k as g

class Tests(unittest.TestCase):
    def test_resource_stops(self):
        base=dict(available=8*g.GIB,free=100*g.GIB,added=0,rss=0,elapsed=0)
        self.assertIsNone(g.guard(**base))
        for key,value in [('available',3*g.GIB),('free',79*g.GIB),('added',11*g.GIB),('rss',15*g.GIB),('elapsed',1801)]:
            self.assertIsNotNone(g.guard(**(base|{key:value})))

    def test_cluster_pairing(self):
        import numpy as np
        a=np.zeros((3,4,8));b=np.ones((3,4,8))
        result=g.contrast(b,a)
        self.assertEqual(result['net_bb100'],100)
        self.assertEqual(result['ci95'],[100,100])
        self.assertEqual(result['independent_deal_clusters'],4)

    def test_duplicate_or_incomplete_rows_rejected(self):
        row=dict(type='cluster',arm='a',field=g.FIELDS[0],cluster=0,returns_original_bb=[0]*8,illegal_count=0,conservation_failures=0)
        with self.assertRaises(ValueError):g.collect([row,row],1,['a'])
        with self.assertRaises(ValueError):g.collect([row],1,['a'])

    def test_frozen_inputs_reject_modified_file(self):
        with tempfile.TemporaryDirectory(dir='E:/eightzoom/outputs') as folder:
            p=Path(folder)/'config.json';p.write_bytes(b'original')
            expected={str(p):g.sha(p)}
            g.verify_files(expected)
            p.write_bytes(b'changed')
            with self.assertRaises(RuntimeError):g.verify_files(expected)

    def test_protocol_requires_frozen_configuration(self):
        frozen=dict(eval_clusters=1,eval_deck_seed=17,eval_unknown='uniform')
        protocol=dict(type='protocol',clusters_per_field=1,deck_seed=17,unknown_policy='uniform',configuration={'game':{'cap_bb':10}},models=['a'])
        g.verify_protocol(protocol,frozen,{'game':{'cap_bb':10}},['a'])
        with self.assertRaises(ValueError):g.verify_protocol(protocol,frozen,{'game':{'cap_bb':5}},['a'])

    def test_wide_snapshot_multiple_coverages(self):
        from .growth50k_audit import wide_header
        with tempfile.TemporaryDirectory(dir='E:/eightzoom/outputs') as folder:
            p=Path(folder)/'snapshots.sum'
            p.write_bytes(b'PLSA2\0\0\0'+struct.pack('<5Q',3,10,20,30,30)+bytes(30*8))
            self.assertEqual(wide_header(p),(3,[10,20,30],30))

if __name__=='__main__':unittest.main()
