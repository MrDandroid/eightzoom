import tempfile
import unittest
from pathlib import Path
from verification.zoom8_selfplay import readiness_calibration as c

class Guards(unittest.TestCase):
    def test_all_protection_lines_and_exact_boundaries(self):
        base=dict(available=4*c.GIB,free=80*c.GIB,added=20*c.GIB,rss=14*c.GIB,elapsed=10,limit=20,stop=False)
        self.assertIsNone(c.guard_reason(**base))
        for key,value,expected in [('available',4*c.GIB-1,'ram'),('free',80*c.GIB-1,'disk'),
                                  ('added',20*c.GIB+1,'added'),('rss',14*c.GIB+1,'rss'),
                                  ('elapsed',21,'time'),('stop',True,'STOP')]:
            args={**base,key:value};self.assertIn(expected,c.guard_reason(**args))
    def test_incomplete_job_cannot_reset_spent_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'a.started.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'unfinished'):c.spent(root)
            (root/'a.result.json').write_text('{"wall_seconds":12.5}')
            self.assertEqual(c.spent(root),12.5)
    def test_hardlinked_model_aliases_count_once(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'one').write_bytes(b'12345');(p/'two').hardlink_to(p/'one')
            self.assertEqual(c.unique_bytes(p),5)
    def test_matrix_is_paired_and_resume_does_not_request_new_iterations(self):
        rows=c.matrix();self.assertEqual(len(rows),12)
        self.assertEqual({r['workers'] for r in rows},{1,2,4,8})
        for seed in [11,22,33]:self.assertEqual(sum(r['seed']==seed for r in rows),4)
        cmd=c.command(rows[0],1000,60,True)
        self.assertIn('--resume',cmd);self.assertEqual(cmd[cmd.index('--target')+1],'1000')
    def test_bucket_and_checkpoint_identity_must_match_frozen_matrix(self):
        frozen={'buckets':{'flop.u16':'abc'}};stage={'target':1000}
        payload={'status':'completed','requested_target':1000,'latest_checkpoint':1000,'bucket_sha256':frozen['buckets']}
        self.assertTrue(c.payload_compatible(payload,stage,frozen))
        self.assertFalse(c.payload_compatible({**payload,'bucket_sha256':{'flop.u16':'changed'}},stage,frozen))
        self.assertFalse(c.payload_compatible({**payload,'latest_checkpoint':0},stage,frozen))

if __name__=='__main__':unittest.main()
