import unittest
from . import corrected_growth as g

class Guards(unittest.TestCase):
    def test_owned_python_helpers_keep_reproduction_output_root(self):
        env=g.job_environment()
        self.assertEqual(env.get('ZOOM8_CORRECTED_GROWTH_ROOT'),str(g.ROOT))
        self.assertEqual(env['ZOOM8_UNKNOWN_POLICY'],'uniform')
    def test_absolute_deadline_and_memory_limits(self):
        ok=dict(now=g.DEADLINE-1,rss=1*g.GIB,available=5*g.GIB,free=81*g.GIB,added=0)
        self.assertIsNone(g.guard(**ok))
        for key,value in [('now',g.DEADLINE),('rss',15*g.GIB),('available',3*g.GIB),('free',79*g.GIB),('added',21*g.GIB)]:
            self.assertIsNotNone(g.guard(**(ok|{key:value})))
    def test_common_stage_requires_all_three_completed_seeds(self):
        self.assertEqual(g.common_stage({11:[10000,50000,100000],22:[10000,50000],33:[10000,50000]}),50000)
        with self.assertRaises(ValueError):g.common_stage({11:[50000],22:[50000]})
    def test_pairing_aggregates_seeds_sources_and_seats_before_interval(self):
        import numpy as np
        a=np.zeros((3,3,6,8));b=np.zeros_like(a)
        a[:,:,::2,:]=1
        r=g.pooled_contrast(a,b)
        self.assertEqual(r['clusters'],6)
        self.assertAlmostEqual(r['bb_per_100'],50.)
    def test_admission_includes_three_seed_next_stage_and_evaluation_reserve(self):
        self.assertTrue(g.admit(2*g.GIB,1*g.GIB,1*g.GIB))
        self.assertFalse(g.admit(17*g.GIB,1*g.GIB,1*g.GIB))

if __name__=='__main__':unittest.main()
