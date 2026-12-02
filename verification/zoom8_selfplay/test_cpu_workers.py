import unittest
from .cpu_workers import group_limit,available_workers


class CpuWorkersTests(unittest.TestCase):
    def test_default_eighty_cpu_windows_is_not_clamped_to_one_group(self):
        self.assertEqual(group_limit(64,80,2**64-1,2**64-1,2,True),80)

    def test_restricted_primary_mask_and_old_windows_remain_conservative(self):
        self.assertEqual(group_limit(64,80,2**32-1,2**64-1,2,True),32)
        self.assertEqual(group_limit(64,80,2**64-1,2**64-1,2,False),64)

    def test_all_requested_sizes_and_actual_host_query(self):
        for n in [1,5,10,20,40,80]:self.assertEqual(group_limit(n,n,0,0,1,True),n)
        self.assertGreater(available_workers(),0)
