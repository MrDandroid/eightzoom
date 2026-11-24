import unittest
from . import resource_target


class ResourceTargetRules(unittest.TestCase):
    def test_only_actual_ram_stop_before_outcomes_allows_lower_target(self):
        failure={'stop_reason':'available_ram_below4GiB','exit_code':1}
        result=resource_target.reduction(failure,750000,1000000,False)
        self.assertEqual(result['reason'],'actual_available_RAM_guard_stop')
        self.assertFalse(result['original_1M_target_completed'])
        self.assertEqual(result['runtime_store_gb'],4.0)

    def test_never_changes_target_after_outcomes_or_other_failure(self):
        for failure,target,seen in [({'stop_reason':'decode_error'},750000,False),
                                     ({'stop_reason':'available_ram_below4GiB'},1000000,False),
                                     ({'stop_reason':'available_ram_below4GiB'},750000,True)]:
            with self.subTest(failure=failure,target=target,seen=seen):
                with self.assertRaises(AssertionError):resource_target.reduction(failure,target,1000000,seen)


if __name__=='__main__':unittest.main()
