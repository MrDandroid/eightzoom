import unittest
from verification.sharingan_offblueprint.audit import CachedOracle, classify


class AuditTests(unittest.TestCase):
    def test_missing_pages_are_never_missing_keys(self):
        self.assertEqual(classify(None, False), 'DATA_UNAVAILABLE')
        self.assertEqual(classify({'status':'absent'}, True), 'MISSING_KEY')

    def test_zero_action_is_not_missing_record(self):
        self.assertEqual(classify({'status':'ok','u8_weights':[0,255]}, True),'FOUND')
        self.assertEqual(classify({'status':'action_count_mismatch'},True),'ACTION_COUNT_MISMATCH')

    def test_cache_has_no_network_owner(self):
        self.assertFalse(hasattr(CachedOracle,'fetch'))


if __name__=='__main__':unittest.main()
