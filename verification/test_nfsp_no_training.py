import unittest
from datetime import datetime, timezone
import numpy as np
from nfsp_no_training import remaining_seconds, permute_suits, frequency_baseline


class ReadOnlyMeasurements(unittest.TestCase):
    def test_expired_budget_does_not_start_work(self):
        budget = {"deadline_utc":"2026-11-23T14:34:35Z"}
        self.assertEqual(remaining_seconds(budget, datetime(2026,11,23,14,34,35,tzinfo=timezone.utc)),0)
        self.assertEqual(remaining_seconds(budget, datetime(2026,11,23,14,34,5,tzinfo=timezone.utc)),30)

    def test_suit_renaming_is_bijective_and_preserves_channels(self):
        cards = np.zeros((1,208),np.float32)
        cards[0,[0,5,52+10,104+15,156+48]]=1
        renamed = permute_suits(cards,(3,2,1,0))
        np.testing.assert_array_equal(renamed.sum(axis=0).reshape(4,13,4).sum(2), cards.sum(axis=0).reshape(4,13,4).sum(2))
        np.testing.assert_array_equal(permute_suits(renamed,(3,2,1,0)),cards)
        self.assertEqual(renamed[0,3],1)

    def test_frequency_baseline_excludes_test_labels_and_illegal_actions(self):
        masks=np.array([[True,True,False]]*4)
        p=frequency_baseline([0,0,0,0],masks,[0,0,1,2],[True,True,False,False])
        np.testing.assert_allclose(p[2],[.75,.25,0])
        self.assertEqual(p[3,2],0)
        np.testing.assert_allclose(p.sum(1),np.ones(4))


if __name__=='__main__':unittest.main()
