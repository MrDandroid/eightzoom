import unittest
import numpy as np
from verification.sharingan_training.export_audit import expected_policy


class ExportMathTests(unittest.TestCase):
    def test_phi_overrides_regrets(self):
        np.testing.assert_allclose(expected_policy([-4,8],[3,1],None),[.75,.25])

    def test_snapshot_overrides_current_postflop(self):
        np.testing.assert_allclose(expected_policy([100,0],None,[12,36]),[.25,.75])

    def test_no_evidence_uses_regret_matching_or_uniform(self):
        np.testing.assert_allclose(expected_policy([-4,-8],None,None),[.5,.5])
        np.testing.assert_allclose(expected_policy([-4,8],[0,0],None),[0,1])


if __name__=='__main__':unittest.main()
