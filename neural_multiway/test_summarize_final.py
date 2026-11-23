import copy
import unittest
from neural_multiway.summarize_final import canonical_hash, validate_freeze, pair, family_upper


class FinalSummaryArithmeticTests(unittest.TestCase):
    def test_reverse_contrast_reverses_interval_endpoints(self):
        row={"paired_bb100":{"teacher_minus_nn":{"mean":20.,"lower95":10.,"upper95":30.}}}
        self.assertEqual(pair(row,"nn","teacher"),{"mean":-20.,"lower95":-30.,"upper95":-10.})
        self.assertEqual(pair(row,"teacher","nn"),{"mean":20.,"lower95":10.,"upper95":30.})

    def test_family_upper_uses_existing_paired_standard_error(self):
        row={"mean":-60.,"lower95":-79.6,"upper95":-40.4}
        self.assertAlmostEqual(family_upper(row,2.99131611518378),-30.0868388481622)
        self.assertIsNone(family_upper({"mean":-60.,"lower95":None,"upper95":None},3.))

    def test_whole_input_and_hash_mismatches_are_rejected(self):
        inputs={"phase":"final","deals_per_cell":768,"criteria":{"risk":5.0}}
        digest=canonical_hash(inputs)
        final={"inputs":inputs,"inputs_sha256":digest}
        frozen={"inputs":copy.deepcopy(inputs),"inputs_sha256":digest,"final_games_played":0}
        validate_freeze(final,frozen)
        altered=copy.deepcopy(final);altered["inputs"]["deals_per_cell"]=192
        with self.assertRaises(ValueError):validate_freeze(altered,frozen)
        altered=copy.deepcopy(final);altered["inputs_sha256"]="0"*64
        with self.assertRaises(ValueError):validate_freeze(altered,frozen)
        altered=copy.deepcopy(frozen);altered["final_games_played"]=1
        with self.assertRaises(ValueError):validate_freeze(final,altered)


if __name__=="__main__":unittest.main()
