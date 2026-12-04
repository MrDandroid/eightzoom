import importlib.util
from pathlib import Path
import unittest


class Attribution(unittest.TestCase):
    def test_forecast_is_compared_at_first_switch_using_all_hands_as_denominator(self):
        path = Path(__file__).with_name("attribution.py")
        self.assertTrue(path.exists(), "need the first-switch attribution calculator")
        spec = importlib.util.spec_from_file_location("turn_attribution",path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # One switch in four complete hands, payoff +2 BB. Forecasts +4/+3 BB.
        rows = [dict(cluster=0,a_ticks=-200,b_ticks=200,model_gain_bb=[4,3],is_first_divergence=True)]
        out = module.estimate(rows, 2, 2)
        self.assertEqual(out["full_field_contribution_bb100"]["estimate"],50)
        self.assertEqual(out["smaller_forecast_bb_per_changed_hand"],3)
        self.assertEqual(out["realized_bb_per_changed_hand"],2)
        self.assertEqual(out["forecast_minus_realized_bb100"]["estimate"],25)
        with self.assertRaises(ValueError):
            module.estimate([{**rows[0],"is_first_divergence":False}],2,2)


if __name__ == "__main__":
    unittest.main()
