import unittest
from pathlib import Path


class Responses(unittest.TestCase):
    def test_reply_comparison_distinguishes_fold_from_no_offer(self):
        self.assertTrue(Path(__file__).with_name("response.py").exists(),
                        "archived immediate-reply reconstruction is not implemented")
        from response import fold_change
        self.assertEqual(fold_change("call", "fold"), "continue_to_fold")
        self.assertEqual(fold_change("fold", "raise"), "fold_to_continue")
        self.assertEqual(fold_change("street_closed", "fold"), "no_previous_reply_to_fold")
        self.assertEqual(fold_change("fold", "hand_ended"), "fold_to_no_new_reply")
        self.assertEqual(fold_change("bet", "call"), "neither_folds")

    def test_archive_reference_detects_a_changed_immediate_reply(self):
        from response import SRC, EXP, rows, read, analyse
        root=SRC/"confirm-runs/seed-11"
        def selected(x):
            return (x["source"],x["cluster"],x["hero"])==("categorical_spend_budget",56,7)
        r=next(x for x in rows(root/"hands.jsonl") if selected(x))
        d=next(x for x in rows(root/"decisions.jsonl") if selected(x) and x["direct"]!=x["chosen"])
        schedule=read(SRC/"confirm.json")
        sizing=read(EXP/"generated/mixed-v3-desktop-16m-review-v1/selfmatch/late-11.json")["sizing"]
        w=analyse(r,d,schedule,sizing)
        self.assertEqual((w["a"]["reply"],w["b"]["reply"]),("street_closed","fold"))
        self.assertTrue(w["b"]["compared_native_reply"])
        r["audit_b_path"][len(d["public_path"])+1]=1
        with self.assertRaisesRegex(ValueError,"recorded path"):
            analyse(r,d,schedule,sizing)


if __name__=="__main__":
    unittest.main()
