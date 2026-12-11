"""Compare only post-growth intervals with exactly matched iteration boundaries."""
import unittest
from server_batch_recovery import paired_tail

class Recovery(unittest.TestCase):
    def test_excludes_last_resize_but_includes_every_later_batch(self):
        fixed={"phase":"qa_window","start":0,"end":30,"seconds":9.,
               "batch_times":[[0,0,False],[10,2,False],[20,5,False]]}
        online={"phase":"qa_window","start":0,"end":30,"seconds":10.,
                "batch_times":[[0,1,True],[10,4,True],[20,7,False]]}
        got=paired_tail(fixed,online)
        self.assertEqual(got["iterations"],20)
        self.assertEqual(got["fixed_seconds"],7.)
        self.assertEqual(got["online_seconds"],6.)

    def test_unmatched_boundaries_do_not_silently_score(self):
        w={"start":0,"end":12,"seconds":2.,"batch_times":[[0,0,False],[8,1.,True]]}
        with self.assertRaises(ValueError):
            paired_tail(dict(w,batch_times=[[0,0,False],[6,1,False]]),w)

if __name__=="__main__":
    unittest.main()
