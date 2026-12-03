import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import verify
import audit_post_rows


GAME = {"sb":100, "bb":200, "stacks":[40000]*8, "rake_bps":500, "cap_bb":10, "rake_preflop":False}
SIZING = {"max_raises":[3,2,2,2],"preflop_open_bb":[4,6],"fractions":[[1,2],[1,1]]}


def folded():
    return {"hero":3,"forced":0,"net":0,"award":0,"refund":0,"pot_award":0,"committed":0,
            "live":1,"rake":0,"last_street":0,"last_hero_street":0,"fold_street":0,
            "fallback":[0,0,0],"events":[{"street":0,"family":"fold","paid":0,"price":400,
                "pot":700,"stack":40000,"source":"matched","raise_to":None,"size_alt":None,
                "alt":{"action":"call","paid":400,"net":-400,"rake":100,"live":2,"hero_folded":True}}]}


class Checks(unittest.TestCase):
    def validate(self,h):
        tally = Counter()
        verify.validate_hand(h,GAME,3,None,tally,SIZING)
        return tally

    def test_check_legal_first_alternative_and_ledger(self):
        self.assertEqual(self.validate(folded())["forks"],1)
        self.assertEqual(self.validate(folded())["0/matched"],1)

    def test_detect_ledger_cheat(self):
        h = folded()
        h["committed"] = 400
        with self.assertRaisesRegex(ValueError,"ledger"):
            self.validate(h)

    def test_detect_bad_call_and_orphan_control(self):
        h = folded()
        h["events"][0]["alt"]["paid"] -= 1
        with self.assertRaisesRegex(ValueError,"call fork"):
            self.validate(h)
        h = folded()
        h["fallback"][2] = 50
        with self.assertRaisesRegex(ValueError,"eligible decision"):
            self.validate(h)

    def test_reject_missing_first_treatment(self):
        h = folded()
        h["events"][0]["alt"] = None
        with self.assertRaisesRegex(ValueError,"first eligible"):
            self.validate(h)

    def test_independent_sidepot_rake_refund(self):
        deck = verify.draw_deck(11,0)
        # Dead small and big blinds, matched 400, unmatched 600 refunded.
        r = {"audit_committed":[100,200,400,1000,0,0,0,0],
             "audit_folded":[True,True,True,False,True,True,True,True],"live":1,"last_street":0,
             "rake":0,"net":700,"committed":1000,"refund":600,"pot_award":1100,
             "audit_board_count":0,"fold_street":None}
        verify.independent_terminal(r,3,GAME,deck,True)
        r["refund"] = 500
        with self.assertRaisesRegex(ValueError,"refund"):
            verify.independent_terminal(r,3,GAME,deck,True)

    def test_public_game_replay_and_rank_price_selection(self):
        deck = verify.draw_deck(11,0)
        state = verify.public_state.State(deck,7,GAME["stacks"])
        path = []
        while not state.terminal:
            menu = verify.legal_menu(state,SIZING,200)
            index = verify.opponent_index(state,menu)
            path.append(index)
            last = state.street
            state.apply(menu[index])
        r = {"audit_committed":state.total,"audit_folded":state.folded,"audit_path":path,
             "audit_board_count":len(state.board),"last_street":last}
        verify.independent_path(r,0,GAME,deck,SIZING)
        other = deepcopy(r)
        other["audit_path"][0] = (path[0]+1)%2
        with self.assertRaisesRegex(ValueError,"opponent action"):
            verify.independent_path(other,0,GAME,deck,SIZING)

    def test_independent_binary_source_decoder(self):
        with TemporaryDirectory(dir=verify.HERE.parent/"generated") as folder:
            path = Path(folder)/"average.bin"
            payload = (struct.pack("<8sQQ",b"PLBP4",2,4) + struct.pack("<QQBB",15,0,2,0) +
                       struct.pack("<QQBB",31,2,2,0) + struct.pack("<4i",1,3,0,0))
            path.write_bytes(payload)
            expected = {15:("matched",(.25,.75)),31:("empty_uniform",(.5,.5)),47:("missing_uniform",(.5,.5))}
            digest = verify.sha(path)
            result = audit_post_rows.verify_post_binary(path,expected,digest)
            self.assertEqual(result["independent_source_counts"],{"matched":1,"empty_uniform":1,"missing_uniform":1})
            expected[15] = "matched",(.5,.5)
            with self.assertRaisesRegex(ValueError,"probabilities"):
                audit_post_rows.verify_post_binary(path,expected,digest)
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                audit_post_rows.verify_post_binary(path,expected,"0"*64)


if __name__ == "__main__":
    unittest.main()
