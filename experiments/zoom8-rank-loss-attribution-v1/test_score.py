import json
from pathlib import Path
import tempfile
import unittest

import score as scorer


def baseline(hero):
    return dict(hero=hero, net=-100, rake=0, forced=100, committed=100, award=0,
                refund=0, pot_award=0, events=[], last_street=0, fold_street=None,
                live=1, fallback=[-100]*3)


def shoved(hero, alternate=-800):
    h = baseline(hero)
    a = dict(street=1, family="allin_raise", paid=40000, price=800, stack=40000,
             source="missing_uniform", alt=dict(action="call", paid=800, net=alternate),
             size_alt=dict(action="raise", paid=1600, net=300))
    h.update(net=-40000, forced=0, committed=40000, events=[a], last_street=1,
             live=2, fallback=[-100,-40000,-800])
    return h


def book():
    b = scorer.Book(4)
    for deal in range(4):
        for seat in range(8):
            b.add(deal, shoved(seat) if deal == 0 and seat == 0 else baseline(seat))
    return b


class PairedAttribution(unittest.TestCase):
    def test_overlapping_treatments_use_full_hands_and_exact_ledger(self):
        results = scorer.score_books([book()], 23)
        effect = results["effects"]["flop_raise_to_passive"]
        self.assertEqual(len(results["effects"]), 23)
        self.assertEqual(effect["changed_hands"], 1)
        self.assertAlmostEqual(effect["bb100"], (40000-800)/200*100/32)
        self.assertEqual(effect["per_changed_hand_bb"], 196)
        self.assertEqual(results["effects"]["flop_allin_to_small_raise"]["changed_hands"], 1)
        self.assertEqual(results["effects"]["flop_call_to_fold"]["bb100"], 0)
        self.assertEqual(results["effects"]["matched_check_fold"]["changed_hands"], 0)
        self.assertEqual(results["effects"]["unsupported_check_fold"]["changed_hands"], 1)
        self.assertEqual(results["effects"]["unsupported_check_call"]["changed_hands"], 1)
        cash = results["baseline_money_bb100"]
        self.assertEqual(cash["voluntary_paid_by_street"]["flop"], 40000/200*100/32)
        self.assertEqual(cash["forced_paid"], 3100/200*100/32)
        self.assertEqual(cash["net"], results["baseline"]["bb100"])
        self.assertEqual(results["support"]["flop"]["by_source"]["missing_uniform"], 1)
        subgroup = [v for v in results["branches_by_incremental_price"] if v["arm"]=="flop_raise_to_passive"]
        self.assertEqual(len(subgroup),1)
        self.assertEqual(subgroup[0]["original_paid_band"],"50BB_or_more")
        self.assertEqual(subgroup[0]["contribution_bb100"],effect["bb100"])

    def test_seats_and_models_share_a_deal(self):
        b = book()
        x = scorer.score_books([b],23)["effects"]["flop_raise_to_passive"]
        y = scorer.score_books([b,b,b],23)["effects"]["flop_raise_to_passive"]
        self.assertEqual(x["ci95"],y["ci95"])
        self.assertEqual(y["clusters"],4)
        self.assertEqual(y["changed_hands"],3)
        # All the benefit occurs on one deal out of four. Treating 96 rotated hands
        # as independent would give a different standard error.
        self.assertAlmostEqual(y["ci95"][1]-y["bb100"], 1.96*y["bb100"])
        self.assertLess(y["simultaneous_ci95"][0],y["ci95"][0])

    def test_malformed_chip_or_intervention_record_fails(self):
        h = baseline(0)
        h["award"] = 2
        with self.assertRaisesRegex(ValueError,"ledger"):
            scorer.Book(4).add(0,h)
        h = baseline(0)
        h["forced"] = 0
        with self.assertRaisesRegex(ValueError,"commitments"):
            scorer.Book(4).add(0,h)
        h = baseline(0)
        h["fallback"][1] += 1
        with self.assertRaisesRegex(ValueError,"fallback"):
            scorer.Book(4).add(0,h)
        h = shoved(0)
        h["events"].append(h["events"][0])
        with self.assertRaisesRegex(ValueError,"more than one branch"):
            scorer.Book(4).add(0,h)

    def test_verified_end_to_end_with_fresh_replication(self):
        design = scorer.read(Path(__file__).with_name("freeze.json"))
        design.update(replay_clusters=2, fresh_clusters=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            freeze, receipt = root/"freeze.json",root/"receipt.json"
            freeze.write_text(json.dumps(design))
            hashes = {}
            for model in design["models"]:
                label = f"seed-{model['seed']}-{model['stage']}"
                (root/label).mkdir()
                for phase in ("replay","fresh"):
                    relative = f"{label}/{phase}.jsonl"
                    header = dict(type="protocol",version=design["version"],phase=phase,
                                  game=design["config"]["game"],sizing=design["config"]["sizing"],
                                  training_seed=model["seed"],stage=model["stage"],arm=model["manifest"],
                                  deck_seed=design[phase+"_deck_seed"],clusters=2,hero_rotations=8,field_index=0)
                    records = [header]
                    for deal in range(2):
                        hs = [baseline(seat) for seat in range(8)]
                        if model["stage"] == 1000000:
                            hs[1] = shoved(1)
                        records.append(dict(type="cluster",field=0,cluster=deal,hands=hs))
                    records.append(dict(type="summary"))
                    path = root/relative
                    path.write_text("".join(json.dumps(r)+"\n" for r in records))
                    hashes[relative] = scorer.digest(path)
            receipt.write_text(json.dumps(dict(accepted=True,freeze_sha256=scorer.digest(freeze),raw_sha256=hashes)))
            results = scorer.score(freeze,root,receipt)
            self.assertEqual(results["confirmed_direction_at_1000000"]["flop_raise_to_passive"],"beneficial")
            self.assertEqual(results["confirmed_direction_at_1000000"]["river_raise_to_passive"],"unresolved")
            p = results["phases"]["fresh"]
            self.assertEqual(p["maturation"]["pooled"]["full_hand_net_change"]["bb100"],(-40000+100)/200*100/8)
            self.assertEqual(set(p["stages"]["1000000"]["by_seed"]),{"11","22","33"})
            last = root/relative
            with last.open("a") as fout:
                fout.write("\n")
            with self.assertRaisesRegex(ValueError,"raw data"):
                scorer.score(freeze,root,receipt)


if __name__ == "__main__":
    unittest.main()
