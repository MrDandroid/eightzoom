"""Independently verify signed checkpoint rows, whole-hand component use, actions and money."""
from collections import Counter
from pathlib import Path
import json
from unittest.mock import patch
import numpy as np

from design import check, mix, publish, read, sha
import reference


def rm_index(w, n, u):
    weights = w["weights"]
    if weights is None:
        check(w["source"] == 2, "absent raw row has positive support")
        return int(u*n)
    check(len(weights) == n and all(type(x) is int and -(1<<31) <= x < (1<<31) for x in weights),
          "signed regret row or action count invalid")
    positive = [reference.f32(max(0,v)) for v in weights]
    total = 0.
    for value in positive:
        total = reference.f32(total+value)
    if total:
        check(w["source"] == 0, "positive regrets reported as fallback")
        prob = [reference.f32(value/total) for value in positive]
    else:
        check(w["source"] == 1, "present row with no positive regrets misclassified")
        prob = [reference.f32(1/n)] * n
    return reference.public.sample(prob,u)


def selected(seed, c, hero, rep, n):
    word = mix(seed ^ 0xd69b50f7f56686d9 ^ mix(c+0x51) ^ mix(hero+0x71) ^ mix(rep+0x91))
    return n*word//(1<<64)


def audit_row(row, header, witnesses, manifest):
    seed,c,field = header["deck_seed"],row["cluster"],row["field"]
    check(c < 16 and len(row["audit"]) == 4 and tuple(row["deck"]) == reference.deck(seed,c),
          "public-trace reference deck or replicate count mismatch")
    support = np.zeros((4,3), dtype=np.int64)
    # The frozen reference accepts a decision function and otherwise independently replays
    # betting, RNG, opponents, public key construction, hand rank, all-seat payout and rake.
    with patch.object(reference,"learned_index",rm_index):
        for rep,hands in enumerate(row["audit"]):
            check(len(hands) == 8, "audited seat missing")
            for seat,hand in enumerate(hands):
                chosen = selected(seed,c,seat,rep,header["bank_size"])
                check(chosen == row["components"][rep][seat], "wrong lifetime snapshot ticket")
                wanted = witnesses.setdefault(chosen,{})
                support += reference.trace(hand,seed,c,field,seat,header["arm"],row["stacks"],
                    header["sizing"],row["nets"][rep][seat],row["rakes"][rep][seat],wanted,
                    version="zoom8-mixed-depth-v2")
    check(np.array_equal(support,row["support"]), "bank support differs from raw selected observations")
    return support


def finish(manifest_path,witnesses):
    manifest_path=Path(manifest_path)
    doc=read(manifest_path)
    signs=Counter()
    for index,wanted in witnesses.items():
        component=doc["components"][index]
        path=manifest_path.parent/component["path"]
        check(component["sha256"]==sha(path),"independent component SHA mismatch")
        reference.disk_witnesses(path,wanted)
        for row in wanted.values():
            signs["rows"]+=1
            if row is None:
                signs["absent"]+=1
                continue
            signs["has_negative"]+=int(any(w<0 for w in row))
            signs["no_positive" if max(row)<=0 else "with_positive"]+=1
    return dict(components_with_queries=len(witnesses),bank_digest=sha(manifest_path),rows=dict(signs))


def verify_engineering():
    from engineering import BASE
    f=read(BASE/"freeze.json")
    result={}
    for arm,meta in f["models"].items():
        if not arm.startswith("bank-"):
            continue
        path=BASE/"dev"/(arm+".jsonl")
        geometry=Path(meta["file"])
        check(sha(geometry)==meta["sha256"],"engineering bank changed")
        witnesses={}
        checked=0
        with path.open("rb") as stream:
            header=json.loads(next(stream))
            for item in stream:
                row=json.loads(item)
                if row["type"]=="cluster":
                    audit_row(row,header,witnesses,geometry)
                    checked+=32
        check(checked==1536,"engineering hand sample incomplete")
        result[arm]=dict(raw_sha256=sha(path),hands_checked=checked,**finish(geometry,witnesses))
    check(all(v["rows"].get("has_negative",0)>0 and v["rows"].get("absent",0)>0 for v in result.values()),
          "engineering verification did not exercise signed and missing rows")
    obj=dict(accepted=True,arms=result,engineering_freeze_sha256=sha(BASE/"freeze.json"),
             verifier_sha256=sha(Path(__file__)),actual_checked_hands=3072)
    publish(BASE/"verified.json",obj)
    return obj


if __name__=="__main__":
    print(json.dumps(verify_engineering()))
