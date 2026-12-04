"""Descriptive lower-tail check on the already completed intervention ledger."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from confirm import HERE, OUT, SEEDS, FIELDS, SELECTED, check, publish, read, sha

spec = importlib.util.spec_from_file_location("paired_risk", HERE.parent/"zoom8-multiseed-payoff-v1/score.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


def summarize():
    selection = read(SELECTED)
    confirmation = read(HERE/"confirmation.json")
    n = selection["clusters"]
    net = np.empty((3, 2, 3, n, 8), dtype=np.int32)
    for j, seed in enumerate(SEEDS):
        path = OUT/f"switch-{seed}.jsonl"
        check(sha(path) == confirmation["raw_sha256"][path.name], "unbound intervention ledger")
        with path.open("rb") as stream:
            check(json.loads(next(stream))["selection_sha256"] == sha(SELECTED), "wrong selection")
            for c in range(n):
                for i in range(2):
                    row = json.loads(next(stream))
                    check((row["c"],row["f"]) == (c,i+1), "unpaired deal")
                    net[j,i,:,c] = row["net"]
            check(json.loads(next(stream))["type"] == "summary" and next(stream,None) is None, "invalid trailer")
    fields = {}
    for i, name in enumerate(FIELDS):
        early, late, switched = net[:,i].swapaxes(0,1)
        risk = paired.paired_group(late,switched)
        check(abs(risk["delta"]["net_bb100"]-confirmation["fields"][name]["recovery_bb100"])<1e-9, "inconsistent mean")
        fields[name] = dict(pure_late_minus_early_bb100=paired.paired_group(early,late)["delta"],
                            switch_tail_bb_per_hand=risk["tail_difference"],
                            switch_full_stack_loss=risk["full_stack_loss_pct"])
    return dict(analysis="Post-hoc descriptive risk check on the two frozen interventions, no new hands or promotion gates",
                confirmation_sha256=sha(HERE/"confirmation.json"), fields=fields)


if __name__=="__main__":
    publish(HERE/"confirmation-risk.json", summarize())
