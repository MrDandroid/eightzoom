"""Isolated, single-seed comparison on the seed-11 diagnostic deck. No final holdout access."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json
from pathlib import Path
import sys
import subprocess
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "v6-150m-to-300m-local-validation"
REF = HERE.parent / "v6-seed11-complete-review" / "learning"
EV = ROOT / "evaluation"
sys.path.insert(0, str(EV))
import evaluate as ev
from scoring import score

def save(name, item):
    with (HERE / name).open("x", encoding="utf8") as out:
        json.dump(item, out, indent=2, allow_nan=False)

def main():
    ev.resources()
    protocol = ev.read(ROOT/"protocol.json")
    ref = ev.read(REF/"readout-plan.json")
    n, deck = ref["clusters"], ref["deck_seed"]
    assert deck == 7139150273906614120 and n == 131072 and not ref["used_for_formal_gate"]
    assert deck != protocol["primary_evaluation"]["deck_seed"]
    assert ev.sha(ROOT/"protocol.json") == ev.PROTOCOL
    assert ev.sha(ev.NATIVE) == ev.EXPECTED_NATIVE and ev.sha(EV/"scoring.py") == ev.EXPECTED_SCORE
    inp = ev.read(REF/"input.json")
    # Opponents stay at 150M. Only the second seat-identity model pair changes.
    inp["models"][1] = dict(inp["models"][0])
    inp["mode"] = "seed22_only_same_diagnostic_decks_as_seed11"
    for idx, seed in enumerate((11, 22, 33)):
        row = inp["models"][2*idx]
        ev.check_export(seed,150000000,row["path"],expected=protocol["parent_model_sha256"][str(seed)])
        assert row == inp["models"][2*idx+1]
    ck = ROOT/"jobs/seed-22"
    exp = ROOT/"exports/22"
    parent_ck = ev.PRIOR/"jobs/seed-22/checkpoint-150000000"
    assert ev.sha(parent_ck/"complete.json") == protocol["parent_checkpoint_marker_sha256"]["22"]
    ex = ev.read(ck/"extension.json")
    assert ex["from_iteration"]==150000000 and ex["target_iteration"]==300000000 and ex["seed"]==22
    assert ex["parent_marker_sha256"]==ev.sha(parent_ck/"complete.json")
    assert ev.sha(exp/"150000000/policy.bin")==inp["models"][2]["sha256"]
    assert ev.read(ROOT/"preflight.json")["seeds"]["22"]["matched_frozen_export"]
    model, metadata = ev.check_export(22,300000000,exp/"300000000/policy.bin",ck/"checkpoint-300000000")
    marker = ev.read(ck/"checkpoint-300000000/complete.json")
    assert metadata["config_sha256"]==ev.sha(ck/"config.json")==ex["config_sha256"]
    assert marker["snapshot_count"]==169 and marker["last_snapshot_iteration"]==298592000
    for step, avg_count in ((151032000,84),(300000000,169)):
        receipt=ev.read(exp/str(step)/"validated.json")
        assert receipt["iteration"]==step and receipt["seed"]==22 and receipt["snapshot_count"]==avg_count
        assert receipt["protocol_sha256"]==ev.PROTOCOL and receipt["extension_sha256"]==ev.sha(ck/"extension.json")
        assert receipt["policy_sha256"]==ev.sha(exp/str(step)/"policy.bin")
    inp["models"][3] = model
    save("plan.json",dict(seed=22,iterations=[150000000,300000000],clusters=n,deck=deck,
         deck_origin=str(REF/"readout-plan.json"),formal_holdout=False,threads=2,priority="below normal",
         endpoints=["B-A whole net BB/100","B-H both supported net BB/100","worst 10% B-A BB/hand"],
         frozen_evaluator=ev.EXPECTED_NATIVE,frozen_scoring=ev.EXPECTED_SCORE,
         rules_and_final_gates=ev.PROTOCOL,checkpoint_verified=True))
    save("input.json",inp)
    command=[str(ev.NATIVE),str(HERE/"input.json"),str(n),str(deck),str(HERE),"2"]
    start=time.monotonic()
    with (HERE/"native.log").open("xb") as f, subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,
         creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW) as child:
        try:
            while child.poll() is None:
                ev.resources()
                time.sleep(1)
            assert child.returncode==0
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    run=ev.read(HERE/"run.json")
    assert run["input"]==inp and run["deck_seed"]==deck and run["clusters"]==n
    assert run["model_hashes"]==[m["sha256"] for m in inp["models"]]
    assert run["after_rake"] and run["bb_ticks"]==200 and run["hands"]==144*n
    assert run["illegal_moves"]==run["settlement_errors"]==0
    assert run["data_sha256"]==ev.sha(HERE/"data.bin") and (HERE/"data.bin").stat().st_size==n*1152
    for orient,lineup in enumerate(run["lineups_hero_seat_0_parent"][1]):
        assert lineup==[2]+[[0,4][(j+orient)%2] for j in range(7)]
    groups=score(HERE/"data.bin",n)
    ledger=np.memmap(HERE/"data.bin",mode="r",dtype="<i4",shape=(n,3,2,8,3,2))
    for idx in (0,2):
        x=ledger[:,idx]
        assert np.array_equal(x[:,:,:,0,:],x[:,:,:,1,:]) and np.array_equal(x[:,:,:,1,:],x[:,:,:,2,:])
    # Cross-check both mean differences and their paired intervals with the seed-11 independent scorer.
    sys.path.insert(0,str(REF.parent/"qa"))
    from verify import metric
    independent=metric(ledger[:,1,:,:,:,0],np.array([1,1]),["A","B","H"])
    g=groups["22"]
    for metric_key, ref_key in (("net_bb100","net"),("tail_bb_hand","tail")):
        for endpoint in ("B-A","B-H","H-A"):
            v=g[metric_key][endpoint]
            assert np.allclose([v["point"],*v["ci95"]],independent[ref_key][endpoint],rtol=0,atol=1e-9)
    save("result.json",dict(seed=22,used_for_final_gate=False,deck_clusters=n,hands_per_policy=g["hands_per_arm"],
         scored_seed_hands=48*n,other_seed_arms_verified_identical=True,
         overall=g["net_bb100"],worst_decile_bb_per_hand=g["tail_bb_hand"],
         orientations=[groups["22:orientation_"+str(i)] for i in range(2)],
         independently_rescored=True,illegal_moves=0,settlement_errors=0,
         model_sha256=model["sha256"],ledger_sha256=run["data_sha256"],
         snapshots=marker["snapshot_count"],elapsed_seconds=time.monotonic()-start))
    print(json.dumps(g,indent=2))

if __name__ == "__main__":
    main()
