"""Run the frozen scorer after verifying the prior experiment with verify_input.py OUT."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from verify_input import BASE, HERE, PROTOCOL, RUN, digest


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def guarded(cmd, out, limits):
    def check():
        if psutil.virtual_memory().available < limits["min_host_available_gib"] * 1024**3:
            raise RuntimeError("system memory floor")
        if shutil.disk_usage(out).free < limits["min_free_disk_gib"] * 1024**3:
            raise RuntimeError("disk floor")
    check()
    env = {**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"}
    with subprocess.Popen(cmd, env=env) as process:
        try:
            while process.poll() is None:
                check()
                time.sleep(.10)
        except BaseException:
            process.terminate()
            raise
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)


def run(out, parent):
    protocol_path = HERE / "crossover_protocol.json"
    p = read(protocol_path)
    executable = HERE / "target/release/cap_cross.exe"
    evidence = read(out / "verified-input.json")
    baseline = read(parent / "integration.json")
    if not (digest(PROTOCOL) == evidence["protocol_sha256"] == baseline["protocol_sha256"] == p["parent_protocol_sha256"]):
        raise ValueError("prior protocol mismatch")
    frozen = [parent/"reject-3.delta", parent/"shared-3.delta"]
    frozen_hashes = [digest(f) for f in frozen]
    if frozen_hashes != [p["reject_delta_sha256"], p["shared_delta_sha256"]]:
        raise ValueError("frozen delta mismatch")
    labels = {"RR":"reject", "RS":"old_reject_new_shared", "SR":"old_shared_new_reject", "SS":"shared"}
    d = out/"diagnostic"
    d.mkdir()
    manifest = {"protocol_sha256":digest(protocol_path), "binary_sha256":digest(executable),
                "input_deltas_sha256":frozen_hashes, "reproduced":{}, "raw":{}}
    save(out/"preflight.json", manifest)

    def play(arm, snapshot, settings, folder):
        label = labels[arm]
        destination = folder/f"{label}-{snapshot}.jsonl"
        guarded([executable,RUN/"config.json",BASE,*frozen,arm,str(settings["seed"]),
                 str(snapshot*4096),"4096",destination,str(p["threads"])],out,p["limits"])
        h = digest(destination)
        manifest["raw"][str(destination.relative_to(out))] = h
        return h

    def score(mode, settings, folder):
        result = out / f"{mode}-score.json"
        guarded([sys.executable,"-B",HERE/"crossover_score.py",mode,folder,result,
                 "--expected-seed",str(settings["seed"])],out,p["limits"])
        return read(result)["scores"]

    diag = p["diagnostic"]
    for arm in ["RR", "SS"]:
        h = play(arm,3,diag,d)
        expected = baseline["raw_shard_sha256"][labels[arm]][3]
        if h != expected or digest(parent/f"{labels[arm]}-3.jsonl") != expected:
            raise ValueError(f"failed frozen raw replay for {arm}")
        manifest["reproduced"][arm] = h
    for arm in ["RS","SR"]:
        play(arm,3,diag,d)
    ds = score("diagnostic",diag,d)
    lag = ds["synthetic_stochastic_lag"]["contrasts"]
    rank = ds["rank_price_tree"]["contrasts"]
    gates = read(PROTOCOL)["adopt_pilot_gates"]
    rs_tail = rank["RS-RR"]
    positive_lag = lag["RS-RR"]["net_delta_ci95_bb100"][0] > 0
    tail_improves = rs_tail["cvar_delta_bb_hand"] > rank["SS-RR"]["cvar_delta_bb_hand"]
    tail_recovers = rs_tail["cvar_delta_bb_hand"] >= 0 or rs_tail["cvar_delta_ci95_bb_hand"][0] >= gates["tail_delta_ci_lower_at_least_bb_per_hand"]
    nominee = positive_lag and tail_improves and tail_recovers
    decision = {"positive_lag_gain":positive_lag, "rank_tail_improves_over_SS":tail_improves,
                "rank_tail_recovery_criterion":tail_recovers, "candidate_nominated":nominee,
                "fresh_test_run":False, "integrate_training_change":False}
    if nominee:
        fresh = p["fresh_confirmatory"]
        folder = out/"holdout"
        folder.mkdir()
        for k in range(4):
            for arm in fresh["arms"]:
                play(arm,k,fresh,folder)
        panels = score("holdout",fresh,folder)
        def rs(name):
            return panels[name]["contrasts"]["RS-RR"]
        held = {"overall_net":rs("all")["net_delta_bb100"] >= gates["overall_min_bb100"] and rs("all")["net_delta_ci95_bb100"][0] > 0,
                "pooled_tail":rs("all")["cvar_delta_ci95_bb_hand"][0] >= gates["tail_delta_ci_lower_at_least_bb_per_hand"],
                "rank_tail":rs("rank_price_tree")["cvar_delta_ci95_bb_hand"][0] >= gates["tail_delta_ci_lower_at_least_bb_per_hand"],
                "lag_positive_net":rs("synthetic_stochastic_lag")["net_delta_ci95_bb100"][0] > 0}
        for name in read(PROTOCOL)["fields"]:
            held[name+"_net"] = rs(name)["net_delta_ci95_bb100"][0] >= gates["each_source_delta_ci_lower_at_least_bb100"]
        decision.update(fresh_test_run=True,holdout_gates=held,confirmed_frozen_play_candidate=all(held.values()))
    if [digest(f) for f in frozen] != frozen_hashes:
        raise ValueError("frozen inputs changed")
    save(out/"decision.json",decision)
    save(out/"manifest.json",manifest)
    print(json.dumps(decision,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("prior_output",type=Path)
    args = parser.parse_args()
    run(args.output,args.prior_output)
