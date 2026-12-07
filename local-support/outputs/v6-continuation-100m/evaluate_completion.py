"""Post-export evaluation of the 7M and 100M V6 checkpoints, paired by full deal."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import psutil
from frozen_scoring import matched

OUT = Path(__file__).resolve().parent
BUNDLE = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
PILOT = BUNDLE / "experiments/generated/v6-local-pilot-700w-seed11"
EXE = BUNDLE / "bin/evaluate.exe"
FIELDS = ["rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag"]


def read(path):
    return json.loads(path.read_bytes())


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def verify_model(job, it, setup_hash):
    seed = job / "seed-11"
    path = seed / "exports" / str(it) / "policy.bin"
    raw = seed / "checkpoints" / f"checkpoint-{it}"
    marker = read(raw / "complete.json")
    meta = read(Path(str(path) + ".export.json"))
    require(hashfile(seed / "setup.json") == marker["config_sha256"] == meta["config_sha256"] == setup_hash, "configuration binding")
    require(marker["iteration"] == meta["iteration"] == it and meta["seed"] == marker["seed"] == 11 and
            meta["mode"] == "average_or_uniform" and meta["rules"] == marker["rules"] == "zoom8-mixed-depth-v6", "model identity")
    for key, file in [("checkpoint_sha256","blueprint.bin"), ("preflop_fill_sha256","preflop-fill.bin"), ("snapshot_sha256","snapshots.sum")]:
        require(hashfile(raw / file) == marker[key] == meta[key], key)
    require(hashfile(path) == meta["policy_sha256"], "policy hash")
    return path, meta["policy_sha256"]


def capacity():
    require(psutil.virtual_memory().available >= 4 * 2**30 and shutil.disk_usage(OUT).free >= 50 * 2**30,
            "evaluation resource floor reached")


def run_native(path, job, models, n, seed):
    capacity()
    require(shutil.disk_usage(OUT).free > 51 * 2**30, "no output headroom")
    args = [str(EXE),str(job/"seed-11/setup.json"),str(BUNDLE/"buckets"),str(n),str(seed),str(path),*map(str,models)]
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    with subprocess.Popen(args, env=env, creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            while True:
                try:
                    code = proc.wait(timeout=1)
                    require(code == 0, f"evaluator exited {code}")
                    return
                except subprocess.TimeoutExpired:
                    capacity()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def fallback(coverage):
    # [arms, clusters, source(s), (total decisions, missing keys, empty records)]
    counts = coverage.reshape(2, len(coverage[0]), -1, 3).sum(axis=2)
    totals = counts.sum(axis=1)
    require(np.all(totals[:, 0] > 0), "missing preflop decisions")
    ratio = totals[:, 1:].sum(axis=1) / totals[:, 0]
    infl = (counts[:, :, 1:].sum(axis=2) - ratio[:, None]*counts[:, :, 0]) / counts[:, :, 0].mean(axis=1)[:, None]
    diff = 100*(ratio[1]-ratio[0])
    margin = 1.95996398454 * 100 * (infl[1]-infl[0]).std(ddof=1) / np.sqrt(counts.shape[1])
    return {"early_pct":100*ratio[0],"late_pct":100*ratio[1],"delta_percentage_points":diff,
            "delta_ci95_percentage_points":[diff-margin,diff+margin],"counts_early_late":totals.tolist(),
            "columns":["hero_preflop_decisions","missing_key","empty_record"]}


def score(path, models, hashes, n, seed):
    arms = list(map(str, models))
    ticks = np.empty((2,n,3,8), dtype=np.int32)
    cov = np.empty((2,n,3,3), dtype=np.int64)
    seen = np.zeros((2,n,3), dtype=bool)
    sums, integrity = set(), set()
    with path.open("rb") as f:
        meta = json.loads(next(f))
        require(meta["deck_seed"]==seed and meta["clusters_per_field"]==n and meta["hero_rotations"]==8 and
                meta["fields"]==3 and meta["unknown_policy"]=="uniform" and meta["original_bb_ticks"]==200 and
                meta["models"]==arms and meta["model_sha256"]==dict(zip(arms,hashes,strict=True)), "native protocol")
        for row in map(json.loads, f):
            if row.get("arm") not in arms:
                continue
            kind = row["type"]
            a = arms.index(row["arm"])
            if kind=="model_integrity":
                require(row["sha256"]==hashes[a] and row["unchanged_after_evaluation"] and a not in integrity, "native integrity")
                integrity.add(a)
            elif kind=="summary":
                require(row["accepted"] and row["complete_hands"] == n*24 and a not in sums, "invalid native summary")
                sums.add(a)
            elif kind=="cluster":
                c = row["cluster"]
                s = FIELDS.index(row["field"])
                require(0<=c<n and not seen[a,c,s] and row["complete_hands"]==8 and len(row["returns_ticks"])==8, "incomplete, duplicate or out-of-range cluster")
                require(row["illegal_count"]==row["conservation_failures"]==0 and row["shape_mismatch_by_street"]==[0,0,0,0], "invalid actions or settlement")
                d, m, z, h = [row[k][0] for k in ("hero_decisions_by_street","missing_by_street","empty_export_weights_by_street","matched_by_street")]
                require(d==m+h and 0<=z<=h and m>=0, "invalid coverage counts")
                seen[a,c,s]=True
                ticks[a,c,s]=row["returns_ticks"]
                cov[a,c,s]=[d,m,z]
    require(seen.all() and sums==integrity=={0,1}, "missing paired results")
    def compare(t,c):
        stats=matched(t[0],t[1])
        return dict(net_bb100_early=stats["early_bb100"]["estimate"], net_bb100_late=stats["late_bb100"]["estimate"],
                    delta_bb100=stats["gain_bb100"], worst10_bb_per_hand_early=stats["early_tail"]["cvar10_bb"],
                    worst10_bb_per_hand_late=stats["late_tail"]["cvar10_bb"],
                    delta_worst10_bb_per_hand=stats["cvar10_gain_bb"], delta_worst10_ci95=stats["cvar10_gain_ci95_bb"],
                    preflop_fallback=fallback(c))
    return dict(equal_weight_pool=compare(ticks,cov),
                by_source={field:compare(ticks[:,:,s],cov[:,:,s]) for s,field in enumerate(FIELDS)},
                paired_hands_per_model=n*24, independent_deal_clusters=n, illegal=0, settlement_errors=0, action_count_errors=0)


def save_text(receipt):
    def relation(bounds, positive_good):
        lo, hi = bounds
        if lo <= 0 <= hi:
            return "区间跨过或包含零，方向尚不确定"
        return "改善" if (lo > 0) == positive_good else "退步"

    def numbers(change, ci, unit):
        return f"{change:+.2f} {unit}，95% 配对区间 [{ci[0]:+.2f}, {ci[1]:+.2f}]"

    lines = ["V6 自我对弈模型，种子 11，700 万次 → 1 亿次。",
             f"每个模型 {receipt['paired_hands_per_model']:,} 手，按 {receipt['independent_deal_clusters']:,} 个独立牌序簇计算区间。",
             "三类冻结模拟对手同牌换座。收益含抽水；尾部取收益最低 10% 的完整手牌，两个模型分别选取自己的最差 10%。",
             "翻前回退率按实际决策数加权，越低越好。差值均为 1 亿次减 700 万次。分组区间仅供描述。"]
    names = ["三组等权合计", "牌力与价格型", "预算型", "随机松凶型"]
    for name, v in zip(names, [receipt["equal_weight_pool"], *(receipt["by_source"][f] for f in FIELDS)], strict=True):
        z=v["preflop_fallback"]
        n=receipt["paired_hands_per_model"] if name==names[0] else receipt["paired_hands_per_model"]//3
        early, late=z["counts_early_late"]
        delta=v["delta_bb100"]
        w=v["delta_worst10_ci95"]
        lines.extend(["", f"{name}（每个模型 {n:,} 手）",
            f"整手净收益 {v['net_bb100_early']:.2f} → {v['net_bb100_late']:.2f} BB/100，差 " +
               numbers(delta["estimate"],delta["ci95"],"BB/100")+"，"+relation(delta["ci95"],True)+"。",
            f"最差 10% 平均每手 {v['worst10_bb_per_hand_early']:.2f} → {v['worst10_bb_per_hand_late']:.2f} BB，差 " +
               numbers(v["delta_worst10_bb_per_hand"],w,"BB/手")+"，"+relation(w,True)+"。",
            f"翻前回退 {sum(early[1:]):,}/{early[0]:,} ({z['early_pct']:.2f}%) → {sum(late[1:]):,}/{late[0]:,} ({z['late_pct']:.2f}%)，差 " +
               numbers(z["delta_percentage_points"],z["delta_ci95_percentage_points"],"个百分点")+"，"+relation(z["delta_ci95_percentage_points"],False)+"。"])
    lines.extend(["", "此次评估检验这一个训练种子在三类合成对手上的变化，真人牌力仍待独立检验。"])
    temp=OUT/"comparison.zh.txt.partial"
    temp.write_text("\n".join(lines)+"\n", encoding="utf-8-sig")
    os.replace(temp,OUT/"comparison.zh.txt")


def main(job):
    from msvcrt import locking, LK_NBLCK, LK_UNLCK
    protocol_path=OUT/"evaluation-protocol.json"
    plan=read(protocol_path)
    require(plan["fields"]==FIELDS and hashfile(EXE)==plan["evaluator_sha256"] and
            hashfile(OUT/"frozen_scoring.py")==plan["scorer_sha256"], "changed frozen evaluator/scorer")
    job=job.resolve()
    old, old_hash=verify_model(PILOT,plan["old_iteration"],plan["setup_sha256"])
    final, final_hash=verify_model(job,plan["new_iteration"],plan["setup_sha256"])
    require(old_hash==plan["old_policy_sha256"], "changed 7M policy")
    binding=dict(job=str(job), models=[str(old),str(final)], model_hashes=[old_hash,final_hash],
                 protocol_sha256=hashfile(protocol_path), evaluator_sha256=hashfile(EXE))
    result=OUT/"comparison.json"
    with (OUT/"evaluation.lock").open("a+b") as lock:
        lock.seek(0)
        locking(lock.fileno(),LK_NBLCK,1)
        try:
            if result.is_file():
                receipt=read(result)
                require(receipt["identity"]==binding,"existing result belongs to another final run")
                save_text(receipt)
                return
            with tempfile.TemporaryDirectory(prefix="evaluate-",dir=OUT) as td:
                temp=Path(td)
                raw=temp/"paired.jsonl"
                run_native(raw,job,[old,final],plan["clusters"],plan["deck_seed"])
                scored=score(raw,[old,final],[old_hash,final_hash],plan["clusters"],plan["deck_seed"])
                compressed=temp/"paired.jsonl.gz"
                with raw.open("rb") as inp,gzip.open(compressed,"wb",compresslevel=2) as out:
                    shutil.copyfileobj(inp,out)
                receipt=dict(identity=binding, raw_sha256=hashfile(raw), raw_gzip_sha256=hashfile(compressed),
                             protocol=plan, **scored)
                ready=temp/"comparison.json"
                ready.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")
                os.replace(compressed,OUT/"paired.jsonl.gz")
                os.replace(ready,result)
                save_text(receipt)
        finally:
            lock.seek(0)
            locking(lock.fileno(),LK_UNLCK,1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job",type=Path,required=True)
    main(parser.parse_args().job)
