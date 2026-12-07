"""Evaluate completed V6 seeds with a single frozen deal schedule. Never starts training."""
import argparse
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import time

import numpy as np
import psutil

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent.parent / "v6-continuation-100m"
BUNDLE = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
GENERATED = BUNDLE / "experiments/generated"
SEED11 = (GENERATED / "v6-local-pilot-700w-seed11/seed-11",
          GENERATED / "zoom8-mixed-v6-desktop/run-1/seed-11")
NATIVE = BUNDLE / "bin/evaluate.exe"
PROTOCOL = OUT / "protocol.json"
PROTOCOL_HASH = "375d3460e2b0a71e20e0740c94f2c38d294c099de1d5d19c440c246a25edd0e4"
ZH = OUT / "验收结果.txt"
FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
SOURCE_LABEL = dict(zip(FIELDS, ("牌力与价格型", "预算型", "随机松凶型"), strict=True))
Z = 1.959963984540054

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def atomic_text(path, value, encoding="utf8"):
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_text(value, encoding=encoding)
    os.replace(tmp, path)

def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

def progress(phase, **data):
    atomic_json(OUT / "progress.json", dict(phase=phase, time_unix=time(), **data))

def frozen_code():
    require(digest(PROTOCOL) == PROTOCOL_HASH, "frozen protocol changed")
    plan = read(PROTOCOL)
    require(digest(NATIVE) == plan["native_sha256"], "frozen evaluator changed")
    require(digest(PREVIOUS / "evaluate_completion.py") == plan["results_loader_sha256"]
            and digest(PREVIOUS / "frozen_scoring.py") == plan["frozen_scoring_sha256"], "frozen scoring changed")
    require(plan["deck_seed"] not in plan["old_deck_seeds"], "deck seed used previously")
    sys.path.insert(0, str(PREVIOUS))
    scoring = importlib.import_module("evaluate_completion")
    require(Path(scoring.__file__).resolve() == PREVIOUS / "evaluate_completion.py", "unexpected scorer import")
    return plan, scoring

def verify_seed(run_root, seed, plan):
    if seed == 11:
        folders = SEED11
    else:
        folders = (run_root / f"seed-{seed}",) * 2
    reference = SEED11[1] / "setup.json"
    require(digest(reference) == plan["reference_config_sha256"], "frozen seed 11 setup changed")
    ref = read(reference)
    models, hashes = [], []
    for i, (folder, stage) in enumerate(zip(folders, plan["stages"], strict=True)):
        config = folder / "setup.json"
        cfg = read(config)
        require(cfg == dict(ref, seed=seed), f"seed {seed}: config differs from seed 11 beyond seed")
        model = folder / "exports" / str(stage) / "policy.bin"
        archive = "audit-checkpoints" if seed != 11 and i == 0 else "checkpoints"
        ck = folder / archive / f"checkpoint-{stage}"
        meta = read(model.with_name("policy.bin.export.json"))
        marker = read(ck / "complete.json")
        require(marker["iteration"] == meta["iteration"] == stage and marker["seed"] == meta["seed"] == seed
                and marker["rules"] == meta["rules"] == cfg["format"] == "zoom8-mixed-depth-v6"
                and meta["mode"] == "average_or_uniform", f"seed {seed}: wrong model identity")
        require(marker["config_sha256"] == meta["config_sha256"] == digest(config)
                and marker["bucket_hashes"] == meta["bucket_hashes"] == cfg["bucket_hashes"]
                and marker["mixed_depth"] == meta["mixed_depth"] == cfg["mixed_depth"],
                f"seed {seed}: state/config mismatch")
        require(marker["runtime_threads"] == 20 and not marker["teacher_used"]
                and not marker["full"] and marker["collisions"] == 0,
                f"seed {seed}: thread/teacher/store integrity")
        for field, name in (("checkpoint_sha256","blueprint.bin"), ("snapshot_sha256","snapshots.sum"),
                            ("preflop_fill_sha256","preflop-fill.bin")):
            require(digest(ck / name) == marker[field] == meta[field], f"seed {seed}: invalid {field}")
        h = digest(model)
        require(h == meta["policy_sha256"] and (seed != 11 or h == plan["reference_exports"][i]),
                f"seed {seed}: invalid export checksum")
        models.append(model)
        hashes.append(h)
    return folders[-1] / "setup.json", models, hashes

def capacity(headroom=False):
    require(psutil.virtual_memory().available >= 4 * 2**30, "system available RAM below 4 GiB")
    require(shutil.disk_usage(OUT).free >= (51 if headroom else 50) * 2**30, "disk headroom exhausted")

def run_native(config, models, ledger, plan):
    capacity(True)
    args = [str(NATIVE), str(config), str(BUNDLE / "buckets"), str(plan["clusters"]),
            str(plan["deck_seed"]), str(ledger), *map(str, models)]
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    with subprocess.Popen(args, env=env, creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            while True:
                try:
                    code = proc.wait(timeout=1.0)
                    require(code == 0, f"native evaluator exited {code}")
                    return
                except subprocess.TimeoutExpired:
                    capacity()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

def late_ledger(path, final_arm, n, compressed):
    returns = np.empty((n, 3, 8), dtype=np.int32)
    coverage = np.empty((n, 3, 2), dtype=np.int32)
    seen = np.zeros((n, 3), dtype=bool)
    with (gzip.open(path,"rb") if compressed else path.open("rb")) as stream:
        for line in stream:
            if b'"type":"cluster"' not in line:
                continue
            row=json.loads(line)
            if row["arm"] != final_arm:
                continue
            c, f = row["cluster"], FIELDS.index(row["field"])
            require(0 <= c < n and not seen[c,f], "invalid late cluster")
            returns[c,f] = row["returns_ticks"]
            coverage[c,f] = (row["hero_decisions_by_street"][0],
                             row["missing_by_street"][0]+row["empty_export_weights_by_street"][0])
            seen[c,f] = True
    require(seen.all(), "missing late clusters")
    return returns, coverage

def absolute_rate(coverage):
    clusters = coverage.reshape(len(coverage), -1, 2).sum(axis=1)
    totals = clusters.sum(axis=0)
    require(totals[0] > 0, "no preflop decisions")
    p = totals[1] / totals[0]
    score = (clusters[:,1] - p * clusters[:,0]) / clusters[:,0].mean()
    se = score.std(ddof=1) / np.sqrt(len(score))
    # A purely zero variance sample provides no support for a zero-width rare-event interval.
    ci = ([max(0.,100*(p-Z*se)),min(100.,100*(p+Z*se))] if se > 0 else [0.,100.])
    return dict(pct=100*p, ci95_pct=ci, triggers=int(totals[1]), decisions=int(totals[0]))

def direction(ci):
    return "支持" if ci[0] > 0 else ("相反" if ci[1] < 0 else "未分清")

def reproduce(metrics, limit):
    rate = metrics["final_rate"]["ci95_pct"]
    change = metrics["preflop_fallback"]["delta_ci95_percentage_points"]
    low = "支持" if rate[1] <= limit and change[1] < 0 else "未分清"
    if rate[0] > limit or change[0] > 0:
        low = "相反"
    return dict(low_fallback=low, net=direction(metrics["delta_bb100"]["ci95"]),
                worst10=direction(metrics["delta_worst10_ci95"]))

def score_one(seed, binding, config, models, hashes, plan, scoring):
    scorefile = OUT / f"seed-{seed}-score.json"
    archive = OUT / f"seed-{seed}-paired.jsonl.gz"
    if scorefile.exists():
        value = read(scorefile)
        require(value["binding"] == binding and digest(archive) == value["archive_sha256"],
                f"seed {seed}: previous output does not match; refusing reuse")
        return value
    with tempfile.TemporaryDirectory(prefix=f"evaluate-{seed}-",dir=OUT) as td:
        partial = Path(td)
        ledger = partial / "paired.jsonl"
        run_native(config, models, ledger, plan)
        capacity()
        result = scoring.score(ledger, models, hashes, plan["clusters"], plan["deck_seed"])
        _, counts = late_ledger(ledger, str(models[-1]), plan["clusters"], False)
        for i, stat in enumerate([result["equal_weight_pool"], *(result["by_source"][f] for f in FIELDS)]):
            stat["final_rate"] = absolute_rate(counts if i==0 else counts[:,i-1])
            require(abs(stat["final_rate"]["pct"] - stat["preflop_fallback"]["late_pct"]) < 1e-9,
                    "fallback rate disagrees with original scorer")
        result["repeatability"] = reproduce(result["equal_weight_pool"],plan["low_fallback_pct"])
        compressed = partial / "paired.jsonl.gz"
        with ledger.open("rb") as inp, compressed.open("wb") as dest, gzip.GzipFile(
                fileobj=dest, mode="wb", filename="", compresslevel=1,mtime=0) as out:
            shutil.copyfileobj(inp, out, 1024*1024)
        result.update(binding=binding, raw_sha256=digest(ledger), archive_sha256=digest(compressed))
        os.replace(compressed, archive)
        atomic_json(scorefile, result)
        return result

def estimate_text(point, bounds):
    return f"{point:+.2f} [{bounds[0]:+.2f}, {bounds[1]:+.2f}]"

def chinese(result):
    lines = ["V6 三种子同牌验收", result["decision"],
             "每个检查点 786,432 手，32,768 个独立牌序簇。按原始 BB 扣抽水，同牌换座，三类合成对手等权。",
             "括号内为按牌序簇配对的 95% 区间；1 亿次的翻前绝对回退率另报 95% 区间。"]
    for seed, receipt in result["seeds"].items():
        lines.append(f"\n种子 {seed}，700 万次 → 1 亿次")
        for field, v in [("三组合计", receipt["equal_weight_pool"]),
                          *((SOURCE_LABEL[f], receipt["by_source"][f]) for f in FIELDS)]:
            f = v["final_rate"]
            lines.extend([field, f"  翻前回退 {v['preflop_fallback']['early_pct']:.4f}% → {f['pct']:.4f}%"
                f"  [{f['ci95_pct'][0]:.4f}%, {f['ci95_pct'][1]:.4f}%]，末期 {f['triggers']:,}/{f['decisions']:,} 次。",
                f"  整手净收益 {v['net_bb100_early']:.2f} → {v['net_bb100_late']:.2f} BB/100，差 "
                + estimate_text(v["delta_bb100"]["estimate"], v["delta_bb100"]["ci95"]),
                f"  最差 10% 平均每手 {v['worst10_bb_per_hand_early']:.2f} → {v['worst10_bb_per_hand_late']:.2f} BB，差 "
                + estimate_text(v["delta_worst10_bb_per_hand"],v["delta_worst10_ci95"])])
        gate=receipt["repeatability"]
        lines.append(f"  低回退 {gate['low_fallback']}；净收益改善 {gate['net']}；尾部改善 {gate['worst10']}。")
    lines.append("\n1 亿次最终存档在同一批牌上与种子 11 的直接差异")
    for key, v in result["final_vs_seed11"].items():
        lines.append(f"种子 {key} 减 11，净收益差 " + estimate_text(v["net_delta_bb100"]["estimate"],v["net_delta_bb100"]["ci95"])
                     + " BB/100，最差 10% 平均每手差 " + estimate_text(v["worst10_delta_bb"],v["worst10_ci95_bb"]) + " BB。")
    lines.append("\n以上区间反映固定检查点在这些合成对手上的牌序误差。三个训练种子的一致性单独判读，真人牌力仍待独立验证。")
    return "\n".join(lines)+"\n"

def evaluate(root):
    plan, scoring = frozen_code()
    capacity(True)
    verified = {s:verify_seed(root,s,plan) for s in plan["training_seeds"]}
    require(len({h for _,_,hashes in verified.values() for h in hashes}) == 6,
            "expected six distinct independently obtained exports")
    results, late = {}, {}
    for seed, (config, models, hashes) in verified.items():
        progress("验收中", training_seed=seed)
        binding = dict(seed=seed, protocol_sha256=PROTOCOL_HASH, sources=list(map(str,models)),
                       exports_sha256=hashes, setup_sha256=digest(config), evaluation_script_sha256=digest(Path(__file__)))
        results[seed] = score_one(seed,binding,config,models,hashes,plan,scoring)
        late[seed], _ = late_ledger(OUT/f"seed-{seed}-paired.jsonl.gz",str(models[-1]),plan["clusters"],True)
    final_vs = {}
    for seed in (22,33):
        stats = scoring.matched(late[11],late[seed])
        final_vs[seed] = dict(net_delta_bb100=stats["gain_bb100"],worst10_delta_bb=stats["cvar10_gain_bb"],
                              worst10_ci95_bb=stats["cvar10_gain_ci95_bb"])
    flags = [v for r in results.values() for v in r["repeatability"].values()]
    if all(x=="支持" for x in flags):
        decision = "三个种子均复现低翻前回退率、整手净收益改善和最差 10% 改善。"
    elif "相反" in flags:
        decision = "三个种子未全部复现，至少一项指标有明确的反方向证据。请查看各项和各对手结果。"
    else:
        decision = "证据不足，至少一项指标的区间跨过预先确定的判断边界。"
    result=dict(protocol=plan,seeds=results,final_vs_seed11=final_vs,decision=decision)
    atomic_json(OUT/"results.json",result)
    atomic_text(ZH,chinese(result),"utf-8-sig")
    progress("验收完成", result=str(ZH), decision=decision)
    print(decision,flush=True)

def main():
    from msvcrt import locking,LK_NBLCK,LK_UNLCK
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root",type=Path,default=OUT.parent/"training")
    p.add_argument("--check-reference",action="store_true",help="verify frozen tools and both seed 11 archives only")
    args=p.parse_args()
    if args.check_reference:
        plan,_=frozen_code()
        verify_seed(args.run_root,11,plan)
        print("Verified official evaluator, scoring, frozen seed-11 checkpoints and exports; no hands played.")
        return
    with (OUT/"evaluation.lock").open("a+b") as lock:
        lock.seek(0)
        locking(lock.fileno(),LK_NBLCK,1)
        try:
            progress("核验六份存档")
            evaluate(args.run_root.resolve())
        except Exception as exc:
            progress("验收未完成", error=str(exc))
            raise
        finally:
            lock.seek(0)
            locking(lock.fileno(),LK_UNLCK,1)

if __name__ == "__main__":
    main()
