"""Paired complete-hand evaluation of the six from-scratch policies. No training entry point."""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import NormalDist

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import psutil

SEEDS = (11, 22, 33)
VERSIONS = ("v6", "v7")
FORMATS = {v: "zoom8-mixed-depth-" + v for v in VERSIONS}
Z = NormalDist().inv_cdf(.975)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def publish(path, value):
    pending = path.with_name(path.name + ".new")
    with pending.open("w", encoding="utf8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)

def resources(root):
    if psutil.virtual_memory().available < 4 * 2**30 or shutil.disk_usage(root).free < 50 * 2**30:
        raise RuntimeError("触及系统可用内存 4 GiB 或磁盘空闲 50 GiB 保护线")

@contextmanager
def exclusive(folder):
    import msvcrt
    with (folder / ".lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

def interval(x):
    m = float(x.mean())
    half = Z * float(x.std(ddof=1)) / math.sqrt(len(x))
    return {"point": m, "ci95": [m - half, m + half]}

def summarize(values):
    return {"v6": interval(values[:, 0]), "v7": interval(values[:, 1]),
            "gain": interval(values[:, 1] - values[:, 0])}

def score_group(ledgers):
    """One paired observation per deal across all selected seats, layouts and seeds."""
    n = len(ledgers[0])
    size = n * len(ledgers) * 16
    mean = np.zeros((n, 2))
    tail = np.zeros_like(mean)
    for arm in range(2):
        samples = [r[..., arm, 0] for r in ledgers]
        low = min(int(x.min()) for x in samples)
        high = max(int(x.max()) for x in samples)
        histogram = np.zeros(high - low + 1, dtype=np.int64)
        for x in samples:
            histogram += np.bincount((x - low).ravel(), minlength=len(histogram))
            mean[:, arm] += x.mean(axis=(1, 2)) / (2 * len(samples))  # ticks to BB/100
        require(histogram.sum() == size, "wrong hand count")
        idx = int(np.searchsorted(histogram.cumsum(), (size + 9) // 10))
        q = idx + low
        # Includes exact fractional mass at a tied cutoff; uncertainty is clustered by deck.
        difference = np.zeros(n)
        for x in samples:
            difference += np.minimum(x - q, 0).mean(axis=(1, 2)) / len(samples)
        tail[:, arm] = (q + 10 * difference) / 200
        below = histogram[:idx].sum()
        exact = (np.dot(histogram[:idx], np.arange(low, q)) + (size / 10 - below) * q) / (size / 10) / 200
        require(abs(exact - tail[:, arm].mean()) < 1e-9, "tail score mismatch")
    return {"hands_per_policy": size, "net": summarize(mean), "tail": summarize(tail)}

def verdict(pooled, per_seed, e):
    net, risk = pooled["net"]["gain"], pooled["tail"]["gain"]
    margin = e["tail_margin_bb"]
    positive = sum(v["net"]["gain"]["point"] > 0 for v in per_seed.values())
    gain = net["ci95"][0] > 0
    safe = risk["ci95"][0] > -margin
    replicated = positive >= e["minimum_positive_seeds"]
    requirements = {"credible_gain": gain, "replicates": replicated,
                    "tail_noninferior": safe, "positive_seed_count": positive,
                    "practical_point_gain": net["point"] >= e["practical_bb100"],
                    "practical_gain_supported_by_lower_bound": net["ci95"][0] >= e["practical_bb100"]}
    if gain and safe and replicated:
        return "PASS", "同等算力下整手净收益可靠提高，改善达到复现条件和尾部保护线。", requirements
    if net["ci95"][1] < 0 or risk["ci95"][1] < -margin:
        return "FAIL", "检出整手收益下降或最差 10% 超过预设幅度的恶化。", requirements
    return "INCONCLUSIVE", "未同时确认整手收益改善、跨种子复现和尾部保护。", requirements

def tail_evidence(metric, margin):
    lo, hi = metric["ci95"]
    if hi < 0:
        direction, words = "worse", "V7 最差 10% 的牌平均每手亏得更多，配对区间完全低于零。"
    elif lo > 0:
        direction, words = "improved", "V7 最差 10% 的牌平均每手少亏了，配对区间完全高于零。"
    else:
        direction, words = "uncertain", "最差 10% 的配对区间包含零，平均每手是否多亏仍不能确定。"
    if lo > -margin:
        protection = f"数据排除了平均每手多亏 {margin:g} BB 或更多。"
    elif hi < -margin:
        protection = f"数据表明平均每手多亏超过 {margin:g} BB。"
    else:
        protection = f"目前无法排除平均每手多亏 {margin:g} BB 或更多。"
    return {"direction": direction, "point": metric["point"], "ci95": [lo, hi],
            "explanation": words, "noninferiority": protection}

def identity(path, config, expected_hash, version, seed, iteration):
    meta = read(Path(str(path) + ".export.json"))
    cfg = read(config)
    config_hash = sha(config)
    require(meta["seed"] == seed == cfg["seed"] and meta["iteration"] == iteration > 0,
            "wrong seed or iteration")
    require(meta["rules"] == cfg["format"] == FORMATS[version], "wrong rules")
    require(meta["format"] == "zoom8-export-provenance-v1" and meta["mode"] == "average_or_uniform" and
            not meta.get("diagnostic_only"), "not a formal average policy")
    require(meta["config_sha256"] == config_hash and meta["mixed_depth"] == cfg["mixed_depth"] and
            meta["bucket_hashes"] == cfg["bucket_hashes"], "wrong configuration or buckets")
    require(expected_hash == meta["policy_sha256"] == sha(path), "policy SHA mismatch")
    return dict(path=str(path.resolve()), config=str(config.resolve()), config_sha256=config_hash,
                sha256=expected_hash, seed=seed, iteration=iteration, format=FORMATS[version])

def prepare(root, plan, protocol_hash):
    opponents = {}
    policies = {}
    cpu = {}
    for seed in SEEDS:
        row = plan["evaluation"]["opponents"][str(seed)]
        require(row["stage"] == 150000000 and row["seed"] == seed, "opponent seed/stage mismatch")
        opponents[seed] = identity(root/row["path"], root/row["config"], row["sha256"], "v6", seed, row["stage"])
        normalized = []
        cpu[seed] = {}
        for version in VERSIONS:
            job = root/"jobs"/f"{version}-{seed}"
            rec = read(job/"receipt.json")
            require(rec["version"] == version and rec["seed"] == seed and rec["budget_met"] is True and
                    rec["protocol_sha256"] == protocol_hash, "missing or incomplete equal-budget arm")
            elapsed = rec["cpu_at_boundary_seconds"]
            target = plan["cpu_budget_seconds"]
            require(rec["cpu_budget_seconds"] == target and
                    target <= elapsed <= target + plan["cpu_tolerance_seconds"], "invalid training CPU exposure")
            cfg_path = root/rec["config"]
            policy = identity(job/"export/policy.bin", cfg_path, rec["policy_sha256"], version, seed, rec["iteration"])
            require(policy["config_sha256"] == rec["config_sha256"], "completed job config hash changed")
            export = read(job/"export/policy.bin.export.json")
            require(export["checkpoint_sha256"] == rec["checkpoint_sha256"] and rec["snapshot_count"] > 0,
                    "export missing verified average snapshot")
            policies[seed, version] = policy
            cpu[seed][version] = elapsed
            cfg = read(cfg_path)
            require(cfg["threads"] == 20, "wrong thread count")
            cfg.pop("format")
            cfg["mixed_depth"].pop("representation")
            normalized.append(cfg)
        require(normalized[0] == normalized[1], "V6 and V7 settings differ beyond public history")
        require(abs(cpu[seed]["v6"] - cpu[seed]["v7"]) <= plan["cpu_tolerance_seconds"], "CPU imbalance")
    return opponents, policies, cpu

def run_seed(root, exe, stage, spec, n, deck, threads):
    stage.mkdir(exist_ok=True)
    inp = stage/"input.json"
    if inp.exists():
        require(read(inp) == spec, "different models in existing trial")
    else:
        publish(inp, spec)
    if not (stage/"run.json").is_file():
        # Incomplete raw games are never mixed with another attempt; use a fresh directory only after inspection.
        require(not (stage/"ledger.bin").exists(), "incomplete ledger; inspect before resuming")
        resources(root)
        with (stage/"native.log").open("ab") as stream, subprocess.Popen(
            [str(exe), str(inp), str(n), str(deck), str(stage), str(threads)],
            stdout=stream, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
        ) as child:
            try:
                while child.poll() is None:
                    resources(root)
                    time.sleep(.5)
                require(child.returncode == 0, f"native evaluation failed: {stage/'native.log'}")
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
    receipt = read(stage/"run.json")
    path = stage/"ledger.bin"
    require(receipt["input"] == spec and receipt["clusters"] == n and receipt["deck_seed"] == deck and
            receipt["bb_ticks"] == 200 and receipt["hands"] == 32*n and receipt["illegal_actions"] == 0 and
            receipt["settlement_errors"] == 0 and receipt["ledger_sha256"] == sha(path) and
            path.stat().st_size == n*256, "invalid scored ledger")
    ledger = np.memmap(path, mode="r", dtype="<i4", shape=(n,2,8,2,2))
    require(ledger[...,1].min() >= 0 and ledger[...,1].max() <= 1000 and
            ledger[...,0].min() >= -60000 and ledger[...,0].max() <= 420000, "payoff outside rules")
    return ledger, receipt

def report(result):
    def fmt(metric):
        a, b = metric["ci95"]
        return f"{metric['point']:+.3f} [{a:+.3f}, {b:+.3f}]"
    p = result["pooled"]
    lines = [f"{result['status']}。{result['explanation']}",
             f"整手净 BB/100，V6 {p['net']['v6']['point']:.3f}，V7 {p['net']['v7']['point']:.3f}，差 {fmt(p['net']['gain'])}",
             f"最差 10% 平均 BB/手，V6 {p['tail']['v6']['point']:.3f}，V7 {p['tail']['v7']['point']:.3f}，差 {fmt(p['tail']['gain'])}",
             result["tail_evidence"]["explanation"] + result["tail_evidence"]["noninferiority"],
             "差值均为 V7 减 V6。区间按独立牌序簇配对。尾部差值为正表示亏损减少。"]
    for seed in SEEDS:
        s = result["seeds"][str(seed)]
        lines.append(f"种子 {seed}  整手 {fmt(s['net']['gain'])} BB/100，最差10% {fmt(s['tail']['gain'])} BB/手")
    lines.append(f"达到 +3 BB/100 的点估计门槛：{'是' if result['criteria']['practical_point_gain'] else '否'}。")
    return "\n".join(lines) + "\n"

def run(root):
    protocol_hash = sha(root/"protocol.json")
    manifest = read(root/"manifest.json")
    plan = read(root/"protocol.json")
    e = plan["evaluation"]
    require(protocol_hash == manifest["protocol_sha256"], "protocol changed")
    require(plan["seeds"] == list(SEEDS) and e["clusters"] == 131072 and e["tail_margin_bb"] == .5 and
            e["minimum_positive_seeds"] == 2 and e["practical_bb100"] == 3, "incorrect judging criteria")
    exe = root/e["executable"]
    require(sha(exe) == manifest["files"]["bin/history_match.exe"] and
            sha(Path(__file__)) == manifest["files"]["code/judge.py"], "judge or native binary changed")
    opponents, policies, cpu = prepare(root, plan, protocol_hash)
    dst = root/"evaluation"
    dst.mkdir(exist_ok=True)
    with exclusive(dst):
        ledgers, receipts = {}, {}
        for seed in SEEDS:
            models = [policies[seed,v] for v in VERSIONS] + [opponents[s] for s in SEEDS if s != seed]
            spec = dict(hero_seed=seed, buckets=read(Path(models[0]["config"]))["buckets"], models=models,
                        protocol_sha256=protocol_hash)
            ledgers[seed], receipts[seed] = run_seed(root,exe,dst/f"seed-{seed}",spec,e["clusters"],e["deck_seed"],e["threads"])
        per_seed = {str(s):score_group([ledgers[s]]) for s in SEEDS}
        pooled = score_group(list(ledgers.values()))
        status, why, requirements = verdict(pooled, per_seed, e)
        result = dict(status=status, explanation=why, pooled=pooled, seeds=per_seed, criteria=requirements,
                      tail_evidence=tail_evidence(pooled["tail"]["gain"], e["tail_margin_bb"]),
                      deck_clusters=e["clusters"], total_hands=e["clusters"]*96, cpu_seconds=cpu,
                      ledger_sha256={str(s):receipts[s]["ledger_sha256"] for s in SEEDS},
                      protocol_sha256=protocol_hash)
        publish(dst/"result.json",result)
        (dst/"结果.txt").write_text(report(result), encoding="utf8")
        print(report(result))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    run(parser.parse_args().root.resolve())
