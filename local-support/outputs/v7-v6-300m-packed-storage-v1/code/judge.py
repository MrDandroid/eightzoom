"""Compare three newly trained V7 policies with the matching historical V6 endpoints."""
import argparse
import importlib.util
import json
import math
from pathlib import Path


def paired_scoring():
    path = Path(__file__).with_name("paired_stats.py")
    if not path.is_file():
        path = Path(__file__).resolve().parents[1]/"equal_compute/judge.py"
    spec = importlib.util.spec_from_file_location("paired_blueprint_scoring", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stats = paired_scoring()
SEEDS = stats.SEEDS
STOPS = (6975000, 7000000, 100000000, 100688000, 150000000, 151032000, 300000000)
END = STOPS[-1]


def cost_total(steps):
    steps = sorted(steps, key=lambda v:v["from_iteration"])
    stats.require([(s["from_iteration"], s["to_iteration"]) for s in steps]
                  == list(zip((0, *STOPS[:-1]), STOPS)), "incomplete or overlapping historical times")
    for s in steps:
        stats.require(math.isfinite(s["wall_seconds"]) and s["wall_seconds"] > 0, "invalid native elapsed time")
        if s["cpu_seconds"] is not None:
            stats.require(math.isfinite(s["cpu_seconds"]) and s["cpu_seconds"] > 0, "invalid native CPU time")
    cpu = sum(s["cpu_seconds"] for s in steps if s["cpu_seconds"] is not None)
    return {"steps":steps, "wall_seconds":sum(s["wall_seconds"] for s in steps), "recorded_cpu_seconds":cpu,
            "cpu_seconds": cpu if all(s["cpu_seconds"] is not None for s in steps) else None}


def historical_cost(outputs, generated):
    """Freeze successful native session durations, including their internal checkpoints and restore."""
    result = {}
    for seed in SEEDS:
        if seed == 11:
            dirs = [generated/"v6-local-pilot-700w-seed11/seed-11", generated/"zoom8-mixed-v6-desktop/run-1/seed-11"]
        else:
            dirs = [outputs/f"v6-seeds-22-33-100m/training/seed-{seed}"]
        steps = []
        for d in dirs:
            for path in d.glob("session-*.json"):
                v = stats.read(path)
                stats.require(v["profile"] == stats.FORMATS["v6"] and v["seed"] == seed and v["threads"] == 20
                              and v["exitcode"] == 0 and v["stop_reason"] == "target"
                              and v["requested"] == v["iteration"], "V6 session identity mismatch")
                steps.append(dict(from_iteration=v["initial"], to_iteration=v["iteration"], wall_seconds=v["wall_seconds"],
                                  cpu_seconds=v["cpu_seconds"], source=str(path), source_sha256=stats.sha(path)))
        for name in ("v6-100m-to-150m-local-validation", "v6-150m-to-300m-local-validation"):
            d = outputs/name/f"jobs/seed-{seed}"
            for path in d.glob("native-*.json"):
                v = stats.read(path)
                log = path.with_suffix(".log")
                with log.open("rb") as f:
                    first = json.loads(f.readline())
                    f.seek(max(0, log.stat().st_size - 2048))
                    last = json.loads(f.readlines()[-1])
                end = last["finished_at"]
                start = (0, *STOPS[:-1])[STOPS.index(end)]
                stats.require(v["exitcode"] == 0 and last["reason"] == "target" and end == last["target"] and
                              start < first["progress"] <= start + 256, "historical job boundary mismatch")
                steps.append(dict(from_iteration=start, to_iteration=end, wall_seconds=v["seconds"],cpu_seconds=None,
                                  source=str(path), source_sha256=stats.sha(path), log_sha256=stats.sha(log)))
        result[str(seed)] = cost_total(steps)
    return result


def check_final(rec, side, seed):
    stats.require(rec["seed"] == side["seed"] == seed and rec["iteration"] == side["iteration"] == END
                  and rec["snapshot_count"] == 169, "wrong final iteration, seed or averaging schedule")
    for key in ("extension_sha256","checkpoint_sha256"):
        val = rec[key]
        stats.require(isinstance(val,str) and len(val)==64 and val==side[key], "final export provenance mismatch")


def settings(cfg):
    mixed = {k:v for k,v in cfg["mixed_depth"].items() if k != "representation"}
    return {**{k:v for k,v in cfg.items() if k != "format"}, "mixed_depth":mixed}


def frozen(root, row, seed, iteration):
    path, cfg = root/row["path"],root/row["config"]
    stats.require(row["seed"] == seed and row["stage"] == iteration and stats.sha(cfg)==row["config_sha256"]
                  and stats.sha(Path(str(path)+".export.json")) == row["sidecar_sha256"], "changed frozen V6 model")
    model = stats.identity(path, cfg, row["sha256"], "v6", seed, iteration)
    if iteration == END:
        cert = path.with_name("validated.json")
        stats.require(stats.sha(cert)==row["validated_sha256"], "changed V6 endpoint certification")
        v = stats.read(cert)
        stats.require(v["policy_sha256"]==model["sha256"] and v["config_sha256"]==model["config_sha256"],
                      "historical export hash mismatch")
        check_final(v,stats.read(Path(str(path)+".export.json")), seed)
    return model


def compare_cost(old, rec):
    r = rec["resources"]
    wall,cpu = rec["wall_seconds"],rec["cpu_seconds"]
    complete = r["complete_accounting"]
    gaps = r["interrupted_calls_without_totals"]
    stats.require(isinstance(gaps,list) and complete is (not gaps)
                  and r["native_training_wall_seconds"]==wall and r["native_training_cpu_seconds"]==cpu
                  and all(math.isfinite(n) and n>0 for n in (wall,cpu)), "invalid V7 timing receipt")
    return dict(v6_wall_seconds=old["wall_seconds"],v6_cpu_seconds=old["cpu_seconds"],
                v7_wall_seconds=wall if complete else None,v7_cpu_seconds=cpu if complete else None,
                delta_wall_seconds=wall-old["wall_seconds"] if complete else None,
                v7_wall_lower_bound_seconds=wall,v7_cpu_lower_bound_seconds=cpu,
                interrupted_calls_without_totals=gaps)


def cost_line(key, c):
    prefix = f"种子 {key} 原生训练耗时    V6 {c['v6_wall_seconds']/3600:.2f} 小时，"
    if c["delta_wall_seconds"] is None:
        return prefix + (f"V7 至少 {c['v7_wall_lower_bound_seconds']/3600:.2f} 小时。"
                         "中断期间缺少完整计时，无法给出准确差额。")
    return prefix + f"V7 {c['v7_wall_seconds']/3600:.2f} 小时，差 {c['delta_wall_seconds']/3600:+.2f} 小时。"


def prepare(root, e, protocol_hash):
    policies, opponents, cost = {}, {}, {}
    for seed in SEEDS:
        key = str(seed)
        opponents[seed] = frozen(root, e["opponents"][key], seed, 150000000)
        v6 = frozen(root, e["baselines"][key], seed, END)
        job = root/"jobs"/f"v7-{seed}"
        rec = stats.read(job/"receipt.json")
        stats.require(rec["version"]=="v7" and rec["protocol_sha256"]==protocol_hash,"wrong training experiment")
        path = job/"export/policy.bin"
        cfg = root/rec["config"]
        v7 = stats.identity(path, cfg, rec["policy_sha256"],"v7",seed,END)
        check_final(rec,stats.read(Path(str(path)+".export.json")),seed)
        stats.require(v7["config_sha256"]==rec["config_sha256"] and stats.read(cfg)["threads"]==20 and
                      settings(stats.read(cfg))==settings(stats.read(Path(v6["config"]))),
                      "training profiles differ beyond public history")
        policies[seed] = [v6,v7]
        old = cost_total(e["baseline_timing"][key]["steps"])
        stats.require(old == e["baseline_timing"][key], "inconsistent historical costs")
        cost[key] = compare_cost(old,rec)
    return policies, opponents, cost


def run(root):
    manifest = stats.read(root/"manifest.json")
    plan = stats.read(root/"protocol.json")
    protocol_hash = stats.sha(root/"protocol.json")
    e = plan["evaluation"]
    stats.require(protocol_hash==manifest["protocol_sha256"] and plan["seeds"]==list(SEEDS), "protocol changed")
    stats.require(e["clusters"]==131072 and e["minimum_positive_seeds"]==2 and e["practical_bb100"]==3 and
                  e["tail_margin_bb"]==.5, "changed frozen criteria")
    exe = root/e["executable"]
    for f in (Path(__file__),Path(stats.__file__),exe):
        rel = f.resolve().relative_to(root).as_posix()
        stats.require(stats.sha(f) == manifest["files"][rel], "changed frozen evaluator: "+rel)
    policies, opponents, cost = prepare(root,e,protocol_hash)
    dst = root/"evaluation"
    dst.mkdir(exist_ok=True)
    with stats.exclusive(dst):
        ledgers, hashes = {}, {}
        for seed in SEEDS:
            models = [*policies[seed],*(opponents[s] for s in SEEDS if s!=seed)]
            spec = dict(hero_seed=seed, buckets=stats.read(Path(models[0]["config"]))["buckets"],
                        models=models,protocol_sha256=protocol_hash)
            ledgers[seed], receipt = stats.run_seed(root,exe,dst/f"seed-{seed}",spec,e["clusters"],e["deck_seed"],e["threads"])
            hashes[str(seed)] = receipt["ledger_sha256"]
        per_seed = {str(s):stats.score_group([ledgers[s]]) for s in SEEDS}
        pooled = stats.score_group(list(ledgers.values()))
        state, why, req = stats.verdict(pooled,per_seed,e)
        if state == "PASS":
            why = "三亿次终点的整手净收益可靠提高，改善达到跨种子复现和尾部保护条件。"
        result = dict(status=state, explanation=why, pooled=pooled, seeds=per_seed, criteria=req,
                      tail_evidence=stats.tail_evidence(pooled["tail"]["gain"],e["tail_margin_bb"]),
                      deck_clusters=e["clusters"], total_hands=e["clusters"]*96, training_cost=cost,
                      protocol_sha256=protocol_hash,ledger_sha256=hashes,iteration=END)
        text = stats.report(result)
        for key,c in cost.items():
            text += cost_line(key,c) + "\n"
        text += "耗时包含训练进程内读档和落盘，导出与验收另计。历史 V6 后两阶段未记录 CPU 核时。\n"
        text += "收益来自冻结的其他种子 V6 模型。区间反映牌序不确定性，三个训练种子分别列出。\n"
        (dst/"结果.txt").write_text(text,encoding="utf8")
        stats.publish(dst/"result.json",result)
        print(text)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",required=True,type=Path)
    run(cli.parse_args().root.resolve())
