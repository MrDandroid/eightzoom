"""Freeze the local three-seed V7 run and its read-only V6 controls before training."""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from equal_compute.prepare import BUCKETS, NEW, OLD, OUTPUTS, PYTHONW, REPO, digest, read, write

EQUAL = OUTPUTS / "v6-v7-equal-compute-local-v1"
GENERATED = BUCKETS.parent / "experiments/generated"
SEEDS = (11, 22, 33)
STAGES = [6_975_000, 7_000_000, 100_000_000, 100_688_000, 150_000_000, 151_032_000, 300_000_000]
DECK, CLUSTERS = 9052537759656073541, 131072
TARGET = STAGES[-1]


def require(test, message):
    if not test:
        raise ValueError(message)


def validate_profile(v6, v7, seed):
    require(v6["format"] == "zoom8-mixed-depth-v6" and v6["seed"] == seed and
            v6["planned_iterations"] == STAGES[2] and v6["threads"] == 20,
            f"unexpected frozen V6 protocol for seed {seed}")
    require(v6["mixed_depth"]["representation"] == "coarse-eligible-call-price-5pct-pot-open-menu-v5",
            "unexpected V6 abstraction")
    expected = copy.deepcopy(v6)
    expected["format"] = "zoom8-mixed-depth-v7"
    expected["mixed_depth"]["representation"] = "v6-public-state-and-ordered-abstract-actions-v7"
    require(v7 == expected, f"V7 differs beyond ordered action history for seed {seed}")


def frozen_model(campaign, seed, stage):
    job = campaign / "jobs" / f"seed-{seed}"
    cfg = job / "config.json"
    folder = campaign / "exports" / str(seed) / str(stage)
    policy = folder / "policy.bin"
    sidecar = folder / "policy.bin.export.json"
    validated = folder / "validated.json"
    marker = folder / "checkpoint.json"
    side, v, m = read(sidecar), read(validated), read(marker)
    fingerprints = {"sha256": digest(policy), "config_sha256": digest(cfg),
                    "sidecar_sha256": digest(sidecar), "validated_sha256": digest(validated)}
    require(v["protocol_sha256"] == digest(campaign / "protocol.json") and
            digest(marker) == digest(job / f"checkpoint-{stage}" / "complete.json"),
            f"unverified frozen V6 source {seed}/{stage}")
    for k in ("seed", "iteration", "checkpoint_sha256", "config_sha256", "extension_sha256",
              "preflop_fill_sha256", "snapshot_sha256"):
        require(m[k] == v[k] == side[k], f"V6 provenance mismatch {stage}/{seed}/{k}")
    require((side["seed"], side["iteration"], side["mode"], side["rules"]) ==
            (seed, stage, "average_or_uniform", "zoom8-mixed-depth-v6"), "invalid V6 export")
    expected_snapshot = {150000000: (83,149296000), 300000000: (169,298592000)}[stage]
    require(not m["full"] and not m["collisions"] and
            (m["snapshot_count"], m["last_snapshot_iteration"]) == expected_snapshot and
            side["config_sha256"] == fingerprints["config_sha256"] and
            side["mixed_depth"] == read(cfg)["mixed_depth"] and
            fingerprints["sha256"] == v["policy_sha256"] == side["policy_sha256"],
            f"incorrect V6 policy for {seed}/{stage}")
    return dict(path=str(policy), seed=seed, stage=stage, config=str(cfg), **fingerprints)


def schedule(seed):
    """Recover the actual native allocation and intermediate stops, including seed 11's pilot."""
    pre = OUTPUTS / "v6-seeds-22-33-100m/training" / f"seed-{seed}"
    dirs = [pre] if seed != 11 else [GENERATED/"v6-local-pilot-700w-seed11/seed-11",
                                      GENERATED/"zoom8-mixed-v6-desktop/run-1/seed-11"]
    stores, evidence = [], []
    sessions = [p for d in dirs for p in d.glob("session-*.json")]
    for i, target in enumerate(STAGES):
        if i < 3:
            prior = STAGES[i-1] if i else 0
            matches = [(p, read(p)) for p in sessions]
            matches = [(p,s) for p,s in matches if s["seed"] == seed and s["initial"] == prior
                       and s["requested"] == s["iteration"] == target and s["stop_reason"] == "target"
                       and s["exitcode"] == 0 and s["threads"] == 20 and s["planned"] == STAGES[2]]
            require(len(matches) == 1, f"missing/ambiguous historical native session {seed}/{target}")
            p, s = matches[0]
            store = s["store_gb"]
        else:
            base = OLD if i <= 4 else NEW
            p = base / "exports" / str(seed) / str(target) / "checkpoint.json"
            m = read(p)
            require(m["runtime_threads"] == 20 and m["iteration"] == target and m["seed"] == seed
                    and m["rules"] == "zoom8-mixed-depth-v6" and not m["full"] and
                    not m["collisions"] and not m["extra_average_trigger_calls"], "bad stage marker")
            store = m["runtime_store_budget_gb"]
        stores.append(store)
        evidence.append({"iteration":target, "store_gb":store, "source":str(p), "sha256":digest(p)})
    return {"stores":stores, "evidence":evidence}


def freeze_deck(deck=DECK, clusters=CLUSTERS):
    source = read(EQUAL/"deck-namespace.json")
    old = dict(source["prior_namespaces"])
    old["previous_equal_cpu_plan"] = [source["new_deck"], source["clusters"]]
    last = read(NEW/"evaluation/final/verdict.json")
    old["completed_v6_300m"] = [last["deck"],last["clusters"]]
    def mix(x):
        x = x + np.uint64(0x9e3779b97f4a7c15)
        x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
        x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
        return x ^ (x >> 31)
    def starts(s,n):
        return mix(np.uint64(s) ^ mix(np.arange(n,dtype=np.uint64)))
    batch = starts(deck, clusters)
    require(len(np.unique(batch)) == clusters, "duplicated holdout initiators")
    for name, (s,n) in old.items():
        require(not np.intersect1d(batch, starts(s,n)).size, f"deck conflict: {name}")
    return {"prior_namespaces":old, "new_deck":deck, "clusters":clusters, "shared_initializers":0}


def comparison_evaluation(opponents, baselines):
    from judge import historical_cost
    manifest = read(EQUAL/"manifest.json")
    require(digest(EQUAL/"protocol.json") == manifest["protocol_sha256"] and
            digest(EQUAL/"deck-namespace.json") == manifest["files"]["deck-namespace.json"],
            "previous frozen acceptance criteria or deck namespace changed")
    evaluation = read(EQUAL/"protocol.json")["evaluation"]
    require((evaluation["minimum_positive_seeds"],evaluation["tail_margin_bb"],
             evaluation["practical_bb100"],evaluation["clusters"]) == (2,0.5,3,CLUSTERS),
            "previous acceptance thresholds do not match this comparison")
    evaluation.update(deck_seed=DECK, clusters=CLUSTERS, opponents=opponents, baselines=baselines,
                      baseline_timing=historical_cost(OUTPUTS, GENERATED),
                      decision=("Net gain lower95>0 and >=2 of 3 positive seeds establishes recurrent gain; "
                                "flag >=+3 BB/100 separately. Tail lower95>-0.5 BB/hand passes noninferiority; "
                                "a negative upper95 establishes harm, even when small. "
                                "Single unviewed assessment after three validated 300M V7 exports versus frozen "
                                "300M V6 heroes. No reward judgment on an incomplete run."))
    return evaluation


def training_protocol(seeds, audited, evaluation):
    order = [f"v7-{s}" for s in seeds]
    protocol = dict(experiment="V7 vs frozen V6 at equal 300M iterations, local V1",
                    frozen_utc=datetime.now(timezone.utc).isoformat(), seeds=list(seeds),
                    threads=20, order=order, jobs=order, target_iterations=TARGET,
                    stages=STAGES, schedule_horizon=STAGES[2], store_gb=9.5,
                    min_available_ram_gib=4, min_free_disk_gib=50,
                    runtime_store_gb_by_seed={str(s):audited[str(s)]["stores"] for s in seeds},
                    stop="Per-seed target 300M iterations. No CPU-time cutoff. On exhausted resources or unsafe size, save and stop; no automatic smaller model, larger allocation or incomplete comparison.",
                    evaluation=evaluation)
    if seeds == (11,):
        protocol.update(experiment="V7 seed 11 local capacity run", run_mode="seed11_capacity")
    return protocol


def package(root, release, *, seed11_only=False):
    # Resolve and validate external data before creating the manual launcher.
    require(not root.exists(), f"choose a new experiment directory: {root}")
    seeds = (11,) if seed11_only else SEEDS
    audited = {str(s):schedule(s) for s in seeds}
    opponents = {str(s):frozen_model(OLD,s,150_000_000) for s in seeds}
    baselines = {str(s):frozen_model(NEW,s,TARGET) for s in seeds}
    official = read(Path(read(NEW / "evaluation/final/verdict.json")["native_receipt"]))["model_hashes"]
    expected = official[:2] if seed11_only else official
    require(expected == [m[str(s)]["sha256"] for s in seeds for m in (opponents,baselines)],
            "models differ from the independent historical V6 acceptance match")
    evaluation = (dict(enabled=False, opponents=opponents, baselines=baselines) if seed11_only
                  else comparison_evaluation(opponents, baselines))
    protocol = training_protocol(seeds, audited, evaluation)
    root.mkdir(parents=True)
    for name in ("bin","code","profiles"):
        (root/name).mkdir()
    for name in ("zoom8_mccfr.exe","history_match.exe"):
        shutil.copy2(release/name, root/"bin"/name)
    code = {
        "controller.py":HERE/"controller.py", "window.py":HERE/"window.py", "judge.py":HERE/"judge.py",
        "shared_controller.py":HERE.parent/"equal_compute/controller.py",
        "checkpoint_payload.py":HERE.parent/"equal_compute/checkpoint_payload.py",
        "window_shared.py":HERE.parent/"equal_compute/window.py",
        "paired_stats.py":HERE.parent/"equal_compute/judge.py",
        "windows_jobs.py":REPO/"verification/sharingan_large/guard.py",
    }
    if seed11_only:
        code["capacity_report.py"] = HERE / "capacity_report.py"
    for dst, src in code.items():
        shutil.copy2(src, root/"code"/dst)
    native = root/"bin/zoom8_mccfr.exe"
    caps = json.loads(subprocess.check_output([native,"capabilities"]))
    require(caps.get("v7_horizon_extension") and caps.get("v7_full_betting_history") and caps.get("v7_capacity_checkpoint"),
            "trainer lacks V7 history, authenticated horizon extension or batch-boundary capacity checkpoints")
    clean_env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    for s in seeds:
        dst = root/"profiles"/f"v7-{s}.json"
        subprocess.run([native, "init-mixed-v7", dst, BUCKETS, str(s), str(STAGES[2]), "20", "9.5"],
                       env=clean_env, check=True)
        cfg = read(dst)
        validate_profile(read(Path(baselines[str(s)]["config"])), cfg, s)
        require(cfg == read(OUTPUTS/f"v7-full-history-engineering-v1/profiles/seed-{s}.json"),
                "engineered V7 configuration no longer matches")
    write(root/"protocol.json", protocol)
    write(root/"v6-schedule-evidence.json", audited)
    if not seed11_only:
        write(root/"deck-namespace.json", freeze_deck())
    summary = (
        "V7 种子 11 本机容量验证\n\n"
        "点击“开始训练”后，使用 20 线程，只运行种子 11。迭代上限 300,000,000 次。\n"
        "策略表接近容量保护线时，完成当前批次并保存完整进度，然后停止。至少保留 4 GiB 系统可用内存、50 GiB 磁盘空间。\n"
        "八人桌各席 50–300BB、1/2/4 固定 UTG 活 Straddle、无 Ante，翻前免抽水，翻后抽 5% 封顶 5BB。\n"
        "沿用 V7 的完整下注顺序、分组、平均策略累计日程和下注菜单。结束后查看各街只见一次、反复遇到和真正更新过的局面数。\n\n"
        if seed11_only else
        "V7 与 V6 各 3 亿次迭代，本机对照\n\n"
        "点击开始后，V7 按 11、22、33 顺序训练。每个种子从空表开始，20 线程，达到 300,000,000 次就停。三个种子共 9 亿次。"
        "本次按迭代数结束，CPU 用量与实际耗时单独记录。V6 三份历史 3 亿次终点使用原模型。\n\n"
        "八人桌各席 50–300BB、固定 1/2/4 活 Straddle、无 Ante，翻前结束免抽水，翻后 5% 封顶 5BB。"
        "在 V6 表示基础上，V7 策略键增加走过的完整抽象下注顺序。两版使用同一下注菜单、牌桶与平均策略规则。\n"
        "沿用原来以 1 亿为基准设置的累计日程。依次运行至 697.5 万、700 万、1 亿、1.00688 亿、1.5 亿、1.51032 亿、3 亿次。"
        "后两段通过原生续训衔接；每种子终点都须有 169 次快照，末次在第 298,592,000 次。"
        "预留至少 4 GiB 系统内存和 50 GiB 磁盘空间。容量不足时保留状态并停止。\n\n"
        "三份 V7 终点有效后自动进行一次验收。V6、V7 依次担任主角，各自对战另两个种子的冻结 V6 1.5 亿次模型；"
        "同一批 131,072 个新牌序簇、8 个座位、两种对手座次。总计 12,582,912 手。\n"
        "V7 相对 V6 的整手扣抽水收益，配对 95% 区间下界大于 0 且至少两个种子多赚，认定改善可重复。"
        "+3 BB/100 实用门槛另列。最差 10% 平均每手净收益的差值区间全负表示多亏，全正表示少亏；含零则方向未定。"
        "下界高于 −0.5 BB/手通过尾部保护线。结果仅适用于本轮模拟对手。\n\n"
    )
    (root/"冻结方案.txt").write_text(summary + f"冻结方案 SHA256  {digest(root/'protocol.json')}\n", encoding="utf-8-sig")
    (root/"打开训练窗口.cmd").write_bytes(('@echo off\r\nstart "" "'+str(PYTHONW)+
            '" -E -s -B -X utf8 "%~dp0code\\window.py" --root "%~dp0."\r\n').encode("ascii"))
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "protocol.json")
    write(root/"manifest.json", dict(
        source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
        protocol_sha256=digest(root/"protocol.json"),
        files={p.relative_to(root).as_posix():digest(p) for p in files}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--release", type=Path, required=True)
    cli.add_argument("--seed11-only", action="store_true", help="Prepare a manual single-seed capacity run")
    args = cli.parse_args()
    package(args.root.resolve(), args.release.resolve(), seed11_only=args.seed11_only)
