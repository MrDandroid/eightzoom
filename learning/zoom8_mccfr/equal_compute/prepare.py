"""Package a fresh, manual-start-only V6/V7 local experiment. No training or matches."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUTPUTS = Path("E:/eightzoom/outputs")
OLD = OUTPUTS / "v6-100m-to-150m-local-validation"
NEW = OUTPUTS / "v6-150m-to-300m-local-validation"
BUCKETS = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台/buckets")
PYTHONW = OUTPUTS / "eightzoom-neural-runtime/Scripts/pythonw.exe"
ORDER = ["v6-11", "v7-11", "v7-22", "v6-22", "v6-33", "v7-33"]
DECK, CLUSTERS = 6381950427290317881, 131072


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_deck_namespace():
    old = dict(read(OUTPUTS/"v6-300m-public-history-call-fold/qa/namespace-report.json")["checked"])
    for name, values in read(OUTPUTS/"v6-seed11-complete-review/protocol.json")["new_streams"].items():
        old["seed11_"+name] = values
    for label, path in (
        ("preview", OUTPUTS/"v6-seed11-150m-300m-development-readout/readout-plan.json"),
        ("pure_sources", OUTPUTS/"v6-seed11-complete-review/pure-by-source/plan.json"),
    ):
        cfg = read(path)
        old[label] = [cfg["deck_seed"], cfg["clusters"]]
    for name in ("qa_equal", "qa_historical"):
        qa = read(NEW/"evaluation"/name/"qa.json")
        old[name] = [qa["deck"], qa["clusters"]]

    def mix(x):
        x = x + np.uint64(0x9e3779b97f4a7c15)
        x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
        x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
        return x ^ (x >> 31)

    def keys(s, n):
        return mix(np.uint64(s) ^ mix(np.arange(n, dtype=np.uint64)))

    batch = keys(DECK, CLUSTERS)
    assert len(np.unique(batch)) == CLUSTERS
    for s, n in old.values():
        assert not np.intersect1d(batch, keys(s, n)).size
    return {"prior_namespaces":old, "new_deck":DECK, "clusters":CLUSTERS, "shared_initializers":0}


def package(root, release):
    if root.exists():
        raise FileExistsError(f"Choose an unused directory: {root}")
    root.mkdir(parents=True)
    for name in ("bin","code","profiles"):
        (root/name).mkdir()
    for name in ("zoom8_mccfr.exe", "history_match.exe"):
        shutil.copy2(release/name, root/"bin"/name)
    for name in ("controller.py","checkpoint_payload.py","judge.py","window.py"):
        shutil.copy2(HERE/name, root/"code"/name)
    shutil.copy2(REPO/"verification/sharingan_large/guard.py", root/"code/windows_jobs.py")
    trainer = root/"bin/zoom8_mccfr.exe"
    caps = json.loads(subprocess.check_output([trainer,"capabilities"]))
    assert caps["windows_batch_process_cpu_budget"] and caps["v7_full_betting_history"]
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    for job in ORDER:
        version, seed = job.split("-")
        dst = root/"profiles"/(job+".json")
        subprocess.run([trainer, "init-mixed-"+version, dst, BUCKETS, seed,
                        "100000000", "20", "9.5"],env=env,check=True)
        ref = NEW/f"jobs/seed-{seed}/config.json" if version=="v6" else (
            OUTPUTS/f"v7-full-history-engineering-v1/profiles/seed-{seed}.json")
        assert read(dst)==read(ref), f"Profile changed: {job}"

    old_models = read(NEW/"protocol.json")["parent_model_sha256"]
    opponents = {}
    for seed in (11,22,33):
        path = OLD/f"exports/{seed}/150000000/policy.bin"
        cfg = OLD/f"jobs/seed-{seed}/config.json"
        side = read(path.with_name("policy.bin.export.json"))
        h = digest(path)
        assert h==old_models[str(seed)]==side["policy_sha256"] and side["config_sha256"]==digest(cfg)
        opponents[str(seed)] = {"path":str(path),"sha256":h,"seed":seed,"stage":150000000,
                                "config":str(cfg),"config_sha256":digest(cfg),
                                "sidecar_sha256":digest(path.with_name("policy.bin.export.json"))}
    write(root/"deck-namespace.json",verify_deck_namespace())
    protocol = {
        "experiment":"V6 vs V7 full ordered betting history, fresh equal CPU V1",
        "frozen_utc":datetime.now(timezone.utc).isoformat(),
        "seeds":[11,22,33], "jobs":ORDER, "order":ORDER, "threads":20,
        "cpu_budget_seconds":72000, "cpu_tolerance_seconds":360,
        "store_gb":9.5, "min_available_ram_gib":4, "min_free_disk_gib":50,
        "iteration_ceiling":100000000,
        "accounting":"Windows GetProcessTimes user+kernel summed over native training threads, from process launch to first completed-batch boundary at/above target. Includes initialization and regular checkpoint work completed before cutoff. Final checkpoint flush, export and independent assessment are timed separately. Each valid arm in [72000,72360] CPU seconds; paired difference <=360 seconds. Iteration count is an output; the common V6 schedule uses the 100M horizon.",
        "isolation":"Six independent empty tables, sequential jobs, one machine; model version is the only game/algorithm variable. Same V6 rules, schedule, buckets, legal sizing, 20 threads and allocation. Never import a V6 policy into V7. No search or Teacher. No network resources.",
        "stop":"User or system safety stop, store exhaustion, missing scheduled averages or unbalanced CPU: preserve evidence and stop. No automatic reruns, extension or winner from incomplete pairs.",
        "evaluation":{
            "deck_seed":DECK,"clusters":CLUSTERS,"threads":4,
            "tail_margin_bb":0.5,"practical_bb100":3,"minimum_positive_seeds":2,
            "opponents":opponents,"executable":"bin/history_match.exe",
            "design":"Each hero separately faces seven seats from the other two frozen V6-150M seeds. Same new decks, seat rotation, stacks, actions' random variates, both 4:3 and 3:4 lineups. Full hands at eight seats, 5% rake capped at 5 original BB, no flop no drop. Equal weights. Each base-deal cluster includes every seed, seat and arm.",
            "endpoints":"V7 minus V6 full-hand after-rake BB/100 and worst 10% mean net BB/hand (fractional mass at ties). Two-sided 95% paired deck-cluster intervals; tail via paired expected-shortfall influence. Negative tail change means more loss.",
            "decision":"Report mean profit, uncertainty, signs per seed and raw tail direction regardless of gate. Credible replicated gain needs net lower95>0 and positive net in >=2 seeds. Material gain flagged separately at net point >=3 BB/100. Tail noninferiority requires lower95>-0.5 BB/hand; also report any credible deterioration (upper95<0), including smaller losses. Proven harm, uncertain outcomes and practical significance reported separately. No final holdout until all 6 validated exports; once only. No human-profitability inference."
        }
    }
    write(root/"protocol.json",protocol)
    (root/"冻结方案.txt").write_text(
        "V6 与 V7 本机同等算力对照\n\n"
        "六组都从空表开始。同一台电脑，20 线程，每组 72,000 CPU 秒（20 核时）。"
        "依次运行 V6·11、V7·11、V7·22、V6·22、V6·33、V7·33。\n"
        "Windows 累加训练进程所有线程的用户态与内核态时间。启动、训练和期间例行存档计入；"
        "达到预算后完成当前批次，终点落盘、导出和验收另计。"
        "每组允许的终点为 72,000 至 72,360 CPU 秒，同种子两版实际差最多 360 秒。\n"
        "八人桌，各席 50–300BB，固定 1/2/4 活 Straddle。翻前结束免抽水，翻后 5% 封顶 5BB。"
        "两版采用同样的 V6 下注菜单、牌桶、平均策略日程、随机回退和策略表容量。"
        "1 亿次是沿用日程的上限，实际迭代数单独记录。\n\n"
        "六份有效模型全部导出后，自动进行一次独立验收。每个种子都打另外两个种子冻结的 V6 1.5 亿次模型。"
        "相同的 131,072 个新牌序簇，换八个座位，两种对手排列，按牌序簇算配对 95% 区间。\n"
        "若 V7 整手扣抽水每百手多赚的 95% 区间下界高于零，且至少两个种子方向为正，认定收益改善可复现。"
        "点估计是否达到 +3 BB/100 另外报告。\n"
        "最差 10% 按平均每手净收益比较。V7 减 V6 的区间全为负表示确实多亏，全为正表示确实少亏；"
        "区间含零则方向未确定。下界高于 −0.5 BB/手为尾部保护通过。\n"
        "系统至少保留 4 GiB 可用内存和 50 GiB 可用磁盘。手动停止、容量不足、缺有效平均策略快照"
        "或算力不匹配时保留记录；未完成六组时不评胜负，也不自动重开。\n\n"
        f"冻结的机器可读方案 SHA256：{digest(root/'protocol.json')}\n",
        encoding="utf-8-sig")
    btn = root/"打开训练窗口.cmd"
    # ASCII command file works in any Windows system code page. Root can contain spaces.
    btn.write_bytes(('@echo off\r\nstart "" "' + str(PYTHONW) +
                     '" -E -s -B -X utf8 "%~dp0code\\window.py" --root "%~dp0."\r\n').encode("ascii"))
    files = [p for p in root.rglob("*") if p.is_file() and p.name!="protocol.json"]
    write(root/"manifest.json",{
        "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
        "protocol_sha256":digest(root/"protocol.json"),
        "files":{p.relative_to(root).as_posix():digest(p) for p in sorted(files)}
    })


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",required=True,type=Path)
    cli.add_argument("--release",required=True,type=Path)
    args=cli.parse_args()
    package(args.root.resolve(),args.release.resolve())
