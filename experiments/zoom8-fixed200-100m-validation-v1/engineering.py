"""Audit the frozen training files. No trainer or strategy evaluator is invoked."""
import json
from hashlib import file_digest
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
CAMPAIGN = EXPERIMENTS / "generated/zoom8-fixed200-compact-desktop-100m-v1"
FREEZE = EXPERIMENTS / "zoom8-fixed200-compact-training-v1/inputs.json"
TRAINER = EXPERIMENTS / "generated/zoom8-fixed200-compact-build-v1/release/zoom8_mccfr.exe"
STAGES = (25_000_000, 50_000_000, 100_000_000)
CHECKPOINTS = (25_000_000, 50_000_000, 75_000_000, 100_000_000)
FOLD = 1_562_500


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def matches(record, expected, context):
    for key, value in expected.items():
        check(record.get(key) == value, f"{context}: {key}")


def audit_session(job, session, start, end, seed, markers):
    context = f"seed {seed} stage {start}-{end}"
    matches(session, dict(seed=seed, initial=start, requested=end, iteration=end, planned=STAGES[-1],
                          stop_reason="target", exitcode=0, threads=20, store_gb=6), context)
    previous = start
    folds = []
    saves = []
    terminal = None
    with (job / session["native_log"]).open("rb") as lines:
        for line in lines:
            row = json.loads(line)
            iteration = row.get("progress", row.get("iteration"))
            if iteration is not None:
                check(previous < iteration <= previous + 256, f"{context}: progress at {iteration}")
                previous = iteration
                if row["new_snapshot"]:
                    folds.append(iteration)
                if "checkpoint_sha256" in row:
                    check(row == markers[iteration], f"{context}: checkpoint log mismatch")
                    saves.append(iteration)
            elif "finished_at" in row:
                terminal = row
    check(previous == end and folds == list(range(start + FOLD, end + 1, FOLD)), context)
    check(saves == [i for i in CHECKPOINTS if start < i <= end], context)
    matches(terminal or {}, dict(finished_at=end, target=end, reason="target",
                                 resource_halt=False, store_full=False), context)
    return {k: session[k] for k in ("initial", "iteration", "wall_seconds", "cpu_seconds", "peak_rss_bytes",
                                     "min_available_ram_bytes", "min_free_disk_bytes", "finished_utc")}


def audit_seed(seed, frozen):
    job = CAMPAIGN / f"seed-{seed}"
    cfg = read(job / "setup.json")
    cfg_sha = digest(job / "setup.json")
    check(cfg_sha == digest(job / "checkpoints/config.json"), f"config {seed}")
    matches(cfg, dict(seed=seed, threads=20, memory_gb=6, format=frozen["profile"], planned_iterations=STAGES[-1],
                      snapshot_every=FOLD, checkpoint_every=CHECKPOINTS[0], streamed_sparse_snapshots=True,
                      bucket_hashes=frozen["bucket_hashes"], batch_size=256), f"setup {seed}")
    matches(cfg["game"], dict(players=8, stacks=[40000]*8, sb=100, bb=200, rake_bps=500,
                              cap_bb=10, rake_preflop=False), f"rules {seed}")
    matches(cfg["mixed_depth"], dict(ante_ticks=0, live_utg_straddle_ticks=400, min_ticks=40000,
                                     max_ticks=40000, tick_chip=.01), f"depth {seed}")
    marks = {}
    rows = []
    for iteration in CHECKPOINTS:
        ckpt = job / "checkpoints" / f"checkpoint-{iteration}"
        marker = read(ckpt / "complete.json")
        expected = dict(seed=seed, iteration=iteration, config_sha256=cfg_sha, rules=frozen["profile"],
                        mixed_depth=cfg["mixed_depth"], bucket_hashes=frozen["bucket_hashes"],
                        checkpoint_sha256=digest(ckpt / "blueprint.bin"), snapshot_sha256=digest(ckpt / "snapshots.sum"))
        matches(marker, expected | dict(player_traversals=8*iteration, snapshot_count=iteration//FOLD,
                last_snapshot_iteration=iteration, full=False, collisions=0, teacher_used=False,
                runtime_threads=20, streamed_sparse_snapshots=True, last_layout_ticks=[40000]*8,
                next_layout_ticks=[40000]*8), f"{seed} checkpoint {iteration}")
        marks[iteration] = marker
        item = {k:marker[k] for k in ("iteration", "infosets", "slots", "snapshot_count", "checkpoint_sha256", "snapshot_sha256")}
        if iteration in STAGES:
            path = job / "exports" / str(iteration) / "policy.bin"
            policy_sha = digest(path)
            export = read(path.with_suffix(".bin.export.json"))
            matches(export, expected | dict(mode="average_or_uniform", policy_sha256=policy_sha,
                    infosets=marker["infosets"]), f"{seed} export {iteration}")
            item["policy_sha256"] = policy_sha
            item["policy_bytes"] = path.stat().st_size
        rows.append(item)
    sessions = sorted((read(p) for p in job.glob("session-*.json")), key=lambda s:s["initial"])
    check(len(sessions) == len(STAGES), f"{seed}: unexpected number of sessions")
    stages = [audit_session(job, s, start, end, seed, marks)
              for s, start, end in zip(sessions, (0, *STAGES[:-1]), STAGES)]
    return cfg, dict(seed=seed, config_sha256=cfg_sha, checkpoints=rows, sessions=stages)


def audit():
    frozen = read(FREEZE)
    matches(read(CAMPAIGN / "controller.json"), dict(state="complete", completed_seeds=3, seeds=[11,22,33],
            planned=STAGES[-1], threads=20, store_gb=6), "controller")
    check(digest(TRAINER) == frozen["trainer_sha256"], "native trainer SHA256")
    baseline = None
    seeds = []
    for seed in (11,22,33):
        cfg, record = audit_seed(seed, frozen)
        common = {k:v for k,v in cfg.items() if k != "seed"}
        if baseline is None:
            baseline = common
            for name, expected in frozen["bucket_hashes"].items():
                check(digest(Path(cfg["buckets"]) / name) == expected, f"bucket {name}")
        check(common == baseline, "per-seed training configuration differs")
        seeds.append(record)
    sessions = [s for row in seeds for s in row["sessions"]]
    return dict(artifact_audit="PASS", profile=frozen["profile"], trainer_sha256=frozen["trainer_sha256"],
                bucket_hashes=frozen["bucket_hashes"], schedule=baseline["schedule"], seeds=seeds,
                completed_iterations=3*STAGES[-1], player_traversals=24*STAGES[-1],
                total_native_session_wall_seconds=sum(s["wall_seconds"] for s in sessions),
                total_native_cpu_seconds=sum(s["cpu_seconds"] for s in sessions),
                peak_rss_bytes=max(s["peak_rss_bytes"] for s in sessions),
                min_available_ram_bytes=min(s["min_available_ram_bytes"] for s in sessions),
                min_free_disk_bytes=min(s["min_free_disk_bytes"] for s in sessions),
                campaign_logical_disk_bytes=sum(p.stat().st_size for p in CAMPAIGN.rglob("*") if p.is_file()))


if __name__ == "__main__":
    result = audit()
    (HERE / "engineering.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS: three 100M schedules, 12 checkpoints, nine average exports")
