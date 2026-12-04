"""Prepare unseen stack/deck schedules, bind exports and run the independent synthetic judge."""
import argparse
import importlib.util
from pathlib import Path
import random
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
GEN = EXPS / "generated"
BASE = GEN / HERE.name
OLD = EXPS / "zoom8-mixed-holdout-v1"
LEGACY = EXPS / "zoom8-mixed-rank-scale-v1"
FORMAL = HERE / "protocol.json"
SEAL = "80554d3c31ea5297660ac6823a46c92a074f0e29ea663b8f87f8f8ebb326fa80"
BUILD = GEN / (HERE.name + "-judge-build")
GAME_VERSION = "zoom8-mixed-depth-v3"
sys.path.insert(0, str(OLD))
from protocol import GAME, SIZING, STRATA, SEEDS, FIELDS, make_layout, check, read, publish, sha
from reference import mix
from run import execute


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def build():
    src = OLD / "src/main.rs"
    check(sha(src) == "9cb20e6c3e2c60630dcd8b55231a392fdd7f1b6d7ac576c4dd11514bd8b97acf",
          "original closed-loop judge changed")
    source = src.read_text(encoding="utf8")
    statement = "Some(mixed::FORMAT_V2) => mixed::coarse_history_key,"
    check(source.count(statement) == 1, "unexpected dispatch in frozen judge")
    source = source.replace(statement, statement + "\n            Some(mixed::FORMAT_V3) => mixed::price_history_key,")
    path = BUILD / "src/main.rs"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf8") != source:
        path.write_text(source, encoding="utf8")
    cargo = (OLD / "Cargo.toml").read_text(encoding="utf8").replace(
        "../../learning/zoom8_mccfr", (EXPS.parent / "learning/zoom8_mccfr").as_posix())
    manifest = BUILD / "Cargo.toml"
    if not manifest.exists() or manifest.read_text(encoding="utf8") != cargo:
        manifest.write_text(cargo, encoding="utf8")
    if not (BUILD / "Cargo.lock").exists():
        shutil.copyfile(OLD / "Cargo.lock", BUILD / "Cargo.lock")
    subprocess.run(["cargo", "build", "--release", "--locked", "--offline", "--manifest-path", manifest], check=True)
    return BUILD / "target/release/mixed_holdout_judge.exe"


def historical_exclusions():
    """Reuse precisely the retained historical deck inputs and unordered stack layouts."""
    dose = read(LEGACY / "receipts/design.json")
    legacy_design = module("reserved_mixed_design", EXPS / "zoom8-mixed-holdout-v2/design.py")
    roots = legacy_design.old_rootset()
    orbits = set()

    def reserve(schedule):
        for c, layout in enumerate(schedule["stacks"]):
            orbits.add(tuple(sorted(layout)))
            roots.add(schedule["deck_seed"] ^ mix(c))

    for name, expected in dose["prior_schedules"].items():
        p = GEN / (name + ".json")
        check(sha(p) == expected, "changed historical holdout: " + name)
        reserve(read(p))
    for phase, expected in dose["layouts_sha256"].items():
        p = GEN / LEGACY.name / (phase + ".json")
        check(sha(p) == expected, "changed historical dose schedule")
        reserve(read(p))
    rank = dose["rank_action_domain"]
    rng = random.Random(rank["layout_rng"])
    reserve(dict(deck_seed=rank["deck_seed"], stacks=[make_layout(rng, "iid") for _ in range(rank["clusters"])]))
    for name in ("zoom8-fixed200-checkpoint-match-v1", "zoom8-fixed200-cross-seed-match-v1",
                 "zoom8-fixed200-100m-validation-v1"):
        f = read(EXPS / name / "protocol.json")["evaluation"]
        roots.update(f["deck_seed"] ^ mix(c) for c in range(f["clusters"]))
    return orbits, roots


def schedule(out=BASE):
    check(sha(FORMAL) == SEAL, "the preregistered local migration protocol changed")
    p = read(FORMAL)
    e, t = p["evaluation"], p["training"]
    check(e["stratum_cycle"] == list(STRATA) and t["seeds"] == list(SEEDS), "unexpected experimental profile")
    orbits, roots = historical_exclusions()
    old_orbits, old_roots = len(orbits), len(roots)
    rng = random.Random(e["layout_seed"])
    # The archived native exclusion command requires an extra, unused one-layout domain.
    dev_rng = random.Random(e["layout_seed"] ^ 0xDB439405F17BE362)
    dev_deck = e["deck_seed"] ^ 0xAEB1CA86402309AD
    hashes = {}
    training_rng_checks = 0
    step_inverse = pow(0xD1B54A32D192ED03, -1, 1 << 64)
    out.mkdir(exist_ok=True, parents=True)
    for phase, count, seed, draws in (("dev", 1, dev_deck, dev_rng),
                                      ("confirm", e["clusters"], e["deck_seed"], rng)):
        layouts = []
        for c in range(count):
            layout = make_layout(draws, STRATA[c % len(STRATA)])
            orbit = tuple(sorted(layout))
            ticket = seed ^ mix(c)
            check(orbit not in orbits and ticket not in roots, "predefined deal root or stack multiset repeated")
            # The native training run seeds its traversal RNG with seed XOR iteration*step.
            # The inverse of the odd step proves no evaluation RNG starts at one of those seeds.
            deal_rng = mix(ticket)
            for s in t["seeds"]:
                index = ((deal_rng ^ s) * step_inverse) & ((1 << 64) - 1)
                check(index >= t["stages"][-1], "evaluation shuffle reuses an iteration's initial RNG seed")
                training_rng_checks += 1
            orbits.add(orbit)
            roots.add(ticket)
            layouts.append(layout)
        path = out / (phase + ".json")
        publish(path, dict(phase=phase, deck_seed=seed, stratum_cycle=list(STRATA), stacks=layouts))
        hashes[phase] = sha(path)
    spec = dict(version=HERE.name, game=GAME, sizing=SIZING, fields=list(FIELDS), seeds=list(SEEDS),
                early_iteration=t["stages"][1], late_iteration=t["stages"][-1], stages=t["stages"],
                layouts_sha256=hashes, protocol_sha256=sha(FORMAL), dev_deals=1, max_confirm_deals=e["clusters"],
                historic_unique_deck_roots=old_roots, historic_unique_stack_orbits=old_orbits,
                training_initial_rng_disjoint_checks=training_rng_checks)
    publish(out / "design.json", spec)
    return spec


def prepare(out=BASE):
    spec = schedule(out)
    exe = build()
    path = out / "exclusions.json"
    execute(exe, ["exclusions", out / "design.json"], path)
    proof = read(path)
    check(proof["accepted"] and proof["training_layouts_scanned"] == len(SEEDS) * spec["late_iteration"] and
          proof["heldout_distinct_multisets"] == 1 + spec["max_confirm_deals"] and
          proof["layouts_sha256"] == spec["layouts_sha256"], "exclusion certificate incomplete")
    return exe, spec


def bind(out=BASE):
    exe, spec = prepare(out)
    provenance = module("mixed_model_binding", EXPS / "zoom8-mixed-holdout-v2/design.py").provenance
    current_path = out / "train/bind.json"
    historic_path = GEN / "zoom8-mixed-rank-training-dose-v1/bind.json"
    v3, v2 = read(current_path), read(historic_path)
    models = {}
    common = None
    stages = spec["stages"]
    for seed in SEEDS:
        for label, which, n, version, bindings in (
                ("short", str(stages[0]), stages[0], GAME_VERSION, v3),
                ("early", str(stages[1]), stages[1], GAME_VERSION, v3),
                ("late", str(stages[2]), stages[2], GAME_VERSION, v3),
                ("v2", str(stages[2]), stages[2], "zoom8-mixed-depth-v2", v2)):
            cfg, entry = provenance(bindings["seeds"][str(seed)], seed, which, n, stages[-1], version)
            if label == "v2":
                archived = read(LEGACY / "receipts/freeze.json")["models"][f"at{n}-{seed}"]
                check(archived["sha256"] == entry["sha256"], "historical V2 comparator changed")
            else:
                cfg2 = read(v2["seeds"][str(seed)]["config"])
                check(all(cfg.get(k) == cfg2.get(k) for k in ("game","sizing","planned_iterations","schedule",
                         "snapshot_every","batch_size","checkpoint_every","extra_average_interval")),
                      "matched mixed V3 and V2 training schedules differ")
            models[f"{label}-{seed}"] = entry
            buckets = (str(Path(cfg["buckets"]).resolve()), cfg["bucket_hashes"])
            check(common is None or buckets == common, "mixed card abstractions")
            common = buckets
    f = dict(**spec, models=models, buckets=common[0], bucket_hashes=common[1],
             judge_sha256=sha(exe), training_bind_sha256=sha(current_path),
             v2_bind_sha256=sha(historic_path), exclusions_sha256=sha(out / "exclusions.json"),
             evaluation_source_sha256={p.relative_to(EXPS.parent).as_posix():sha(p) for p in (
                 HERE / "judge.py", HERE / "judge_verify.py", HERE / "score_migration.py",
                 OLD / "src/main.rs", OLD / "score.py", OLD / "reference.py", LEGACY / "score_dose.py",
                 EXPS.parent / "learning/zoom8_mccfr/src/mixed.rs", EXPS.parent / "learning/zoom8_mccfr/src/synthetic.rs")})
    publish(out / "freeze.json", f)
    return f


def play(out=BASE):
    # Require an existing registered model set and schedule on entry.
    engineering = read(HERE / "rules-verified.json")
    witness = read(out / "judge-smoke/verified.json")
    recovery = read(out / "train/recovery/receipt.json")
    check(engineering["accepted"] and engineering["counts"]["refund"] > 0
          and engineering["counts"]["two_or_more_sidepots"] > 0
          and witness["independently_replayed_hands"] == 384
          and recovery["profile"] == GAME_VERSION and recovery["interrupted_generation_ignored"],
          "engineering and V3 replay checks are incomplete")
    path = out / "freeze.json"
    old_digest = sha(path)
    f = bind(out)
    check(sha(path) == old_digest and sha(FORMAL) == f["protocol_sha256"], "binding changed")
    exe = BUILD / "target/release/mixed_holdout_judge.exe"
    raw = out / "confirm"
    raw.mkdir(exist_ok=True)
    receipts = {}
    for arm in ("fold", *f["models"]):
        receipt = execute(exe, ["eval", path, "confirm", f["max_confirm_deals"], arm], raw / (arm + ".jsonl"))
        receipts[arm] = receipt["raw_sha256"]
        print(arm, receipt["elapsed_seconds"], flush=True)
    publish(out / "judge-complete.json", dict(accepted=True, freeze_sha256=old_digest,
            protocol_sha256=f["protocol_sha256"], judge_sha256=sha(exe), raw_sha256=receipts,
            total_complete_hands=f["max_confirm_deals"] * 24 * len(receipts)))


def smoke(out=BASE):
    """Isolated engineering deck and seed-722 resume fixture. No formal payoff is read."""
    from judge_verify import load_arm
    exe = build()
    test = out / "judge-smoke"
    folder = test / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    recovery = out / "train/recovery"
    cfg, model = read(recovery / "config.json"), recovery / "full.bin"
    side = read(str(model) + ".export.json")
    check(cfg["seed"] not in SEEDS and side["rules"] == GAME_VERSION and side["policy_sha256"] == sha(model),
          "smoke must use the engineering-only V3 policy")
    draw = random.Random(0x6B2D4DF78FEB5923)
    schedule = dict(phase="smoke", deck_seed=0x831772AE778DB05E,
                    stacks=[make_layout(draw, STRATA[c % 4]) for c in range(16)])
    publish(test / "smoke.json", schedule)
    freeze = dict(game=GAME, sizing=SIZING, buckets=cfg["buckets"], bucket_hashes=cfg["bucket_hashes"],
                  models={"fixture":dict(file=str(model), rules=GAME_VERSION, sha256=sha(model))},
                  layouts_sha256={"smoke":sha(test / "smoke.json")}, judge_sha256=sha(exe))
    file = test / "freeze.json"
    publish(file, freeze)
    execute(exe, ["eval", file, "smoke", 16, "fixture"], folder / "fixture.jsonl")
    _, _, proof = load_arm(test, "smoke", 16, "fixture", freeze, schedule)
    publish(test / "verified.json", proof)
    print(proof)
    # The same freeze document and ledger format are accepted by the actual archived V2 binary.
    # Use a separate fixture registration to preserve all earlier engineering witnesses.
    archive = GEN / LEGACY.name / "freeze.json"
    orig_exe = GEN / "zoom8-mixed-judge-build-v2/release/mixed_holdout_judge.exe"
    check(sha(orig_exe) == "99b3a73b37e7121085ed3dbedb65ba83d4def00c9379ab670a240c6a9b8ae81e",
          "historical V2 judge changed")
    legacy = read(archive)["models"]["at4194304-11"]
    freeze["models"] = {"legacy":legacy}
    comparison = test / "compat.json"
    publish(comparison, freeze)
    first = execute(orig_exe, ["eval", comparison, "smoke", 16, "legacy"], folder / "legacy-old.jsonl")
    second = execute(exe, ["eval", comparison, "smoke", 16, "legacy"], folder / "legacy.jsonl")
    check(first["raw_sha256"] == second["raw_sha256"], "old and new judges disagree on V2")
    _, _, old_proof = load_arm(test, "smoke", 16, "legacy", freeze, schedule)
    publish(test / "v2-compatibility.json", dict(accepted=True, old_exe_sha256=sha(orig_exe),
            new_exe_sha256=sha(exe), byte_identical_ledger_sha256=first["raw_sha256"], independent=old_proof))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["schedule", "prepare", "bind", "play", "build", "smoke"])
    choice = p.parse_args().command
    {"schedule":schedule,"prepare":prepare,"bind":bind,"play":play,"build":build,"smoke":smoke}[choice]()
