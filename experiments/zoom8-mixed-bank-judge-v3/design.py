"""Preregister independent deal/stack holds and bind same-trajectory estimator pairs."""
import hashlib
import importlib.util
from pathlib import Path
import random
import struct
import sys

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
V1 = EXPS / "zoom8-mixed-holdout-v1"
V2 = EXPS / "zoom8-mixed-holdout-v2"
ATTR = EXPS / "zoom8-mixed-v2-street-attribution"
OUT = EXPS / "generated" / HERE.name
COMPAT = EXPS / "generated/zoom8-mixed-judge-build-v2/release/mixed_holdout_judge.exe"
sys.path.insert(0, str(V1))
from protocol import DEV_N, MAX_N, GAME, SIZING, STRATA, SEEDS, FIELDS, check, make_layout, publish, read, sha
from reference import mix


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = load_source("frozen_v2_design", V2 / "design.py")


def domain(phase, name):
    return int.from_bytes(hashlib.sha256(f"eightzoom/mixed-50-300/raw-RM-bank-v3/{phase}/{name}".encode()).digest()[:8], "big")


def design(out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    roots = v2.old_rootset()
    orbits = set()
    previous = {}
    for directory, phases in ((V1, ("dev","confirm")), (V2, ("dev","confirm")), (ATTR, ("dev",))):
        freeze = read(directory / "receipts/freeze.json")
        for phase in phases:
            path = EXPS / "generated" / directory.name / (phase + ".json")
            previous[f"{directory.name}/{phase}"] = digest = sha(path)
            check(digest == freeze["layouts_sha256"][phase], "reserved historical layout checksum")
            past = read(path)
            for i, row in enumerate(past["stacks"]):
                orbits.add(tuple(sorted(row)))
                roots.add(past["deck_seed"] ^ mix(i))
    old_count = len(orbits)
    digests = {}
    for phase,n in (("dev",DEV_N), ("confirm",MAX_N)):
        seed = domain(phase,"deals")
        rng = random.Random(domain(phase,"layouts"))
        stacks = []
        for i in range(n):
            v = make_layout(rng, STRATA[i%4])
            orbit = tuple(sorted(v))
            ticket = seed ^ mix(i)
            check(orbit not in orbits and ticket not in roots, "holdout stack multiset or deck root repeated")
            orbits.add(orbit)
            roots.add(ticket)
            stacks.append(v)
        path = out / (phase + ".json")
        publish(path, dict(format="zoom8-mixed-bank-holdout-v3", phase=phase, deck_seed=seed,
                           stratum_cycle=list(STRATA), stacks=stacks))
        digests[phase] = sha(path)
    spec = dict(version=HERE.name, game=GAME, sizing=SIZING, seeds=list(SEEDS),fields=list(FIELDS),
        early_iteration=65536, late_iteration=262144, dev_deals=DEV_N,max_confirm_deals=MAX_N,
        previous_schedules=previous, excluded_prior_multisets=old_count, layouts_sha256=digests,
        estimator="Uniform draw of one contemporaneous regret-matched strategy at 4096-step intervals per Hero per hand. Same component for all streets. Strict early prefix of late. No opponent identity in selection. Four independent tickets as inner replicates, shared across counterfactuals. All seats, fields, seeds and draws kept within deal for inference.",
        primary_ci_level=.9875, primary_power=.8, practical_gain_bb100=25, true_gain_for_power=50,
        design_sd_inflation=1.15, minimum_confirm_iid_deals=1024,
        secondary="Late bank vs co-trained late average: stronger pooled return, OR positive budget return plus pooled noninferiority > -25. Secondary two-sided 99.375% intervals (Bonferroni across two routes). Alternatives +50 superiority, +50 budget and 0 pooled NI. Power for primary and at least one secondary path, .8 for standalone test, .9 each for two-test route.",
        dev_guard="At least two seeds positive bank-stage gains. Each of three iid opponent-source point gains nonnegative. IID bank-stage CVaR10 change >= -2BB and 95% upper >=0. Adequate powered sample within ceiling. Frozen before data. On failed guard do not open blind.",
        formal="Stage gain >=25BB/100 and primary lower>0; at least two seeds positive; no reliable source, stress-stratum, tail or fold-control loss per previous V2 gate; CVaR point >=0; positive supported decisions for all four streets. Economic cross-estimator threshold also required.",
        guardrails="4GiB free RAM, 50GiB free disk, no paid or outside services. Reports conditional on these fixed policies and three synthetic opponents.")
    publish(out / "design.json",spec)
    return spec


def bank_binding(row, stage, seed, count, cfg, legacy):
    file = Path(row["bank_"+stage]).resolve()
    bank = read(file)
    check(bank["format"] == "zoom8-instantaneous-bank-v1" and bank["profile"] == v2.VERSION
          and bank["selection"] == "uniform-per-seat-per-hand" and bank["seed"] == seed
          and bank["iteration"] == count*4096 and bank["planned_iterations"] == 262144
          and len(bank["components"]) == count, "bank version, count or horizon mismatch")
    config = file.parent / bank["config"]
    check(bank["config_sha256"] == legacy["config_sha256"] == sha(config)
          and bank["bucket_hashes"] == cfg["bucket_hashes"], "bank mismatch with legacy config")
    last = None
    for i, component in enumerate(bank["components"], 1):
        path = file.parent / component["path"]
        marker_path = file.parent / component["marker"]
        marker = read(marker_path)
        check(component["iteration"] == marker["iteration"] == i*4096
              and marker["seed"] == seed and marker["rules"] == v2.VERSION
              and marker["config_sha256"] == bank["config_sha256"]
              and marker["bucket_hashes"] == bank["bucket_hashes"], "bank time or marker mismatch")
        check(path.resolve() == (marker_path.parent / "blueprint.bin").resolve()
              and sha(path) == marker["checkpoint_sha256"] == component["sha256"]
              and sha(marker_path) == component["marker_sha256"], "unverified bank component")
        with path.open("rb") as f:
            magic, rows, slots = struct.unpack("<8sQQ", f.read(24))
        check(magic == b"PLBP4\0\0\0" and rows == component["rows"] and slots == component["slots"]
              and path.stat().st_size == 24+18*rows+4*slots, "component physical geometry")
        last = component
    check(last["marker_sha256"] == legacy["marker_sha256"] and
          read(Path(legacy["file"]+".export.json"))["checkpoint_sha256"] == last["sha256"],
          "bank endpoint and legacy originate from different training trajectories")
    return (dict(file=str(file), sha256=sha(file), stage=bank["iteration"], seed=seed, rules=v2.VERSION,
                 count=count, config_sha256=bank["config_sha256"]),bank["components"])


def bind(out, path):
    f = design(out)
    bind = read(path)
    models = {}
    buckets = None
    for seed in SEEDS:
        row = bind["seeds"][str(seed)]
        prefix = None
        for stage, count in (("early",16), ("late",64)):
            cfg, legacy = v2.provenance(row,seed,stage,count*4096,262144,v2.VERSION)
            models[f"{stage}-{seed}"] = legacy
            model, components = bank_binding(row,stage,seed,count,cfg,legacy)
            models[f"bank-{stage}-{seed}"] = model
            if prefix is None:
                prefix = components
            else:
                check(components[:len(prefix)] == prefix, "early bank changed in late manifest")
            current=(str(Path(cfg["buckets"]).resolve()),cfg["bucket_hashes"])
            check(buckets is None or current == buckets,"models use different bucket tables")
            buckets=current
    spec=dict(**f, models=models, buckets=buckets[0], bucket_hashes=buckets[1],bind_sha256=sha(path),
              design_sha256=sha(out/"design.json"))
    publish(out/"freeze.json",spec)
    return spec


if __name__ == "__main__":
    design()
    print(sha(OUT/"design.json"))
