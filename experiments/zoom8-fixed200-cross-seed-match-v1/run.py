"""Run the preregistered singleton-vs-other-seed matchup using original native policies."""
import argparse
import itertools
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
GENERATED = EXPERIMENTS / "generated"
BASE = GENERATED / HERE.name
PROTOCOL = HERE / "protocol.json"
SEAL = "ff78588f9c07dd587464451adf62201df7872f18167e2bca792172efd0145026"
PREVIOUS = EXPERIMENTS / "zoom8-fixed200-checkpoint-match-v1"
SOURCE = EXPERIMENTS / "zoom8-fixed200-100m-validation-v1"
SOURCE_RUN = GENERATED / SOURCE.name
BUILD = GENERATED / (HERE.name + "-build")

# Use the same guarded, durable subprocess runner as the previous formal evaluation.
sys.path.insert(0, str(EXPERIMENTS / "zoom8-mixed-holdout-v1"))
from protocol import check, publish, read, sha
from run import execute


def build():
    archive = GENERATED / "zoom8-fixed200-compact-validation-judge-build"
    source = BUILD / "src"
    source.mkdir(parents=True, exist_ok=True)
    pins = {
        "main.rs": "3c5cb4c61bbc717443cb5300d1eae923468f34eef957508095d73bf2cccb2daa",
        "batch.rs": "b9e2a791c177288526c218f632d31efc1e645db071e8fa0f684b4f699de9e0a4",
        "interventions.rs": "afae92d51a65f037b826e4dac0bb4a1c40e417ccf071a9d8d5e6ed309b345b08",
    }
    for name, expected in pins.items():
        check(sha(archive / "src" / name) == expected, "archived native input changed: " + name)
    match = PREVIOUS / "match.rs"
    check(sha(match) == "14ec5d818561021441acfec4eaa0c592d35ce71c3b45035a9e4f526832f61c96",
          "archived match engine changed")
    lookup, marker, _ = (archive / "src/main.rs").read_text(encoding="utf8").partition("struct Outcome{")
    engine, entry, _ = match.read_text(encoding="utf8").partition("fn main()")
    check(marker and entry, "cannot isolate audited lookup and full-hand engine")
    (source / "main.rs").write_text(lookup + engine + (HERE / "match.rs").read_text(encoding="utf8"),
                                    encoding="utf8")
    for name in ("batch.rs", "interventions.rs"):
        shutil.copyfile(archive / "src" / name, source / name)
    for name in ("Cargo.lock", "Cargo.toml"):
        original = (archive / name).read_text(encoding="utf8")
        (BUILD / name).write_text(original.replace("fixed_compact_judge", "cross_seed_match"), encoding="utf8")
    subprocess.run(["cargo", "build", "--locked", "--release", "--offline", "--manifest-path", BUILD / "Cargo.toml"],
                   check=True)
    return BUILD / "target/release/cross_seed_match.exe"


def bind_specs(design):
    prior_protocol = SOURCE / "protocol.json"
    prior_sha = sha(prior_protocol)
    prior_models = read(prior_protocol)["models"]
    binding = read(SOURCE_RUN / "judge-complete.json")
    check(prior_sha == design["source_protocol_sha256"] == binding["protocol_sha256"] and binding["accepted"],
          "source evaluation failed identity checks")
    specs = {}
    checked_buckets = set()
    for seed, (stage, iteration) in itertools.product(design["training_seeds"], design["stages"].items()):
        arm = f"compact-{iteration}-{seed}"
        source = SOURCE_RUN / "specs" / (arm + ".json")
        spec = read(source)
        model = Path(spec["model"])
        check(sha(source) == binding["arm_specs"][arm], "model specification changed: " + arm)
        check(prior_models[arm] == sha(model) == spec["model_sha256"], "frozen model changed: " + arm)
        check(sha(str(model) + ".export.json") == spec["export_sha256"] and spec["stage"] == iteration
              and spec["training_seed"] == seed, "export identity mismatch: " + arm)
        for name, value in spec["bucket_hashes"].items():
            item = (Path(spec["buckets"]) / name, value)
            if item not in checked_buckets:
                check(sha(item[0]) == value, "card abstraction changed: " + name)
                checked_buckets.add(item)
        specs[seed, stage] = source
    return specs


def run():
    check(sha(PROTOCOL) == SEAL, "protocol differs from frozen decision")
    design = read(PROTOCOL)
    specs = bind_specs(design)
    exe = build()
    raw = BASE / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    clusters = design["evaluation"]["clusters"]
    cells = {}
    raw_hashes = {}
    trace_hashes = {}
    for (hero, opponent), o_stage, h_stage in itertools.product(
            itertools.permutations(design["training_seeds"], 2), design["stages"], design["stages"]):
        label = f"seed{hero}-vs{opponent}-{o_stage}-{h_stage}"
        ledger = raw / (label + ".bin")
        trace = raw / (label + ".trace.jsonl")
        hero_spec = specs[hero, h_stage]
        opp_spec = specs[opponent, o_stage]
        receipt = execute(exe, [hero_spec, opp_spec, PROTOCOL, trace], ledger)
        check(ledger.stat().st_size == 36 * 8 * clusters, "incomplete ledger: " + label)
        raw_hashes[label] = receipt["raw_sha256"]
        trace_hashes[label] = sha(trace)
        cells[label] = dict(hero_seed=hero, opponent_seed=opponent, hero_stage=h_stage, opponent_stage=o_stage,
                            hero_spec_sha256=sha(hero_spec), opponent_spec_sha256=sha(opp_spec),
                            hero_sha256=read(hero_spec)["model_sha256"], opponent_sha256=read(opp_spec)["model_sha256"])
        print(f"{label}: {clusters * 8:,} hands, {receipt['elapsed_seconds']:.2f} s", flush=True)
    check(len(cells) == 24, "missing policy assignments")
    publish(BASE / "judge-complete.json", dict(
        accepted=True, protocol_sha256=SEAL, exe_sha256=sha(exe), raw_sha256=raw_hashes,
        trace_sha256=trace_hashes, cells=cells, complete_hands=len(cells)*8*clusters,
        codes={name: sha(HERE / name) for name in ("run.py", "match.rs")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    if args.build_only:
        print(build())
    else:
        run()
