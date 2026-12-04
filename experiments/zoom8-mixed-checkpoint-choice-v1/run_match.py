"""Play the 24 frozen mixed-stack checkpoint matchups without training."""
import argparse
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
GEN = EXP / "generated"
BASE = GEN / HERE.name
BUILD = BASE / "native-build"
OLD = EXP / "zoom8-mixed-holdout-v1"
MIGRATION = EXP / "zoom8-mixed-local-migration-v1"
FORMAL = HERE / "protocol.json"
SEAL = "90c768456dc8359d592cfebb5d305646594c67d4a3e6faffe20701e8a6b463f9"
MODELS = MIGRATION / "receipts/freeze.json"
SOURCE_SHA = "cb94356211a7f0e3d4d5ee9f9cffc1294a42bfbd46e78b63ef389a9bac4fcc89"
sys.path.insert(0, str(OLD))
from protocol import check, make_layout, publish, read, sha
from run import execute


def build():
    src = OLD / "src/main.rs"
    check(sha(src) == "9cb20e6c3e2c60630dcd8b55231a392fdd7f1b6d7ac576c4dd11514bd8b97acf",
          "frozen mixed-judge inference changed")
    check(sha(OLD/"Cargo.toml") == "d52cec024f1ffde5913a67792524e661a06a23100f16c08797b12a87f328baea"
          and sha(OLD/"Cargo.lock") == "bfe70a624edacedf863cb8d26beb4ca713e38a656c9c0f680e3ec7092541d73c",
          "archived judge dependency manifest changed")
    lookup, marker, _ = src.read_text(encoding="utf8").partition("struct Policy<'a>")
    check(marker, "cannot find original average-policy reader")
    crate = "mixed_checkpoint_choice"
    manifest = (OLD/"Cargo.toml").read_text(encoding="utf8").replace("mixed_holdout_judge",crate)
    manifest = manifest.replace("../../learning/zoom8_mccfr", (EXP.parent/"learning/zoom8_mccfr").as_posix())
    lock = (OLD/"Cargo.lock").read_text(encoding="utf8").replace("mixed_holdout_judge",crate)
    section = f'name = "{crate}"\nversion = "0.1.0"\ndependencies = [\n'
    check(lock.count(section) == 1, "unexpected Cargo.lock format")
    lock = lock.replace(section, section+' "rayon",\n')
    (BUILD/"src").mkdir(parents=True,exist_ok=True)
    files = {"src/main.rs":lookup+(HERE/"match.rs").read_text(encoding="utf8"),
             "Cargo.toml":manifest+'\nrayon = "1"\n', "Cargo.lock":lock}
    for name, value in files.items():
        path = BUILD/name
        if not path.exists() or path.read_text(encoding="utf8") != value:
            path.write_text(value, encoding="utf8")
    target = BASE/"build"
    subprocess.run(["cargo","build","--release","--locked","--offline","--manifest-path",BUILD/"Cargo.toml",
                    "--target-dir",target],check=True)
    return target/f"release/{crate}.exe"


def specs():
    check(sha(FORMAL)==SEAL and sha(MODELS)==SOURCE_SHA, "frozen protocol/model set changed")
    p, freeze = read(FORMAL), read(MODELS)
    check(p["source_freeze_sha256"]==SOURCE_SHA and p["training_seeds"]==[11,22,33]
          and p["versions"]==["v2","v3"] and p["iterations"]==4_194_304, "unexpected match eligibility")
    for name, identity in freeze["bucket_hashes"].items():
        check(sha(Path(freeze["buckets"])/name)==identity, "changed bucket table")
    result = {}
    for seed, version in itertools.product(p["training_seeds"],p["versions"]):
        source = freeze["models"][f"{'late' if version=='v3' else 'v2'}-{seed}"]
        config, model = Path(source["config"]), Path(source["file"])
        side_path = Path(str(model)+".export.json")
        cfg, side = read(config), read(side_path)
        check(sha(config)==source["config_sha256"]==side["config_sha256"]
              and sha(model)==source["sha256"]==side["policy_sha256"] and sha(side_path)==source["export_sidecar_sha256"]
              and source["seed"]==side["seed"]==seed and source["stage"]==side["iteration"]==4_194_304
              and cfg["format"]==side["rules"]==source["rules"]=="zoom8-mixed-depth-"+version
              and side["mode"]=="average_or_uniform" and cfg["game"]==freeze["game"]
              and cfg["sizing"]==freeze["sizing"] and cfg["bucket_hashes"]==freeze["bucket_hashes"],
              "mixed export did not match its pre-existing frozen profile")
        data = {**source, "version":version, "buckets":freeze["buckets"], "bucket_hashes":freeze["bucket_hashes"],
                "game":freeze["game"], "sizing":freeze["sizing"]}
        registration = BASE/"specs"/f"{version}-{seed}.json"
        registration.parent.mkdir(parents=True, exist_ok=True)
        publish(registration,data)
        result[seed,version] = registration
    return result


def receipts():
    path = BASE/"confirm.json"
    receipt = read(HERE/"schedule-receipt.json")
    exclusions = BASE/"exclusions.json"
    check(receipt["accepted"] and receipt["protocol_sha256"]==SEAL
          and receipt["schedule_sha256"]==sha(path) and receipt["exclusions_sha256"]==sha(exclusions)
          and receipt["training_layouts_scanned"]==3*4_194_304
          and receipt["evaluated_layouts"]==receipt["distinct_evaluation_stack_multisets"]==131072,
          "frozen schedule or unseen-layout evidence changed")
    return receipt


def run():
    receipt = receipts()
    bound = specs()
    exe = build()
    p = read(FORMAL)
    n = p["evaluation"]["clusters"]
    raw = BASE/"raw"
    raw.mkdir(exist_ok=True)
    bins, traces, cells = {}, {}, {}
    # Immutable input lock is created before dealing any formal hand.
    lock = BASE/"match-lock.json"
    publish(lock, dict(protocol_sha256=SEAL, schedule_sha256=receipt["schedule_sha256"],
                       exe_sha256=sha(exe), source_sha256=SOURCE_SHA,
                       model_specs={k.name:sha(k) for k in bound.values()},
                       judge_sources={k:sha(HERE/k) for k in ("run_match.py","match.rs")}))
    for (hero,opponent), o_ver, h_ver in itertools.product(itertools.permutations(p["training_seeds"],2),
                                                          p["versions"],p["versions"]):
        stem = f"seed{hero}-vs{opponent}-{o_ver}-{h_ver}"
        h, o = bound[hero,h_ver], bound[opponent,o_ver]
        ledger, trace = raw/(stem+".bin"), raw/(stem+".trace.jsonl")
        metrics = execute(exe, [h,o,FORMAL,BASE/"confirm.json",trace], ledger)
        check(ledger.stat().st_size == n*8*36, "incomplete net ledger")
        bins[stem], traces[stem] = metrics["raw_sha256"], sha(trace)
        cells[stem] = dict(hero_seed=hero,opponent_seed=opponent,hero_version=h_ver,opponent_version=o_ver,
                           hero_sha256=read(h)["sha256"],opponent_sha256=read(o)["sha256"])
        print(stem, f"{metrics['elapsed_seconds']:.2f}s", flush=True)
    check(len(cells)==24, "incomplete cross-seed matrix")
    publish(BASE/"judge-complete.json", dict(accepted=True,protocol_sha256=SEAL,source_freeze_sha256=SOURCE_SHA,
            schedule_sha256=receipt["schedule_sha256"],exclusions_sha256=receipt["exclusions_sha256"],
            exe_sha256=sha(exe),lock_sha256=sha(lock),complete_hands=n*8*len(cells),
            raw_sha256=bins,trace_sha256=traces,cells=cells))


def smoke():
    bound = specs()
    exe = build()
    target = BASE/"smoke"
    target.mkdir(exist_ok=True)
    n, k = 20, 0x43524F53534D4F4B
    rng = random.Random(k ^ 0x4C41594F5554)
    schedule = target/"schedule.json"
    protocol = target/"fixture.json"
    levels = ("iid","interior","boundary")
    publish(schedule,dict(deck_seed=k,stacks=[make_layout(rng,levels[c%3]) for c in range(n)]))
    publish(protocol,dict(evaluation=dict(clusters=n,deck_seed=k),domain="off-holdout engineering"))
    model_hash = {}
    for label, h, o in (("seed11-vs22-v2-v3",(11,"v3"),(22,"v2")),
                        ("seed11-vs22-v3-v2",(11,"v2"),(22,"v3"))):
        digests = []
        for suffix in ("one","two"):
            ledger = target/(label+"-"+suffix+".bin")
            trace = ledger.with_suffix(".trace.jsonl")
            m = execute(exe,[bound[h],bound[o],protocol,schedule,trace],ledger)
            check(ledger.stat().st_size == n*8*36,"wrong development ledger size")
            rows = [json.loads(row) for row in trace.read_bytes().splitlines()]
            check(rows[0]["hero_sha256"]==read(bound[h])["sha256"] and rows[0]["opponent_sha256"]==read(bound[o])["sha256"]
                  and rows[-1]["complete_hands"]==n*8 and rows[-1]["illegal"]==rows[-1]["settlement_errors"]==0
                  and len(rows)==18,"wrong development identities/schedule")
            digests.append((m["raw_sha256"],sha(trace)))
        check(digests[0]==digests[1],"development output changed on the same input")
        model_hash[label]=digests[0]
    publish(target/"complete.json",dict(accepted=True,n=n,unique_matchup_tables=2*n*8,
                                       duplicate_tables=2*n*8,hashes=model_hash))
    print("development checked",2*n*8,"unique tables", flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["build","smoke","play"])
    action = parser.parse_args().command
    {"build":build,"smoke":smoke,"play":run}[action]()
