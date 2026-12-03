"""Seal the six existing models, common fresh deals, and original scale-up gates."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE.parent/"generated"/HERE.name
PRIOR = HERE.parent/"zoom8-blueprint-learning-recheck-v1"
GOLD = Path("E:/eightzoom/outputs")/PRIOR.name
FIELDS = ["rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag"]
N = 17408


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, value):
    with Path(path).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def external(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare():
    old = read(PRIOR/"freeze.json")
    refs = read(PRIOR/"result.json")["verified_raw_sha256"]
    models = []
    for item in old["models"]:
        seed, stage = item["seed"], item["stage"]
        if stage not in (500_000,1_000_000):
            continue
        manifest = read(item["manifest"])
        name = f"{seed}-{stage}.jsonl"
        if (sha(item["manifest"]) != item["sha256"] or manifest["game"] != old["config"]["game"]
                or manifest["sizing"] != old["config"]["sizing"] or sha(GOLD/name) != refs[name]
                or manifest["completed_boundary"] != stage or manifest["seed"] != seed):
            raise ValueError("model identity, rules or historic reference changed")
        models.append(dict(seed=seed, stage=stage, manifest=item["manifest"], sha256=item["sha256"],
                           clusters=N, golden_file=str(GOLD/name), golden_sha256=refs[name]))
    if [(m["seed"],m["stage"]) for m in models] != [(s,t) for s in (11,22,33) for t in (500000,1000000)]:
        raise ValueError("incomplete paired checkpoints")
    control = old["control_exe"]
    config = Path(control).parent.parent/"eval-config.json"
    if sha(control) != old["executable_hashes"][control] or read(config) != old["config"] or sha(GOLD/"controls.jsonl") != refs["controls.jsonl"]:
        raise ValueError("control or old control reference changed")
    recent = HERE.parent/"zoom8-single-raise-budget-v1"
    helper = external(recent/"protocol.py", "single_raise_protocol")
    recent_spec = read(recent/"freeze.json")
    label = "eightzoom-multiseed-payoff-v1|2026-12-04|new-deals|11-22-33|500k-vs-1m|full-hand"
    deck = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")
    new = helper.deal_inputs(deck, N)
    schedules = {x["deck_seed"]: x["clusters"] for x in recent_spec["earlier_schedules"]}
    schedules[recent_spec["deck_seed"]] = recent_spec["clusters"]
    # Earlier development and formal schedules identified from the native run headers.
    schedules.update({20261202:1,87654321:16,202611260501:1024,202611260701:128,202611260702:2048,
                      202611260703:2048,202611260704:16,202611261300:256,202611261301:8192,
                      202611261401:128,202611261402:16,202611261601:256,202611261602:8192,
                      202611261701:256,202611261702:8192,202611261801:256,202611261802:11264,
                      202611262201:256,202611262202:8192,202611270429:8192,3754743137730141461:1024})
    if len(new) != N or any(new & helper.deal_inputs(s,n) for s,n in schedules.items()):
        raise ValueError("fresh and historical deals share an RNG input")
    freeze = dict(version=HERE.name, seeds=[11,22,33], stages=[500000,1000000], clusters=N,
        deck_seed_label=label, deck_seed=deck, fields=FIELDS, config=old["config"], models=models,
        golden_clusters=32, golden_deck_seed=old["deck_seed"], buckets=old["buckets"],
        control_exe=control, control_config=str(config), control_sha256=sha(control),
        golden_controls_file=str(GOLD/"controls.jsonl"), golden_controls_sha256=refs["controls.jsonl"],
        previous_freeze_sha256=sha(PRIOR/"freeze.json"), previous_result_sha256=sha(PRIOR/"result.json"),
        earlier_schedules={str(s):n for s,n in sorted(schedules.items())},
        practical_bb100=25, development_cluster_sd_bb100=old["development_cluster_sd_bb100"],
        design="Same fresh deals, eight rotations, three fixed opponent mechanisms. Use each entire original model, "
               "identical native action tape, native missing-row behavior and exact net settlement. Analysis conditional "
               "on the three available trained seeds; source and seat occurrences are not independent deal clusters.",
        primary="Difference of 1M minus 500k on full-hand net original BB/100, equal weights across seeds, fields and seats, "
                "paired 95% normal CI over deals. Growth requires point >=25, lower>0 and >=2 seed points positive.",
        decision="Use existing scale-up gates. Require growth, no individual source overall paired CI upper<0, "
                 "1M minus fold/free-check overall upper>=0, and existing tail rule NO_OBSERVED_REGRESSION. "
                 "Reject scale-up for clearly adverse source/tail, clear practical exclusion or clearly below control. "
                 "Otherwise insufficient evidence if a required gate is unresolved. No interim outcome-based changes.",
        tail="Each arm's own worst 10% of complete individual seat-hand net returns, fractional boundary, original BB/hand. "
             "Average pooled tournament-free results across balanced exposures; paired cluster influence CI for late minus early. "
             "Show full-stack loss frequencies/difference in percentage points, and results by fixed seed and source, "
             "to expose a tail saturated at -200BB. Positive risk difference in full-loss frequency means more stack losses.",
        resources=dict(training=False, paid_api_usd=0, search=False, min_available_gib=4, min_free_disk_gib=50))
    dest = HERE/"freeze.json"
    if not dest.exists():
        publish(dest,freeze)
    elif read(dest) != freeze:
        raise ValueError("refusing to change an existing freeze")
    print(sha(dest), flush=True)


if __name__ == "__main__":
    prepare()
