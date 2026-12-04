"""Play the three final exports at all eight seats and independently settle each hand."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from train import BASE, HERE, ROOT, STAGES, SEEDS, read, sha, check, publish

sys.path.insert(0, str(ROOT))
from verification.mixed_stack_v1.audit import expected


def build():
    source = HERE.parent / "zoom8-mixed-holdout-v1"
    original = source / "src/main.rs"
    check(sha(original) == "9cb20e6c3e2c60630dcd8b55231a392fdd7f1b6d7ac576c4dd11514bd8b97acf",
          "holdout policy query changed")
    prefix, marker, _ = original.read_text(encoding="utf8").partition("struct Policy<'a>")
    check(marker, "missing original average policy lookup")
    crate = BASE / "selfplay-build"
    (crate/"src").mkdir(parents=True, exist_ok=True)
    files = {"src/main.rs": prefix + (HERE/"selfplay.rs").read_text(encoding="utf8"),
             "Cargo.toml": (source/"Cargo.toml").read_text(encoding="utf8").replace("mixed_holdout_judge","mixed_selfplay_smoke")
                  .replace("../../learning/zoom8_mccfr",(ROOT/"learning/zoom8_mccfr").as_posix()),
             "Cargo.lock": (source/"Cargo.lock").read_text(encoding="utf8").replace("mixed_holdout_judge","mixed_selfplay_smoke")}
    for name, data in files.items():
        path = crate/name
        if not path.exists() or path.read_text(encoding="utf8") != data:
            path.write_text(data, encoding="utf8")
    target = BASE/"build"
    subprocess.run(["cargo","build","--locked","--offline","--release","--jobs","2",
                    "--target-dir",target,"--manifest-path",crate/"Cargo.toml"],check=True)
    return target/"release/mixed_selfplay_smoke.exe"


def smoke(binary, run, out):
    out.mkdir(parents=True,exist_ok=True)
    bind = read(run/"bind.json")
    files, counts = {}, Counter()
    seats, source_counts = Counter(), Counter()
    publish(out/"inputs.json", {"exe_sha256":sha(binary),"bind_sha256":sha(run/"bind.json"),
                                "hands_per_model":256,"deck_seed":0x4d335f534d4f4b45})
    for seed in SEEDS:
        arm = bind["seeds"][str(seed)]
        ledger = out/f"seed-{seed}.jsonl"
        if not ledger.exists():
            temp = ledger.with_suffix(f".{uuid4().hex}.partial")
            subprocess.run([binary, arm["config"], arm["late"], temp], check=True)
            temp.rename(ledger)
        with ledger.open("rb") as stream:
            seen = 0
            for c, line in enumerate(stream):
                req = json.loads(line)
                check(req["id"] == c and len(req["actions"]) == len(req["sources"]), "incomplete native hand")
                oracle = expected(req, counts)
                check(oracle["payout"] == req["net"] and oracle["rake"] == req["rake"]
                      and [s["actor"] for s in oracle["states"]] == req["actors"],
                      f"independent payoffs, rake or actors differ at {seed}/{c}")
                for state, actor, source in zip(oracle["states"], req["actors"], req["sources"]):
                    check(source in (0,1,2), "unknown policy source")
                    seats[actor] += 1
                    source_counts[state["street"],source] += 1
                seen += 1
            check(seen == 256, "partial smoke ledger")
        files[str(seed)] = {"model_sha256": sha(Path(arm["late"])), "ledger_sha256":sha(ledger)}
    check(all(seats[s] for s in range(8)) and all(source_counts[s,0] for s in range(4)), "missing role/street")
    report = {"accepted":True,"profile":bind["profile"],"iteration":STAGES[-1],"seed_exports":files,
              "counts":dict(counts),"decisions_per_seat":[seats[s] for s in range(8)],
              "support_columns":["learned_average","zero_weight_uniform","missing_key_uniform"],
              "support_by_street":[[source_counts[s,k] for k in range(3)] for s in range(4)],
              "source_program_sha256":sha(HERE/"selfplay.rs"), "native_sha256":sha(binary),
              "use":"256 separate development deals x three final policies. All seats play the same given export independently. Engineering round trip only; no payoff assessment, training or model selection."}
    publish(out/"receipt.json",report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,default=BASE/"train")
    parser.add_argument("--out",type=Path,default=BASE/"selfplay")
    parser.add_argument("--build-only",action="store_true")
    args=parser.parse_args()
    exe=build()
    if not args.build_only:
        smoke(exe,args.train.resolve(),args.out.resolve())
