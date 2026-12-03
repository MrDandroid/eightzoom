"""Exhaust the audit's tiny finite reference, then compare with the unchanged private Rust accumulator."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NATIVE = ROOT / "learning/zoom8_mccfr"


def exact(name):
    """Only fold/limp paths end in the target merged row; unmerged cases take the fold path."""
    merged = name in ("merged_support", "blockers_aa", "blockers_77")
    blocker_case = name.startswith("blockers")
    hero_rank = 5 if name == "blockers_77" else 12
    hero = {4 * hero_rank + 2, 4 * hero_rank + 3}
    villain = list(combinations(sorted(set(range(52)) - hero), 2)) if blocker_case else [(0, 1)]
    rows = {key: [F(0), F(0)] for key in ("own_reach_projection", "occupancy", "native_support")}
    for t in range(2):
        for hole in villain:
            if name == "merged_support":
                transitions = (F(1, 4), F(0)) if t == 0 else (F(1, 2), F(1, 2))
            elif (name == "opponent_zero_unmerged" or blocker_case and not any(c // 4 == 12 for c in hole)) and t == 0:
                transitions = (F(0), F(0))
            else:
                transitions = (F(1), F(0))
            for p in transitions[:2 if merged else 1]:
                rows["own_reach_projection"][t] += 1
                rows["occupancy"][t] += p
                rows["native_support"][t] += int(p > 0)
    values = {key: str(mass[0] / sum(mass)) for key, mass in rows.items()}
    return dict(fold_probability=values, legal_villain_deals=len(villain),
                native_fold_call_counts=list(map(int, rows["native_support"])))


def native():
    generated = ROOT / "experiments/generated/zoom8-merged-average-audit-v1"
    crate = generated / "native"
    src = crate / "src"
    src.mkdir(parents=True, exist_ok=True)
    source = (NATIVE / "src/trainer.rs").read_bytes()
    fixture = (HERE / "native_fixture.rs").read_bytes()
    (src / "trainer.rs").write_bytes(source + b"\n" + fixture)
    (src / "main.rs").write_text(
        '#![allow(dead_code)]\npub use zoom8_mccfr::{capture_updates, game, store};\n'
        'mod trainer;\nfn main(){println!("{}",trainer::audit_main());}\n', encoding="utf-8")
    template = (NATIVE / "Cargo.toml").read_text(encoding="utf-8")
    deps = template.split("[dependencies]", 1)[1].split("[profile.release]", 1)[0]
    deps = deps.replace("../../experiments/generated", (ROOT / "experiments/generated").as_posix())
    (crate / "Cargo.toml").write_text(
        '[package]\nname="mixed_average_finite_audit"\nversion="0.1.0"\nedition="2021"\n'
        '[workspace]\n[dependencies]\nzoom8_mccfr={path="' + NATIVE.as_posix() + '"}\n' + deps, encoding="utf-8")
    (crate / "Cargo.lock").write_bytes((NATIVE / "Cargo.lock").read_bytes())
    proc = subprocess.run(["cargo", "run", "--offline", "--quiet", "--manifest-path", str(crate / "Cargo.toml")],
                          check=True, stdout=subprocess.PIPE, text=True, env={
                              **os.environ, "CARGO_TARGET_DIR":str(generated / "build")})
    return json.loads(proc.stdout), sha256(source).hexdigest(), sha256(fixture).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "receipt.json")
    args = parser.parse_args()
    native_rows, source_hash, fixture_hash = native()
    expected = {"unmerged_control": ("1/2", "1/2", "1/2"),
                "merged_support": ("1/2", "1/5", "1/3"),
                "blockers_aa": ("1/2", "97/1322", "97/1322"),
                "blockers_77": ("1/2", "38/283", "38/283"),
                "opponent_zero_unmerged": ("1/2", "0", "0")}
    assert set(expected) == {row["name"] for row in native_rows}
    for row in native_rows:
        reference = exact(row["name"])
        assert tuple(reference["fold_probability"].values()) == expected[row["name"]], reference
        assert reference["native_fold_call_counts"] == row["native_fold_call_counts"], row
        assert row["opponent_contexts"] == 2 * reference["legal_villain_deals"]
        row["exact_reference"] = reference
    # Equal prior mixture of two instantaneous strategies. Hero reaches the next public
    # action with probabilities 1/4 and 1. The first component folds there; second calls.
    own = F(1, 4) / (F(1, 4) + 1)
    assert own == F(1, 5)
    result = dict(version="zoom8-merged-average-audit-v1", native_trainer_sha256=source_hash,
                  injected_fixture_sha256=fixture_hash, new_holdem_iterations=0, draws_per_context=1,
                  cases=native_rows, exact_own_action_history_example={"posterior_component0":str(own),
                        "probability_fold_if_mixing_rows_independently":"1/2"})
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({r["name"]: r["exact_reference"]["fold_probability"] for r in native_rows}))


if __name__ == "__main__":
    main()
