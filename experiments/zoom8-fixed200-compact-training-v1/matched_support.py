"""Compare frozen old/new policy support on the identical audited old hand paths."""
import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("export_index", HERE.parent / "zoom8-mixed-pilot-v2/inspect_exports.py")
index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(index)
ref = index.reference
GEN = HERE.parent / "generated"
JUDGE = GEN / "zoom8-fixed200-compact-validation-v1"
STREETS = ("preflop", "flop", "turn", "river")
SOURCES = ("supported", "empty", "missing")


def read(path):
    return json.loads(path.read_bytes())


def probes(raw, model):
    witnesses = []
    receipt = read(Path(str(raw) + ".receipt.json"))
    assert index.sha(raw) == receipt["raw_sha256"]
    with raw.open("rb") as f:
        header = json.loads(next(f))
        family = header["family"]
        source_spec = read(JUDGE / "specs" / (header["arm"] + ".json"))
        assert header["model_sha256"] == source_spec["model_sha256"]
        assert source_spec["bucket_hashes"] == model["bucket_hashes"]
        assert header["stage"] == 1000000 and header["game"]["stacks"] == [40000] * 8
        assert header["protocol_sha256"] == model["protocol_sha256"] and header["sizing"] == model["sizing"]
        assert header["training_seed"] == model["training_seed"]
        for cluster in range(16):
            for field in range(3):
                row = json.loads(next(f))
                assert (row["cluster"], row["field"]) == (cluster, field) and len(row["audit"]) == 8
                assert tuple(row["deck"]) == ref.deck(header["deck_seed"], cluster)
                counts = [[0, 0, 0] for _ in STREETS]
                for hero, trace in enumerate(row["audit"]):
                    state = ref.state_ref.State(row["deck"], 7, header["game"]["stacks"])
                    steps = {w["step"]: w for w in trace["hero"]}
                    history = ref.public.ROOT_HISTORY
                    for step, action in enumerate(trace["path"]):
                        assert not state.terminal
                        menu = ref.menu(state, header["sizing"])
                        assert 0 <= action < len(menu)
                        if state.actor == hero:
                            w = steps.pop(step)
                            assert w["raw"] == action
                            bucket = w["bucket"]
                            if state.street == 0:
                                assert bucket == ref.public.deal_classes(header["deck_seed"], cluster)[hero][2]
                            else:
                                assert 0 <= bucket < 200
                            public_key = ref.coarse_key(state, menu, header["sizing"])
                            assert w["key"] == (history if family == "old" else public_key)
                            if "probs" in w:
                                assert family == "old" and state.street == 0
                                assert len(w["probs"]) == len(menu) and abs(sum(w["probs"]) - 1) < 1e-5
                                source = int(w["informed_weight_sum"] <= 0 or w["own_reach_sum"] <= 0)
                            else:
                                weights = w["weights"]
                                assert weights is None or (all(n >= 0 for n in weights) and len(weights) == len(menu))
                                source = 2 if weights is None else int(not any(weights))
                            assert w["source"] == source
                            counts[state.street][source] += 1
                            slot = ref.public.scramble(public_key ^ (((bucket + 1) * ref.public.GOLDEN) & ref.public.MASK)) | 1
                            witnesses.append((field, state.street, slot, len(menu), source, w.get("weights")))
                        history = ((ref.public.rotate(history, 23) ^ (action + 1)) * ref.public.GOLDEN) & ref.public.MASK
                        history ^= history >> 29
                        state.apply(menu[action])
                    assert state.terminal and not steps
                assert counts == row["support"]
    return witnesses, receipt["raw_sha256"]


def run(seed):
    spec = read(JUDGE / "specs" / f"new-1000000-{seed}.json")
    export = Path(spec["model"])
    assert spec["family"] == "new" and spec["model_sha256"] == index.sha(export)
    fixed, old_digest = probes(JUDGE / "raw" / f"old-1000000-{seed}.jsonl", spec)
    native, new_digest = probes(JUDGE / "raw" / f"new-1000000-{seed}.jsonl", spec)
    _, found = index.export_rows(export, {x[2] for x in fixed + native})
    for field, street, slot, width, source, weights in native:
        actual = found.get(slot)
        assert (None if actual is None else list(actual)) == weights, "native/export disagreement"
    cells = {}
    for field, street, slot, width, old_source, _ in fixed:
        weights = found.get(slot)
        assert weights is None or len(weights) == width, "compact key/menu shape mismatch on old state"
        new_source = 2 if weights is None else int(not any(weights))
        cell = cells.setdefault((field, street), Counter())
        cell[(old_source, new_source)] += 1
    matrix = lambda counts: [[counts[(old, new)] for new in range(3)] for old in range(3)]
    streets = {street: matrix(sum((cells.get((f, i), Counter()) for f in range(3)), Counter()))
               for i, street in enumerate(STREETS)}
    return dict(seed=seed, fixed_deal_clusters=16, old_traced_hands=384, fixed_decisions=len(fixed),
                exact_native_new_lookup_parity=len(native), width_mismatches=0,
                model_sha256=spec["model_sha256"], old_raw_sha256=old_digest, new_raw_sha256=new_digest,
                by_street=streets, by_field_and_street={str(f): {s: matrix(cells.get((f, i), Counter()))
                                                                for i, s in enumerate(STREETS)} for f in range(3)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = dict(grid="old source along rows, new source along columns", sources=SOURCES,
                  deals="same first 16 sealed deals for all three seeds; three fields and eight hero seats per deal",
                  note="New states replayed only to verify byte-identical native/export lookups. Matrices exclusively use old paths.",
                  seeds={s: run(s) for s in args.seeds})
    result["pooled"] = {st: [[sum(m["by_street"][st][i][j] for m in result["seeds"].values())
                              for j in range(3)] for i in range(3)] for st in STREETS}
    if args.output:
        if args.output.exists():
            assert read(args.output) == json.loads(json.dumps(result))
        else:
            with args.output.open("x", encoding="utf-8") as f:
                json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result["pooled"]))
