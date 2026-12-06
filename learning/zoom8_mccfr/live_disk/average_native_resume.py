"""Exercise both sides of a checkpoint comparison with the original native trainer."""

import array
import json
import mmap
from pathlib import Path
import struct
import sys


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_bytes())


def _checkpoint(run, step):
    return run / f"checkpoint-{step}"


def _training_marker(run, step):
    marker = _json(_checkpoint(run, step) / "complete.json")
    _require(marker["iteration"] == step and marker["seed"] == 11
             and marker["runtime_threads"] == 20 and marker["rules"] == "zoom8-mixed-depth-v7",
             f"wrong checkpoint identity in {run} at {step}")
    return marker


def _sum_evidence(checkpoint):
    """Independently count actual accumulated action weights, excluding regrets."""
    with (checkpoint / "blueprint.bin").open("rb") as rows:
        magic, nrows, nslots = struct.unpack("<8sQQ", rows.read(24))
        values_at = 24 + 18 * nrows
        _require(magic == b"PLBP4\0\0\0", "wrong blueprint format")
        count = 0
        positive_rows = 0
        with mmap.mmap(rows.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            _require(len(mapped) == values_at + 4 * nslots, "short blueprint")
            left = nrows
            index_position = 24
            while left:
                take = min(left, 131072)
                records = mapped[index_position:index_position + 18 * take]
                index_position += 18 * take
                _require(len(records) == 18 * take, "short blueprint row block")
                for _key, offset, actions, average in struct.iter_unpack("<QQBB", records):
                    _require(1 <= actions <= 8 and average in (0,1) and offset + actions*(1+average) <= nslots,
                             "invalid indexed action shape or offset")
                    if average:
                        weights = struct.unpack_from(f"<{actions}i", mapped, values_at + 4 * (offset + actions))
                        mass = sum(weights)
                        _require(min(weights) >= 0, "negative preflop average weight")
                        count += mass
                        positive_rows += (mass > 0)
                left -= take

    with (checkpoint / "preflop-fill.bin").open("rb") as inp:
        magic, fill_rows = struct.unpack("<8sQ", inp.read(16))
        _require(magic == b"Z8FILL1\0", "wrong preflop supplemental ledger")
        fill_mass = 0
        left = fill_rows
        while left:
            n = min(left, 65536)
            data = inp.read(n * 16)
            _require(len(data) == n * 16, "short preflop supplemental ledger")
            fill_mass += sum(weight for _offset, weight in struct.iter_unpack("<QQ", data))
            left -= n
        _require(not inp.read(1), "unexpected tail in preflop supplemental ledger")

    with (checkpoint / "snapshots.sum").open("rb") as inp:
        magic, folds = struct.unpack("<8sQ", inp.read(16))
        _require(magic == b"PLSA1\0\0\0" and 0 < folds <= 257, "invalid snapshot history")
        sizes = struct.unpack(f"<{folds}Q", inp.read(8 * folds))
        slots, = struct.unpack("<Q", inp.read(8))
        _require(sizes[-1] == slots and slots <= nslots and list(sizes) == sorted(sizes),
                 "invalid snapshot coverage")
        postflop_mass = 0
        left = slots
        while left:
            take = min(left, 524288)
            data = inp.read(2 * take)
            _require(len(data) == 2 * take, "short snapshot weights")
            values = array.array("H")
            values.frombytes(data)
            if sys.byteorder != "little":
                values.byteswap()
            postflop_mass += sum(values)
            left -= take
        _require(not inp.read(1), "unexpected tail in snapshot file")
    return dict(preflop_primary_weight=count, preflop_primary_nonempty_rows=positive_rows,
                preflop_supplemental_actions=fill_rows, preflop_supplemental_weight=fill_mass,
                postflop_snapshot_count=folds, postflop_snapshot_slots=slots,
                postflop_accumulated_weight=postflop_mass)


def prove_trajectory(native_exe, compare_exe, old_run, restored_run, lab, launch):
    """launch(label, argv) runs synchronously and must raise on any nonzero exit."""
    runs = {"old": Path(old_run).resolve(strict=True), "restored": Path(restored_run).resolve(strict=True)}
    lab = Path(lab).resolve(strict=True)
    _require(runs["old"] != runs["restored"] and all(p.is_relative_to(lab) and p != lab for p in runs.values()),
             "expected two separate disposable runs under the audit directory")
    target_report = lab / "trajectory-proof.json"
    _require(not target_report.exists(), "trajectory report already exists")
    native_exe, compare_exe = (str(Path(p).resolve(strict=True)) for p in (native_exe, compare_exe))

    def compare(step):
        launch(f"trajectory-equality-{step}", [compare_exe, "average-archive-compare",
               str(_checkpoint(runs["old"], step)), str(_checkpoint(runs["restored"], step))])

    def step_both(previous, step):
        result = {}
        for arm, run in runs.items():
            _require(not _checkpoint(run, step).exists(), "refusing to overwrite a trajectory checkpoint")
            launch(f"trajectory-{arm}-{step}", [native_exe, "train-v7-disk", str(run), str(step)])
            m = _training_marker(run, step)
            _require(m["stage_iterations"] == step - previous and m["stage_nodes"] > 0
                     and not m["full"] and m["collisions"] == 0 and sum(m["regret_update_calls_by_street"]) > 0,
                     f"incomplete native training at {arm}/{step}")
            result[arm] = {k: m[k] for k in ("stage_iterations", "stage_nodes", "infosets", "slots",
                           "average_trigger_calls", "base_average_trigger_calls", "snapshot_count",
                           "last_snapshot_iteration", "snapshot_sha256", "regret_update_calls_by_street")}
        return result

    for run in runs.values():
        latest = max(int(p.parent.name.split("-")[1]) for p in run.glob("checkpoint-*/complete.json"))
        _require(latest == 19999, "expected clean trajectory root at 19,999")
        _training_marker(run, 19999)
    compare(19999)
    baseline = _sum_evidence(_checkpoint(runs["old"], 19999))
    fold = step_both(19999, 20000)
    compare(20000)
    after_fold = _sum_evidence(_checkpoint(runs["old"], 20000))
    _require(after_fold["postflop_snapshot_count"] == baseline["postflop_snapshot_count"] + 1
             and after_fold["postflop_accumulated_weight"] > baseline["postflop_accumulated_weight"]
             and fold["old"]["last_snapshot_iteration"] == 20000
             and fold["old"]["base_average_trigger_calls"] == 0, "20,000 did not add real postflop weights")
    preflop = step_both(20000, 20001)
    compare(20001)
    after_preflop = _sum_evidence(_checkpoint(runs["old"], 20001))
    new_phi = after_preflop["preflop_primary_weight"] - after_fold["preflop_primary_weight"]
    new_fill = after_preflop["preflop_supplemental_weight"] - after_fold["preflop_supplemental_weight"]
    _require(preflop["old"]["base_average_trigger_calls"] == 8 and new_phi >= 0 and new_fill >= 0
             and new_phi + new_fill > 0 and fold["old"]["snapshot_sha256"] == preflop["old"]["snapshot_sha256"],
             "preflop callback did not write positive training data at 20,001")
    parallel = step_both(20001, 20257)
    report = dict(seed=11, threads=20, matched_full_training_state_and_average_export_at=[19999, 20000, 20001],
                  weights_at_19999=baseline, weights_at_20000=after_fold, weights_at_20001=after_preflop,
                  added_postflop_weight=after_fold["postflop_accumulated_weight"]-baseline["postflop_accumulated_weight"],
                  added_preflop_primary_weight=new_phi, added_preflop_supplemental_weight=new_fill,
                  fold_transition=fold, preflop_transition=preflop, parallel_liveness_256=parallel,
                  parallel_liveness_exact_equality_tested=False,
                  scope="Singleton transitions isolate identical updates in the native 20-worker configuration. "
                        "Concurrent native 256-iteration batches are checked for completion in each arm.")
    with target_report.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    return report
