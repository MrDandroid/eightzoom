"""Independently check PLBP4 A/B raw and exported rows and floating-point quantization."""
import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np


ENTRY = np.dtype([("key", "<u8"), ("offset", "<u8"), ("n", "u1"), ("pre", "u1")])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Table:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as stream:
            magic, rows, slots = struct.unpack("<8sQQ", stream.read(24))
        assert magic == b"PLBP4\0\0\0", str(path)
        start = 24 + rows * ENTRY.itemsize
        assert path.stat().st_size == start + slots * 4, str(path)
        wire = np.memmap(path, dtype=ENTRY, mode="r", shape=(rows,), offset=24)
        self.rows = wire[np.argsort(wire["offset"])]
        assert np.all(self.rows["n"] > 0) and np.all(self.rows["pre"] <= 1)
        starts = self.rows["offset"]
        ends = starts + self.rows["n"].astype(np.uint64) * (1 + self.rows["pre"])
        assert np.all(ends[:-1] <= starts[1:]) and ends[-1] <= slots
        self.arena = np.memmap(path, dtype="<i4", mode="r", shape=(slots,), offset=start)


def metadata(table, suffix):
    if suffix == "raw":
        path = table.path.with_name("complete.json")
        key = "checkpoint_sha256"
    else:
        path = Path(str(table.path) + ".export.json")
        key = "policy_sha256"
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    sha = digest(table.path)
    assert manifest[key] == sha, path
    assert manifest["rules"] == "zoom8-mixed-depth-v5" and manifest["mixed_depth"]["rake_cap_bb"] == 10, path
    return manifest, sha


def weights(phi):
    denom = np.maximum(1, phi.sum(axis=1)).astype(np.float32)[:, None]
    p = np.divide(phi.astype(np.float32), denom)
    scaled = p * np.float32(1_000_000)
    return np.floor(scaled.astype(np.float64) + 0.5).astype(np.int32)


def infoset_key(history, bucket):
    mask = (1 << 64) - 1
    z = history ^ (((bucket + 1) * 0x9e3779b97f4a7c15) & mask)
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
    return (z ^ (z >> 31)) | 1


def fixed_probes(path, a, b, ledger):
    keys = a.rows["key"]
    order = np.argsort(keys)
    sorted_keys = keys[order]
    with path.open(encoding="utf-8") as f:
        probes = [r for r in map(json.loads, f) if r["raises"] >= 2]
    fields = sorted({r["field"] for r in probes}) + ["all"]
    groups = {name: {} for name in fields}

    def record(field, group, key):
        item = groups[field].setdefault(group, [0, set()])
        item[0] += 1
        item[1].add(key)

    for row in probes:
        key = infoset_key(row["history"], row["bucket"])
        i = sorted_keys.searchsorted(np.uint64(key))
        found = i < len(keys) and int(sorted_keys[i]) == key
        a_has = b_has = False
        if found:
            node = a.rows[order[i]]
            n, ptr = int(node["n"]), int(node["offset"])
            assert int(node["pre"]) == 1 and n == row["n_actions"]
            a_has = np.any(a.arena[ptr + n:ptr + 2*n])
            b_has = np.any(b.arena[ptr + n:ptr + 2*n])
        category = []
        if not a_has and b_has:
            sub = ledger[ledger[:, 0].searchsorted(ptr):ledger[:, 0].searchsorted(ptr+n)]
            assert len(sub) and int(sub[:, 1].sum()) == int(b.arena[ptr+n:ptr+2*n].sum())
            used_evidence = bool(sub[:, 2].any())
            category += ["a_random_b_recorded", "recovered_positive_at_recording" if used_evidence else "recovered_only_no_positive_at_recording"]
            if row["source"] in ("missing", "empty"):
                category += ["also_random_in_original_v5", "also_original_and_positive" if used_evidence else "also_original_only_no_positive"]
        for field in (row["field"], "all"):
            record(field, "all_2plus", key)
            if not a_has:
                record(field, "a_random", key)
            if not b_has:
                record(field, "b_random", key)
            if row["source"] in ("missing", "empty"):
                record(field, "original_v5_random", key)
            for tag in category:
                record(field, tag, key)
    expected = ["all_2plus", "a_random", "b_random", "a_random_b_recorded", "recovered_positive_at_recording",
                "recovered_only_no_positive_at_recording", "original_v5_random", "also_random_in_original_v5",
                "also_original_and_positive", "also_original_only_no_positive"]
    return {field: {tag: {"decisions": values.get(tag, [0, set()])[0],
                          "distinct_keys": len(values.get(tag, [0, set()])[1])} for tag in expected}
            for field, values in groups.items()}


def verify(raw_a, raw_b, policy_a, policy_b, output, extra=None, probes=None):
    a, b, pa, pb = tables = [Table(path) for path in (raw_a, raw_b, policy_a, policy_b)]
    (ma, sha_a), (mb, sha_b), (mpa, sha_pa), (mpb, sha_pb) = [
        metadata(t, "raw" if i < 2 else "policy") for i, t in enumerate(tables)]
    assert ma["config_sha256"] == mb["config_sha256"] == mpa["config_sha256"] == mpb["config_sha256"]
    assert ma["iteration"] == mb["iteration"] == mpa["iteration"] == mpb["iteration"]
    assert mpa["checkpoint_sha256"] == sha_a and mpb["checkpoint_sha256"] == sha_b
    for raw, m in ((raw_a, ma), (raw_b, mb)):
        snapshot = raw.with_name("snapshots.sum")
        if snapshot.exists():
            assert digest(snapshot) == m["snapshot_sha256"]
    assert ma["snapshot_sha256"] == mb["snapshot_sha256"] == mpa["snapshot_sha256"] == mpb["snapshot_sha256"]
    for table in tables[1:]:
        assert np.array_equal(a.rows, table.rows), "key, offset or legal menu mismatch"
    ledger = None
    if extra is not None:
        with extra.open("rb") as stream:
            assert stream.read(8) == b"V5PLX01\0" and (extra.stat().st_size - 8) % 24 == 0
            ledger = np.fromfile(stream, dtype="<u8").reshape(-1, 3)
        assert len(ledger) and np.all(ledger[:-1, 0] < ledger[1:, 0])
        assert np.all(ledger[:, 1] > 0) and np.all(ledger[:, 2] <= ledger[:, 1])
    counts = Counter()
    max_phi = [0, 0]
    for pre in (0, 1):
        chosen = a.rows[a.rows["pre"] == pre]
        for raw_n in np.unique(chosen["n"]):
            n = int(raw_n)
            offsets = chosen["offset"][chosen["n"] == n].astype(np.int64)
            for i in range(0, len(offsets), 32768):
                index = offsets[i:i+32768, None] + np.arange(n)[None, :]
                old, new = a.arena[index], b.arena[index]
                assert np.array_equal(old, new), "regret weights differ"
                counts["identical_regret_cells"] += old.size
                if not pre:
                    assert np.array_equal(pa.arena[index], pb.arena[index]), "postflop export differs"
                    counts["identical_postflop_export_cells"] += index.size
                    continue
                pold, pnew = pa.arena[index], pb.arena[index]
                assert not np.any(pa.arena[index + n]) and not np.any(pb.arena[index + n]), "published residual phi"
                fa = a.arena[index + n]
                fb = b.arena[index + n]
                assert np.all(fa >= 0) and np.all(fb >= fa), "counter overflow or loss in the paired all-action method"
                assert np.array_equal(weights(fa), pold) and np.array_equal(weights(fb), pnew), "preflop probability reconstruction failed"
                ta, tb = fa.sum(axis=1), fb.sum(axis=1)
                newly = (ta == 0) & (tb > 0)
                positive = (old > 0).any(axis=1)
                if ledger is not None:
                    loc = np.minimum(np.searchsorted(ledger[:, 0], index), len(ledger) - 1)
                    found = ledger[loc, 0] == index
                    extra_counts = np.where(found, ledger[loc, 1], 0)
                    extra_positive = np.where(found, ledger[loc, 2], 0)
                    assert np.array_equal(extra_counts, fb.astype(np.int64) - fa), "extra ledger differs from exported checkpoint counts"
                    counts["ledger_action_cells_verified"] += int(found.sum())
                    counts["newly_supported_rows_with_any_positive_regret_at_sampling"] += int(
                        (newly & (extra_positive > 0).any(axis=1)).sum())
                    counts["newly_supported_rows_with_only_no_positive_regret_at_sampling"] += int(
                        (newly & (extra_positive == 0).all(axis=1)).sum())
                    counts["extra_actions_from_positive_regret_at_sampling"] += int(extra_positive.sum())
                counts["preflop_rows"] += len(ta)
                counts["independent_export_cells_checked_per_arm"] += fa.size
                counts["a_average_nonempty"] += int((ta > 0).sum())
                counts["b_average_nonempty"] += int((tb > 0).sum())
                counts["b_newly_covered"] += int(newly.sum())
                counts["of_newly_covered_final_positive_regret"] += int((newly & positive).sum())
                counts["of_newly_covered_final_all_regrets_zero"] += int((newly & (old == 0).all(axis=1)).sum())
                counts["of_newly_covered_nonuniform_empirical"] += int((newly & (pnew.max(axis=1) != pnew.min(axis=1))).sum())
                counts["rows_exported_distribution_changed"] += int((pold != pnew).any(axis=1).sum())
                counts["a_total_average_actions"] += int(ta.sum())
                counts["b_total_average_actions"] += int(tb.sum())
                max_phi = [max(max_phi[0], int(fa.max())), max(max_phi[1], int(fb.max()))]
    if ledger is not None:
        assert counts["ledger_action_cells_verified"] == len(ledger)
        assert counts["b_total_average_actions"] - counts["a_total_average_actions"] == int(ledger[:, 1].sum())
    result = {"files": [str(t.path) for t in tables], "sha256": [sha_a, sha_b, sha_pa, sha_pb],
              "extra_actions_sha256": digest(extra) if extra is not None else None,
              "iteration": ma["iteration"], "snapshot_sha256": ma["snapshot_sha256"], "all_checks_pass": True,
              "counts": counts, "max_single_cell_count_a_b": max_phi,
              "current_regret_scope": "Sign in the final shared checkpoint. This alone does not establish sign at recording time."}
    if probes is not None:
        assert ledger is not None
        result["fixed_probes_sha256"] = digest(probes)
        result["fixed_2plus_by_training_evidence"] = fixed_probes(probes, a, b, ledger)
    with output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw_a", "raw_b", "policy_a", "policy_b", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--extra", type=Path, help="binary ledger from the live paired recorder")
    parser.add_argument("--probes", type=Path, help="fixed V5 decision probes; count before/after average support and regret evidence")
    verify(**vars(parser.parse_args()))
