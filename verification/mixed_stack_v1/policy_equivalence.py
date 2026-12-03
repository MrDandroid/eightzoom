"""Independent PLBP4/PLSA1 reader for a bounded pilot checkpoint and its two exports.

The index is small enough in this pilot to sort it in RAM. Compare raw file SHA
for transport identity, canonical SHA for index-order independence, exact keyed
weights for policy identity, and terminal arena holes for unnoticed corruption.
"""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path


HEADER = struct.Struct("<8sQQ")
ROW = struct.Struct("<QQBB")
FLOAT = struct.Struct("<f")


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Policy:
    def __init__(self, data):
        if len(data) < HEADER.size:
            raise ValueError("truncated PLBP4 header")
        magic, count, self.used = HEADER.unpack_from(data)
        arena_start = HEADER.size + count * ROW.size
        if magic != b"PLBP4\0\0\0" or arena_start + 4 * self.used != len(data):
            raise ValueError("invalid PLBP4 header or length")
        view = memoryview(data)
        self.sha = digest(view)
        self.arena = view[arena_start:]
        self.order = []
        self.by_key = {}
        for key, off, actions, phi in ROW.iter_unpack(view[HEADER.size:arena_start]):
            if not key or key in self.by_key:
                raise ValueError("empty or duplicate table key")
            end = off + actions * (1 + phi)
            if not 1 <= actions <= 32 or phi not in (0, 1) or end > self.used:
                raise ValueError("row shape or arena offset invalid")
            self.order.append(key)
            self.by_key[key] = (off, actions, phi)
        self.gaps = []
        cursor = 0
        for off, n, phi in sorted(self.by_key.values()):
            if off < cursor:
                raise ValueError("overlapping arena slots")
            if off > cursor:
                self.gaps.append((cursor, off))
            cursor = off + n * (1 + phi)
        if cursor < self.used:
            self.gaps.append((cursor, self.used))
        canonical = hashlib.sha256(view[:HEADER.size])
        for key in sorted(self.by_key):
            canonical.update(ROW.pack(key, *self.by_key[key]))
        canonical.update(self.arena)
        self.canonical = canonical.hexdigest()

    def slots(self, off, count):
        return struct.unpack_from(f"<{count}i", self.arena, 4 * off)


class Snapshot:
    def __init__(self, data):
        if len(data) < 24 or data[:8] != b"PLSA1\0\0\0":
            raise ValueError("invalid PLSA1 header")
        k, = struct.unpack_from("<Q", data, 8)
        if k > (len(data) - 24) // 8:
            raise ValueError("invalid snapshot count")
        self.used = struct.unpack_from(f"<{k}Q", data, 16)
        self.size, = struct.unpack_from("<Q", data, 16 + 8 * k)
        start = 24 + 8 * k
        if (start + 2 * self.size != len(data)
                or self.size != (self.used[-1] if k else 0)
                or any(a > b for a, b in zip(self.used, self.used[1:]))):
            raise ValueError("invalid snapshot payload or coverage")
        self.arena = memoryview(data)[start:]
        self.sha = digest(data)

    def counts(self, off, n):
        valid = min(n, max(0, self.size - off))
        prefix = struct.unpack_from(f"<{valid}H", self.arena, 2 * off) if valid else ()
        return prefix + (0,) * (n - valid)


def same_gaps(a, b):
    return a.gaps == b.gaps and all(
        a.arena[lo * 4:hi * 4] == b.arena[lo * 4:hi * 4] for lo, hi in a.gaps
    )


def normalized_equal(left, right):
    # Regret matching normalizes positive weights, and returns uniform on zero mass.
    a, b = [max(0, x) for x in left], [max(0, x) for x in right]
    if not any(a):
        a = [1] * len(a)
    if not any(b):
        b = [1] * len(b)
    total_a, total_b = sum(a), sum(b)
    return all(x * total_b == y * total_a for x, y in zip(a, b))


def compare(a, b):
    keys_a, keys_b = a.by_key.keys(), b.by_key.keys()
    shape_diff = off_diff = weights_diff = phi_diff = prob_diff = compared = 0
    for key in keys_a & keys_b:
        off_a, na, pa = a.by_key[key]
        off_b, nb, pb = b.by_key[key]
        off_diff += off_a != off_b
        if (na, pa) != (nb, pb):
            shape_diff += 1
            continue
        compared += 1
        wa, wb = a.slots(off_a, na), b.slots(off_b, nb)
        if wa != wb:
            weights_diff += 1
            prob_diff += not normalized_equal(wa, wb)
        if pa:
            phi_diff += a.slots(off_a + na, na) != b.slots(off_b + nb, nb)
    gaps_ok = same_gaps(a, b)
    exact = (keys_a == keys_b and not (off_diff or shape_diff or weights_diff or phi_diff)
             and gaps_ok and a.used == b.used)
    return {
        "equivalent": exact,
        "raw_sha256": [a.sha, b.sha], "canonical_sha256": [a.canonical, b.canonical],
        "arena_sha256": [digest(a.arena), digest(b.arena)],
        "serialized_key_counts": [len(keys_a), len(keys_b)],
        "missing_keys": [len(keys_a - keys_b), len(keys_b - keys_a)],
        "changed_index_positions": sum(x != y for x, y in zip(a.order, b.order))
        + abs(len(a.order) - len(b.order)),
        "compared_rows": compared, "shape_mismatch_rows": shape_diff, "offset_mismatch_rows": off_diff,
        "weight_mismatch_rows": weights_diff, "probability_mismatch_rows": prob_diff,
        "phi_mismatch_rows": phi_diff, "arena_slots": [a.used, b.used],
        "unindexed_slots": [sum(hi - lo for lo, hi in p.gaps) for p in (a, b)],
        "unindexed_payload_equal": gaps_ok,
    }


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def verify_average(src, snapshot, out):
    if snapshot.size > src.used:
        raise ValueError("snapshot exceeds training arena")
    if src.by_key != out.by_key:
        raise ValueError("exported row metadata differs from training source")
    bad = bad_phi = pre = post = empty = actions = 0
    for key, (off, n, phi) in src.by_key.items():
        weights = src.slots(off + n, n) if phi else snapshot.counts(off, n)
        if any(w < 0 for w in weights):
            raise ValueError(f"negative average count at key {key}")
        total = sum(weights)
        if total:
            pre += bool(phi)
            post += not phi
            den = f32(total)
            expected = tuple(math.floor(f32(f32(f32(w) / den) * 1_000_000) + 0.5) for w in weights)
        else:
            empty += 1
            expected = (0,) * n
        bad += expected != out.slots(off, n)
        bad_phi += bool(phi and any(out.slots(off + n, n)))
        actions += n
    gaps_ok = same_gaps(src, out)
    return {
        "accepted": not (bad or bad_phi) and gaps_ok, "source_rows": len(src.order),
        "action_weights_compared": actions, "phi_nonempty": pre, "snapshot_nonempty": post,
        "empty": empty, "average_mismatch_rows": bad, "nonzero_export_phi_rows": bad_phi,
        "unindexed_payload_equal_to_input": gaps_ok,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct", type=Path)
    parser.add_argument("restored", type=Path)
    parser.add_argument("--sources", type=Path, nargs=2, metavar=("DIRECT_CHECKPOINT", "RESTORED_CHECKPOINT"))
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    direct, restored = (Policy(p.read_bytes()) for p in (args.direct, args.restored))
    report = {"schema": "mixed-plbp4-equivalence-v1", "exports": compare(direct, restored)}
    accepted = report["exports"]["equivalent"]
    if args.sources:
        a, b = args.sources
        raw_a, raw_b = ((p / "blueprint.bin").read_bytes() for p in (a, b))
        sums_a, sums_b = ((p / "snapshots.sum").read_bytes() for p in (a, b))
        report["inputs"] = {
            "blueprint_sha256": [digest(raw_a), digest(raw_b)], "blueprint_bytes_equal": raw_a == raw_b,
            "snapshot_sha256": [digest(sums_a), digest(sums_b)], "snapshot_bytes_equal": sums_a == sums_b,
        }
        src = Policy(raw_a)
        snap = Snapshot(sums_a)
        report["sources_to_exports"] = [
            verify_average(src, snap, direct),
            verify_average(src if raw_a == raw_b else Policy(raw_b),
                           snap if sums_a == sums_b else Snapshot(sums_b), restored),
        ]
        accepted &= (raw_a == raw_b and sums_a == sums_b
                     and all(v["accepted"] for v in report["sources_to_exports"]))
    report["accepted"] = accepted
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.result:
        with args.result.open("x", encoding="utf-8") as f:
            f.write(rendered + "\n")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
