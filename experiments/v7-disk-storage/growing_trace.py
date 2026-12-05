"""Freeze a growing-table IO trace against seed 11 aggregate traffic. No poker training."""
import argparse
import hashlib
import json
import random
import struct
from array import array
from contextlib import ExitStack
from pathlib import Path

from workload import Fixture, HIGH, LOW


DEFAULT_SUMMARY = Path("E:/eightzoom/outputs/v7-capacity-seed11-local-v1/capacity/summary.json")
DEFAULT_OUT = Path("E:/eightzoom/outputs/v7-growing-disk-v1/input")
STREETS = ("preflop", "flop", "turn", "river")
WORKERS = 20
EVENT = struct.Struct("<QBBBBi")
STAT_HEADER = struct.Struct("<8s21Q")
SEED = 760237


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def apportion(weights, total):
    units = sum(weights)
    counts = [w * total // units for w in weights]
    order = sorted(range(len(weights)), key=lambda i: -(weights[i] * total % units))
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return counts


def scaled_counts(summary, visits):
    original = [summary["streets"][s] for s in STREETS]
    weights = [r[field] for r in original for field in ("new_rows", "repeat_visits")]
    quotas = apportion(weights, visits)
    streets = []
    for i, raw in enumerate(original):
        new, repeats = quotas[2*i:2*i + 2]
        repeat_keys = round(new * raw["repeat_rows"] / raw["new_rows"])
        updated = round(new * raw["updated_rows"] / raw["new_rows"])
        if repeat_keys > repeats or (repeats and not repeat_keys):
            raise ValueError("Increase the trace size to represent rare repeated keys")
        streets.append(dict(new_rows=new, repeat_visits=repeats, repeat_rows=repeat_keys,
                            updated_rows=updated, seen_once=new - repeat_keys))
    return streets


def read_flags(path, marker, raw_counts):
    with path.open("rb") as stream:
        magic, iteration, first_iteration, baseline, rows, slots, *counts = STAT_HEADER.unpack(
            stream.read(STAT_HEADER.size))
        if (magic != b"V7STAT01" or first_iteration or baseline or iteration != marker["iteration"]
                or rows != marker["infosets"] or slots != marker["slots"]):
            raise ValueError("V7 sidecar does not match this zero-origin checkpoint")
        fields = ("new_rows", "repeat_visits", "repeat_rows", "updated_rows")
        if counts != [raw_counts[s][k] for s in STREETS for k in fields]:
            raise ValueError("Sidecar totals differ from archived capacity report")
        flags = bytearray()
        for start in range(0, slots, 32768):
            length = 8 * ((min(slots - start, 32768) + 31) // 32)
            tag = stream.read(1)
            if tag == b"\x01":
                data = stream.read(length)
                if len(data) != length:
                    raise ValueError("Incomplete flags page")
                flags.extend(data)
            elif tag == b"\x00":
                flags.extend(bytes(length))
            else:
                raise ValueError("Invalid flags page")
        if stream.read(1):
            raise ValueError("Extra bytes in V7 sidecar")
        return flags


def sample_rows(src, flags, goals, rng):
    # Read contiguous blocks throughout the immutable index. Select with no
    # replacement in (pre/post, repeated, changed) strata using real row flags.
    bins = [[[] for _ in range(4)] for _ in range(2)]
    sample = min(len(src), 2 * sum(r["new_rows"] for r in goals))
    blocks = max(1, sample // 1024)
    for block in range(blocks):
        lo = len(src) * block // blocks
        hi = len(src) * (block + 1) // blocks
        width = min(1024, hi-lo)
        begin = rng.randint(lo, hi-width)
        for i in range(begin, begin + width):
            _, off, n, avg = src.meta(i)
            if avg not in (0, 1) or not 1 <= n <= 8 or off + n*(1+avg) > src.cells:
                raise ValueError("Malformed source index")
            flag = flags[off // 4] >> (2 * (off % 4)) & 3
            bins[avg][flag].append(i)
    for group in bins:
        for bucket in group:
            rng.shuffle(bucket)

    keys, street_ids, widths, averages = array("Q"), bytearray(), bytearray(), bytearray()
    cells, amounts = bytearray(), array("i")
    repeated_ids = [[] for _ in STREETS]
    for street, goal in enumerate(goals):
        avg = int(street == 0)
        group = bins[avg]
        repeated, updated, new = (goal[field] for field in ("repeat_rows","updated_rows","new_rows"))
        overlap = round(repeated * len(group[3]) / (len(group[1])+len(group[3])))
        overlap = max(0, repeated+updated-new, min(repeated, updated, overlap))
        sizes = (new-repeated-updated+overlap, repeated-overlap, updated-overlap, overlap)
        for flag, count in enumerate(sizes):
            if len(group[flag]) < count:
                raise ValueError("Insufficient sample in a required real flags stratum")
            for _ in range(count):
                i = group[flag].pop()
                key, offset, n, true_avg = src.meta(i)
                if true_avg != avg or not key & 1:
                    raise ValueError("Invalid row identity")
                if flag & 1:
                    repeated_ids[street].append(len(keys))
                if flag & 2:
                    values = src.row(i)[3]
                    cell = max(range(n), key=lambda j: abs(values[j]))
                    amount = values[cell] or (1 if key & 2 else -1)
                else:
                    cell, amount = 255, 0
                keys.append(key)
                widths.append(n)
                averages.append(avg)
                street_ids.append(street)
                cells.append(cell)
                amounts.append(amount)
    return keys, street_ids, widths, averages, cells, amounts, repeated_ids


def build(out, summary_path, visits):
    if visits < 200_000:
        raise ValueError("Use at least 200,000 visits to represent rare river repeats")
    summary = json.loads(summary_path.read_text(encoding="utf8"))
    cp = Path(summary["checkpoint_path"])
    marker = json.loads((cp / "complete.json").read_text(encoding="utf8"))
    model, stats = cp / "blueprint.bin", cp / "v7-street-stats.bin"
    if marker["seed"] != 11 or marker["iteration"] != summary["iteration"]:
        raise ValueError("Wrong source checkpoint")
    source_sha = digest(model)
    stats_sha = digest(stats)
    if source_sha != marker["checkpoint_sha256"] or stats_sha != marker["street_stats_sha256"]:
        raise ValueError("Source digest differs from its published checkpoint manifest")
    goals = scaled_counts(summary, visits)
    flags = read_flags(stats, marker, summary["streets"])
    rng = random.Random(SEED)
    with Fixture(model) as src:
        keys, streets, widths, averages, cells, amounts, repeated_ids = sample_rows(src, flags, goals, rng)
    del flags
    events = list(range(len(keys)))
    for street, repeated in enumerate(repeated_ids):
        rng.shuffle(repeated)
        events.extend(repeated)
        # Unknown multiplicities: distribute 75% of excess revisits over a 2% hot subset.
        hot = repeated[:max(1,(len(repeated) + 49)//50)]
        excess = goals[street]["repeat_visits"] - len(repeated)
        events.extend(rng.choice(hot if rng.randrange(4) else repeated) for _ in range(excess))
    rng.shuffle(events)
    if len(events) != visits or len(set(keys)) != len(keys):
        raise ValueError("Invalid frozen event schedule")
    out.mkdir(parents=True, exist_ok=False)
    last = array("i", [-1]) * len(keys)
    shared = bytearray(len(keys))
    counts = [0] * WORKERS
    gaps = []
    delta_events = 0
    with ExitStack() as stack:
        streams = [stack.enter_context((out/f"worker-{w:02}.bin").open("xb")) for w in range(WORKERS)]
        for serial, row in enumerate(events):
            worker = serial % WORKERS
            delta = amounts[row]
            previous = last[row]
            if previous >= 0:
                gaps.append(serial - previous)
                if worker != previous % WORKERS:
                    shared[row] = 1
                delta = (delta > 0) - (delta < 0)
            delta_events += int(delta != 0)
            streams[worker].write(EVENT.pack(keys[row],widths[row],averages[row],streets[row],cells[row],delta))
            last[row] = serial
            counts[worker] += 1
    gaps.sort()
    manifest = dict(schema="seed11-growing-row-io-1", visits=visits, distinct=len(keys), workers=WORKERS,
                    counts=counts, seed=SEED, source=str(cp), checkpoint_sha256=source_sha,
                    street_stats_sha256=stats_sha, delta_events=delta_events,
                    source_street_counts=summary["streets"], street_counts=dict(zip(STREETS,goals)),
                    cross_worker_distinct_keys=sum(shared),
                    generated_serial_revisit_gap={str(p):gaps[int((len(gaps)-1)*p)] for p in (.1,.5,.9,.99)},
                    worker_sha256=[digest(out/f"worker-{w:02}.bin") for w in range(WORKERS)],
                    limits=["Actual checkpoint keys, action counts, preflop flag and repeated/updated flags.",
                            "Postflop street of a hashed row is not stored; assigned to match per-street totals.",
                            "One million scaled visits by default. Chronology, frequency per repeated key, "
                            "counter update timing and worker ownership reconstructed; no hand history or training.",
                            "Start all counters at zero. For flagged changed rows first mutation uses the "
                            "largest absolute trained regret (nonzero substitute for final zero); additional "
                            "visits move that same cell by one in the same direction. Other cells stay zero.",
                            "Generated serial gaps assume round-robin worker execution; OS interleaving varies."])
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(json.dumps({k:manifest[k] for k in ("visits","distinct","delta_events","street_counts","cross_worker_distinct_keys")}))


class Trace:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root/"manifest.json").read_text(encoding="utf8"))
        self.visits, self.distinct, self.workers, self.counts = (
            self.manifest[k] for k in ("visits","distinct","workers","counts"))
        if (self.manifest["schema"] != "seed11-growing-row-io-1" or self.workers != WORKERS
                or len(self.counts) != WORKERS or sum(self.counts) != self.visits):
            raise ValueError("Invalid growing trace manifest")
        for w, count in enumerate(self.counts):
            if self.path(w).stat().st_size != count * EVENT.size:
                raise ValueError(f"Wrong worker trace size {w}")

    def path(self, worker):
        return self.root / f"worker-{worker:02}.bin"

    def events(self, worker):
        with self.path(worker).open("rb") as stream:
            while block := stream.read(EVENT.size*8192):
                yield from EVENT.iter_unpack(block)

    def partition(self, worker):
        for key,n,avg,_,cell,delta in self.events(worker):
            yield key, n, bool(avg), None if cell == 255 else cell, delta

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def verify(root, rows):
    """Independent reduction from frozen operands with saturating signed i32 arithmetic."""
    trace = Trace(root)
    seen = {}
    by_street = [dict(new_rows=0, repeat_visits=0, repeat_rows=0, updated_rows=0, seen_once=0) for _ in STREETS]
    for w in range(trace.workers):
        if digest(trace.path(w)) != trace.manifest["worker_sha256"][w]:
            raise ValueError(f"Changed worker stream {w}")
        for key,n,avg,street,cell,delta in trace.events(w):
            if (avg != (street == 0) or not 1 <= n <= 8 or
                    ((cell == 255) != (delta == 0)) or (delta and not cell < n)):
                raise ValueError("Malformed event")
            tally = by_street[street]
            if key not in seen:
                tally["new_rows"] += 1
                seen[key] = [n,avg,street,False,None]
            else:
                state = seen[key]
                if state[:3] != [n,avg,street]:
                    raise ValueError("Same key with different row layout or street")
                tally["repeat_visits"] += 1
                if not state[3]:
                    tally["repeat_rows"] += 1
                    state[3] = True
            if delta:
                state = seen[key]
                if state[4] is None:
                    tally["updated_rows"] += 1
                    state[4] = [0] * (n * (1+avg))
                values = state[4]
                if delta * values[cell] < 0:
                    raise ValueError("Opposite saturating changes cannot be reordered")
                values[cell] = max(LOW, min(HIGH, values[cell]+delta))
    for tally in by_street:
        tally["seen_once"] = tally["new_rows"] - tally["repeat_rows"]
    if dict(zip(STREETS,by_street)) != trace.manifest["street_counts"] or len(seen) != trace.distinct:
        raise ValueError("Source schedule differs from seed11 street composition")
    row_count = cell_count = nonzero = 0
    for key, n, avg, values in rows:
        n0, avg0, _, _, expected = seen.pop(key)
        width = n0 * (1+avg0)
        if n != n0 or avg != avg0 or tuple(values) != (tuple(expected) if expected is not None else (0,)*width):
            raise ValueError(f"Restored row differs: {key}")
        row_count += 1
        cell_count += width
        nonzero += sum(bool(v) for v in values)
    if seen or row_count != trace.distinct:
        raise ValueError("Missing restored keys")
    return dict(verified_rows=row_count, verified_cells=cell_count, nonzero_cells=nonzero,
                verified_visits=trace.visits, street_counts=dict(zip(STREETS,by_street)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    cli.add_argument("--source-summary", type=Path, default=DEFAULT_SUMMARY)
    cli.add_argument("--visits", type=int, default=1_000_000)
    args = cli.parse_args()
    build(args.out, args.source_summary, args.visits)
