"""Compare compact/legacy training-table storage, using only controlled updates.

Pass --case NAME=PATH for each immutable PLBP4 or PLBP5 checkpoint. No new poker deals are generated.
Each backend/phase runs in a fresh process; independent decoding runs in Python.
"""
import argparse
import array
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROWS = 4096
WORKERS = 20
STRIDE = 37
HISTORY = 0x657A763774657374
MASK = (1 << 64) - 1
ROW = struct.Struct("<QQBB")
V4, V5 = b"PLBP4\0\0\0", b"PLBP5\0\0\0"
ADDRESS = (1 << 46) - 1


def stored_identity(i):
    history_index, bucket = divmod(i, 200)
    z = (HISTORY + history_index) ^ (((bucket + 1) * 0x9E3779B97F4A7C15) & MASK)
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    z ^= z >> 31
    return z | 1, 1 + 2 * bucket + (z & 1)


def read_table(path):
    """Canonicalize by arena offset, discarding index probe order but retaining key and shape."""
    assert sys.byteorder == "little" and array.array("i").itemsize == 4
    with path.open("rb") as f:
        magic, rows, cells = struct.unpack("<8sQQ", f.read(24))
        if magic not in (V4, V5) or path.stat().st_size != 24 + rows*ROW.size + 4*cells:
            raise ValueError("blueprint size or magic mismatch")
        keys = array.array("Q", [0]) * cells
        tags = array.array("H", [0]) * cells
        shapes = bytearray(cells)
        left = rows
        while left:
            count = min(65536, left)
            for key, descriptor, actions, avg in ROW.iter_unpack(f.read(count * ROW.size)):
                tag = descriptor >> 46
                offset = descriptor & ADDRESS
                if tag > 510 or (magic == V4 and tag):
                    raise ValueError("invalid identity tag for blueprint version")
                if not key & 1 or offset >= cells or keys[offset] or not 1 <= actions <= 8 or avg > 1:
                    raise ValueError("invalid or duplicate blueprint offset")
                tags[offset] = tag
                keys[offset] = key
                shapes[offset] = actions | avg << 7
            left -= count
        values = array.array("i")
        values.fromfile(f, cells)
        offset = checked = 0
        while offset < cells:
            shape = shapes[offset]
            if not shape:
                raise ValueError("gap or overlap in input offsets")
            offset += (shape & 127) * (1 + (shape >> 7))
            checked += 1
        if checked != rows or offset != cells:
            raise ValueError("overlapping offsets or arena length mismatch")
    return keys, shapes, values, tags, magic


def verify_output(path, source, phase, backend, previous_offsets=None):
    keys, shapes, expected, tags, _ = source
    original_cells = len(expected)
    got_keys, got_shapes, actual, got_tags, magic = read_table(path)
    if magic != (V5 if backend == "packed" else V4):
        raise ValueError("unexpected output version for selected backend")
    if len(actual) != original_cells + 6 * ROWS:
        raise ValueError("wrong cell count after update")
    # memoryview equality avoids copying hundreds of MB and checks every original value.
    if (memoryview(got_keys)[:original_cells] != memoryview(keys)
            or memoryview(got_shapes)[:original_cells] != memoryview(shapes)
            or memoryview(got_tags)[:original_cells] != memoryview(tags)
            or memoryview(actual)[:original_cells] != memoryview(expected)):
        raise ValueError("original key, offset, shape or expected value changed")
    steps = phase * WORKERS
    row_values = [steps, max(-310_000_000, -12_000_000 * steps),
                  min(2**31-1, 60_000_000 * steps), steps, 0, 0]
    offsets = {}
    for offset in range(original_cells, len(actual), 6):
        identity = got_keys[offset], got_tags[offset]
        if identity in offsets or got_shapes[offset] != (3 | 128) or actual[offset:offset+6].tolist() != row_values:
            raise ValueError("new keys/values failed concurrent oracle check")
        offsets[identity] = offset
    expected_ids = {stored_identity(i) for i in range(ROWS)}
    if magic == V4:
        expected_ids = {(key, 0) for key, _ in expected_ids}
    if set(offsets) != expected_ids:
        raise ValueError("unexpected key association after insert")
    if previous_offsets is not None and previous_offsets != offsets:
        raise ValueError("offset changed on resume")
    return offsets


def run_case(binary, name, original, dest):
    results = []
    source_digest = digest(original)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        # Native legacy storage has no representation for tagged PLBP5 keys.
        with original.open("rb") as f:
            backends = ("packed",) if f.read(8) == V5 else ("legacy", "packed")
        paths = dict.fromkeys(backends, original)
        offsets = {backend: None for backend in paths}
        for phase in (1, 2):
            for backend, inp in paths.copy().items():
                output = Path(tmp) / f"{backend}-{phase}.bin"
                proc = subprocess.run([binary, backend, str(phase), original, inp, output],
                                      stdout=subprocess.PIPE, text=True, check=True)
                row = json.loads(proc.stdout)
                if row["output_sha256"] != digest(output):
                    raise ValueError("checkpoint digest mismatch")
                row.update(case=name, source_sha256=source_digest)
                results.append(row)
                paths[backend] = output
            # Decode and compare outside the worker; do not include this RAM in training measurements.
            source = read_table(original)
            for i in range(0, len(source[2]), STRIDE):
                source[2][i] = min(2**31-1, source[2][i] + phase)
            for backend, output in paths.items():
                offsets[backend] = verify_output(output, source, phase, backend, offsets[backend])
            del source
    if digest(original) != source_digest:
        raise ValueError("original checkpoint changed during verification")
    return results


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        for case in args.case:
            name, path = case.split("=", 1)
            rows = run_case(args.binary.resolve(), name, Path(path).resolve(), args.output.parent)
            for row in rows:
                out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{name}: verified originals and every update for {sorted({r['backend'] for r in rows})}", flush=True)


if __name__ == "__main__":
    main()
