"""Read-only PLBP4 arena audit. Encode existing i32 values exactly and decode every word."""
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np

ROOT = Path("E:/eightzoom/outputs")
BLOCK = 64
OFFSET_BYTES = 8


def encode(values):
    n = len(values)
    lo, hi = values.min(), values.max()
    if lo == hi == 0:
        return b"\x00"
    if lo >= -128 and hi <= 127:
        return b"\x01" + values.astype("i1").tobytes()
    fits = (values >= -32768) & (values <= 32767)
    if fits.all():
        return b"\x02" + values.astype("<i2").tobytes()
    masks = np.packbits(fits, bitorder="little").tobytes()
    if len(masks) + 2 * fits.sum() + 4 * (n - fits.sum()) < 4 * n:
        return (b"\x03" + masks + values[fits].astype("<i2").tobytes()
                + values[~fits].tobytes())
    return b"\x04" + values.tobytes()


def decode(block, n):
    tag = block[0]
    if tag == 0:
        return np.zeros(n, dtype="<i4").tobytes()
    if tag in (1, 2, 4):
        return np.frombuffer(block, dtype={1:"i1",2:"<i2",4:"<i4"}[tag], offset=1).astype("<i4").tobytes()
    assert tag == 3
    p = 1 + (n + 7) // 8
    bits = np.unpackbits(np.frombuffer(block[1:p], dtype="u1"), bitorder="little")[:n].astype(bool)
    end = p + int(bits.sum()) * 2
    out = np.empty(n, dtype="<i4")
    out[bits] = np.frombuffer(block[p:end], dtype="<i2")
    out[~bits] = np.frombuffer(block[end:], dtype="<i4")
    return out.tobytes()


def measure(file):
    with file.open("rb") as stream:
        magic, rows, n = struct.unpack("<8sQQ", stream.read(24))
    assert magic == b"PLBP4\0\0\0" and file.stat().st_size == 24 + rows * 18 + n * 4
    with file.open("rb") as stream:
        base = hashlib.file_digest(stream, "sha256").hexdigest()
    assert base == json.loads(file.with_name("complete.json").read_bytes())["checkpoint_sha256"]
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    z = zlib.compressobj(level=1)
    zbytes = 0
    packed = 0
    tags = np.zeros(5, dtype=np.int64)
    fits16 = zeros = 0
    with file.open("rb") as stream:
        stream.seek(24 + rows * 18)
        while raw := stream.read(1 << 20):
            h1.update(raw)
            c = z.compress(raw)
            zbytes += len(c)
            data = np.frombuffer(raw, dtype="<i4")
            fits16 += int(((data >= -32768) & (data <= 32767)).sum())
            zeros += int((data == 0).sum())
            for i in range(0, len(data), BLOCK):
                values = data[i:i+BLOCK]
                buf = encode(values)
                tags[buf[0]] += 1
                packed += len(buf)
                recovered = decode(buf, len(values))
                if recovered != values.tobytes():
                    raise AssertionError(f"roundtrip failed, {file}, block {i}")
                h2.update(recovered)
    zbytes += len(z.flush())
    d = int(tags.sum()) * OFFSET_BYTES
    assert h1.digest() == h2.digest()
    return dict(source=str(file), checkpoint_sha256=base, rows=rows, i32_cells=n,
                arena_uncompressed_bytes=n*4, tags_zero_i8_i16_mixed_i32=tags.tolist(),
                in_signed16=fits16, zeros=zeros, mixed_payload_with_tags=packed,
                random_access_directory_bytes=d, packed_with_directory_bytes=packed+d,
                mixed_saving_inc_directory=1 - (packed+d)/(n*4),
                zlib_level1_stream_bytes=zbytes, original_arena_sha256=h1.hexdigest(),
                decoded_arena_sha256=h2.hexdigest())


if __name__ == "__main__":
    files = [ROOT/f"v6-150m-to-300m-local-validation/jobs/seed-{s}/checkpoint-300000000/blueprint.bin"
             for s in (11,22,33)] + [ROOT/"v7-full-history-engineering-v1/zero-iteration/checkpoint-800/blueprint.bin"]
    results = []
    for f in files:
        item = measure(f)
        results.append(item)
        print(f, item["i32_cells"], item["mixed_saving_inc_directory"], flush=True)
    out = {"scope":"Offline i32 payload only. Index, online concurrency, reallocation and auxiliary snapshots excluded. Fourth file is a controlled two-row zero-training fixture.",
           "block_cells":BLOCK, "directory_bytes_per_block":OFFSET_BYTES, "results":results}
    Path(__file__).with_name("measurements.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
