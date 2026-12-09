"""Independent recomputation from raw rows in producer order, no scorer import."""
import json
import sys
from pathlib import Path
import numpy as np


def verify(folder):
    report = json.loads((folder / "league.json").read_text())
    z = np.loadtxt(folder / "hands.csv", delimiter=",", skiprows=1, usecols=range(10))
    assert z.shape == (16384 * 3 * 8 * 5, 10)
    z = z.reshape(16384, 3, 8, 5, 10)
    for j, n in enumerate(z.shape[:-1]):
        shape = [1] * 4
        shape[j] = n
        assert (z[..., j] == np.arange(n).reshape(shape)).all()
    # The two arms must be identical if neither could have diverged.
    assert (z[..., 0, 4][z[..., 0, 8] == 0] == z[..., 4, 4][z[..., 0, 8] == 0]).all()
    for j in (1, 2):
        assert (z[..., 0, 4][z[..., 0, 7] == 0] == z[..., j, 4][z[..., 0, 7] == 0]).all()
    for field in [-1, 0, 1, 2]:
        block = report["overall"] if field == -1 else report["fields"][str(field)]
        y = z[..., 4] if field == -1 else z[:, field, ..., 4]
        # Exact integer ticks. Explicit sort and fractional last hand.
        y = np.rint(y.reshape(16384, -1, 5) * 200).astype(np.int64)
        for j in range(5):
            v = np.sort(y[..., j].ravel())
            k, extra = divmod(v.size, 10)
            tail = (v[:k].sum() * 10 + extra * v[k]) / (200 * v.size)
            arm = block["arms"][str(j)]
            assert abs(tail - arm["cvar10_bb"]) < 1e-8
            assert abs(v.mean() / 2 - arm["net_bb100"]) < 1e-8
        for pair, scores in block["paired"].items():
            j, k = map(int, pair.split("-"))
            d = (y[..., j] - y[..., k]).mean(axis=1) / 2.
            assert abs(d.mean() - scores["net_bb100"]["mean"]) < 1e-8
            assert abs(d.std(ddof=1) / 128 - scores["net_bb100"]["se"]) < 1e-8
    print("PASS independent integer returns, fractional worst decile, all paired net SEs and unchanged hands")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
