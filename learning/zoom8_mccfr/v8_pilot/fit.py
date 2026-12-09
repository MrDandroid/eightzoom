"""Single frozen fit, dev-only epoch selection and disjoint-route diagnostics."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import json
import sys
import time
import hashlib
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np
import torch
from torch import nn

D = 448
DT = np.dtype([("key", "<u8"), ("route", "<u8"), ("deal", "<u8"),
               ("meta", "<f4", 4), ("p", "<f4", 8), ("v", "<f4", 8), ("x", "<f4", D)])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False


def read_data(out, name):
    p = out / (name + ".bin")
    db = np.fromfile(p, DT)
    assert p.stat().st_size == len(db) * DT.itemsize
    assert len(db) == json.loads((out / (name + ".json")).read_text())["rows"]
    assert len(db) == len(np.unique(db["key"])) == len(np.unique(db["deal"]))
    m = legal(db)
    assert np.allclose(db["p"].sum(1), 1) and np.min(db["p"]) >= 0
    assert not db["p"][~m].any() and not db["v"][~m].any()
    assert all(np.isfinite(db[k]).all() for k in ("x", "p", "v"))
    return db


def legal(db):
    return np.arange(8)[None, :] < db["meta"][:, 2:3]


def tensors(db, history):
    x = db["x"].copy()
    if not history:
        x[:, 120:248] = 0
    return [torch.as_tensor(t.copy(), device=device)
            for t in (x, legal(db), db["p"], db["v"] / 100)]


def loss(model, x, mask, p, v):
    out = model(x)
    lp = out[:, :8].masked_fill(~mask, -1e8).log_softmax(-1)
    ce = -(p * lp).sum(1)
    mse = (((v - out[:, 8:]) ** 2 * mask).sum(1) / mask.sum(1))
    return (ce + mse).mean()


def fit(train, dev, history):
    torch.manual_seed(811)
    net = nn.Sequential(nn.Linear(D, 96), nn.ReLU(), nn.Linear(96, 64),
                        nn.ReLU(), nn.Linear(64, 16)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    tr, val = tensors(train, history), tensors(dev, history)
    best, curve = float("inf"), []
    for epoch in range(1, 21):
        for idx in torch.randperm(len(train), device=device).split(512):
            opt.zero_grad(set_to_none=True)
            l = loss(net, *(t[idx] for t in tr))
            l.backward()
            opt.step()
        with torch.no_grad():
            cur = loss(net, *val).item()
            curve.append([epoch, loss(net, *tr).item(), cur])
            if cur < best:
                best, chosen = cur, epoch
                weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(weights)
    return net.eval(), {"epoch": chosen, "curve": curve}


@torch.no_grad()
def predict(net, db, history=True):
    x, mask, _, _ = tensors(db, history)
    y = net(x)
    probs = y[:, :8].masked_fill(~mask, -1e8).softmax(-1)
    return probs.cpu().numpy(), (y[:, 8:] * mask * 100).cpu().numpy()


def prior(train, test):
    # Match ordinal roles by action count and call status, back off only if absent.
    def groups(db, cols):
        return db["meta"][:, cols].astype(int) @ np.array([100, 10, 1][-len(cols):])
    p, v = np.zeros_like(test["p"]), np.zeros_like(test["v"])
    fallback = 0
    for cols in ([0, 2, 3], [2, 3]):
        a, b = groups(train, cols), groups(test, cols)
        for key in np.unique(b):
            where = (b == key) & (p.sum(1) == 0)
            seen = a == key
            if where.any() and seen.any():
                if len(cols) == 2:
                    fallback += int(where.sum())
                p[where] = train["p"][seen].astype(float).mean(0)
                v[where] = train["v"][seen].astype(float).mean(0)
    unknown = p.sum(1) == 0
    p[unknown] = legal(test)[unknown] / test["meta"][unknown, 2:3]
    return (p, v), {"backoff": fallback, "no_group": int(unknown.sum())}


def scores(db, p, v):
    m = legal(db)
    ref = db["v"]
    best = np.where(m, ref, -np.inf).max(1)
    top = np.argmax(p, axis=1)
    greedy = np.argmax(np.where(m, v, -np.inf), axis=1)
    target = db["p"]
    row = np.arange(len(db))
    ev = (p * ref).sum(1)
    clear = np.sort(np.where(m, ref, -np.inf), axis=1)
    large = (clear[:, -1] - clear[:, -2]) > 5
    return {"rows": len(db),
            "soft_ce": float(-(target * np.log(np.clip(p, 1e-7, 1))).sum(1).mean()),
            "brier": float(((p - target) ** 2).sum(1).mean()),
            "match_top": float((target[row, top] == target.max(1)).mean()),
            "value_mae_bb": float(np.abs(v - ref)[m].mean()),
            "value_top_agreement": float((ref[row, greedy] == best).mean()),
            "large_gap_n": int(large.sum()),
            "large_gap_agreement": float((ref[row, greedy] == best)[large].mean()) if large.any() else None,
            "action_ev_bb": float(ev.mean()), "action_gap_bb": float((best - ev).mean()),
            "value_greedy_gap_bb": float((best - ref[row, greedy]).mean())}


def conflicts(db, predictions):
    """Pair without replacement using only reference labels, never predictions."""
    pending = defaultdict(list)
    pairs = []
    for i, (meta, p, route, x) in enumerate(zip(db["meta"], db["p"], db["route"], db["x"])):
        if p.max() < .5 or (p == p.max()).sum() != 1:
            continue
        group = (*meta, np.argmax(x[52:61]))
        q = pending[group]
        for j, k in enumerate(q):
            if route != db["route"][k] and p.argmax() != db["p"][k].argmax():
                pairs.append([q.pop(j), i])
                break
        else:
            q.append(i)
    a = np.array(pairs, dtype=int).reshape(-1, 2)
    same = {name: (p.argmax(1)[a] == db["p"].argmax(1)[a]).all(1)
            for name, (p, _) in predictions.items()}
    return {"pairs": len(pairs), "both_correct": {k: int(v.sum()) for k, v in same.items()},
            "history_only": int((same["net"] & ~same["no_history"]).sum()),
            "no_history_only": int((same["no_history"] & ~same["net"]).sum())}


def main(out):
    start = time.perf_counter()
    a, b, c = [read_data(out, name) for name in ("train", "dev", "test")]
    for u, v in combinations([a, b, c], 2):
        for key in ("key", "route"):
            assert not np.intersect1d(u[key], v[key]).size, key
    net, trace = fit(a, b, True)
    control, ablation = fit(a, b, False)
    with (out / "network.bin").open("xb") as f:
        for w in net.parameters():
            w.detach().cpu().numpy().astype("<f4").tofile(f)
    with (out / "no_history.bin").open("xb") as f:
        for w in control.parameters():
            w.detach().cpu().numpy().astype("<f4").tofile(f)
    p, v = predict(net, c)
    with (out / "parity.bin").open("xb") as f:
        np.column_stack((c["x"], c["meta"][:, 2], p, v))[:128].astype("<f4").tofile(f)
    base, backoff = prior(a, c)
    predictions = {"net": (p, v), "no_history": predict(control, c, False), "prior": base}
    report = {"device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
              "torch": str(torch.__version__), "numpy": np.__version__,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
              "params": sum(t.numel() for t in net.parameters()), "fit": trace,
              "ablation": ablation, "priors": backoff, "overlap_keys": 0, "overlap_routes": 0,
              "sha256": hashlib.sha256((out / "network.bin").read_bytes()).hexdigest(),
              "conflict": conflicts(c, predictions)}
    for st in range(4):
        mask = c["meta"][:, 0] == st if st else np.ones(len(c), dtype=bool)
        if not mask.any():
            continue
        report[str(st)] = {k: scores(c[mask], pp[mask], vv[mask]) for k, (pp, vv) in predictions.items()}
        report[str(st)]["v7_action_ev_bb"] = float((c["v"] * c["p"]).sum(1)[mask].mean())
        report[str(st)]["uniform_action_ev_bb"] = float((c["v"].sum(1) / c["meta"][:, 2])[mask].mean())
    np.savez_compressed(out / "predictions.npz", key=c["key"], p=p, ev=v,
                        p_control=predictions["no_history"][0], ev_control=predictions["no_history"][1])
    report["seconds"] = time.perf_counter() - start
    (out / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["sha256"], report["seconds"], report["conflict"])
    print(report["0"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
