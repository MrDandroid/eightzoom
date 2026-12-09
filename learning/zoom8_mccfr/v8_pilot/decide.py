"""Translate protocol.json gates to a reproducible recommendation."""
import hashlib
import json
import sys
from pathlib import Path


def judge(fit, league):
    p = league["overall"]["paired"]
    net, base = fit["0"]["net"], fit["0"]["prior"]
    def ci(pair, i=0, metric="net_bb100"):
        return p[pair][metric]["ci95"][i]
    count_ok = net["rows"] >= 1000 and min(
        fit.get(str(i), {}).get("net", {}).get("rows", 0) for i in (1, 2, 3)) >= 50
    a = fit["conflict"]
    fs = [r["paired"]["4-0"]["net_bb100"] for r in league["fields"].values()]
    gates = {
        "heldout_size": count_ok,
        "soft_ce": net["soft_ce"] < base["soft_ce"],
        "value_mae_bb": net["value_mae_bb"] < base["value_mae_bb"],
        "conflict_count": a["pairs"] >= 100,
        "conflict_both": a["both_correct"]["net"] > a["both_correct"]["no_history"],
        "hidden_net_gain": ci("2-1") > 0,
        "natural_net_gain": ci("4-0") > 0,
        "hidden_vs_intact": ci("2-0") > -3,
        "fields": sum(v["mean"] > 0 for v in fs) >= 2 and all(v["ci95"][1] >= 0 for v in fs),
        "hidden_tail": ci("2-1", 0, "cvar10_bb") >= -0.5,
        "natural_tail": ci("4-0", 0, "cvar10_bb") >= -0.5,
    }
    negative = [k for k in ("2-1", "4-0") if ci(k, 1) < 0 or ci(k, 1, "cvar10_bb") < -0.5]
    if count_ok and not (gates["soft_ce"] or gates["value_mae_bb"]):
        negative.append("no prediction improvement")
    status = "FAIL" if negative else "PASS" if all(gates.values()) else "INCONCLUSIVE"
    return {"status": status, "gates": gates, "clear_failures": negative}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    fit, league = [json.loads((folder / f"{name}.json").read_text()) for name in ("fit", "league")]
    assert league["clusters"] == json.loads(Path(__file__).with_name("protocol.json").read_text())["clusters"]
    assert fit["sha256"] == hashlib.sha256((folder / "network.bin").read_bytes()).hexdigest()
    assert fit["overlap_keys"] == fit["overlap_routes"] == 0
    result = judge(fit, league)
    result["hashes"] = {}
    for name in ("network.bin", "no_history.bin", "train.bin", "dev.bin", "test.bin",
                 "hands.csv", "parity.bin", "fit.json", "league.json"):
        with (folder / name).open("rb") as f:
            result["hashes"][name] = hashlib.file_digest(f, "sha256").hexdigest()
    (folder / "decision.json").write_text(json.dumps(result, indent=2))
    print(result["status"], result["gates"], result["clear_failures"])
