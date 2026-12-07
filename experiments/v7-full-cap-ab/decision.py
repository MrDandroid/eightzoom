"""Check the raw outcomes independently and apply the preregistered decision."""
from pathlib import Path
import ctypes
import json
import math
import msvcrt
import sys

from verify_input import PROTOCOL, digest


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def disk_bytes(path):
    class StandardInfo(ctypes.Structure):
        _fields_ = [("allocation", ctypes.c_int64), ("end", ctypes.c_int64),
                    ("links", ctypes.c_uint32), ("pending_delete", ctypes.c_uint8),
                    ("directory", ctypes.c_uint8)]
    info = StandardInfo()
    with path.open("rb") as f:
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(f.fileno()))
        if not ctypes.windll.kernel32.GetFileInformationByHandleEx(handle, 1, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError()
    return info.allocation


def evaluate(directory):
    settings = load(PROTOCOL)
    report = load(directory / "score.json")
    proof = load(directory / "integration.json")
    verify = load(directory / "verified-input.json")
    assert digest(PROTOCOL) == proof["protocol_sha256"] == verify["protocol_sha256"]
    assert report["clusters"] == settings["fresh_clusters"]
    assert report["deck_seed"] == settings["evaluation_deck_seed"]
    stages = [json.loads(s) for s in (directory / "stages.jsonl").read_text().splitlines()]
    sources = settings["fields"]
    model_stats = {}
    for arm in ("reject", "shared"):
        runs = [s for s in stages if s["mode"] == "train" and s["arm"] == arm]
        assert len(runs) == 4 and all(s["store"]["new_exact_rows"] == settings["new_exact_capacity"] for s in runs)
        rate = sum(s["training"]["iterations"] for s in runs) / sum(s["training"]["seconds"] for s in runs)
        model_stats[arm] = {
            "post_full_iterations_per_second": rate,
            "peak_training_rss_bytes": max(s["peak_rss_bytes"] for s in runs),
            "peak_training_private_bytes": max(s["peak_private_bytes"] for s in runs),
            "min_available_system_memory_bytes": min(s["min_host_available_bytes"] for s in runs),
            "final_delta_allocated_bytes":disk_bytes(directory / f"{arm}-3.delta"),
            "final_delta_payload_bytes":runs[-1]["output_bytes"],
            "shared_rows_visited":runs[-1]["store"]["shared_rows_visited"],
        }
        rets = [[] for _ in sources]
        for snapshot in range(4):
            path = directory / f"{arm}-{snapshot}.jsonl"
            assert digest(path) == proof["raw_shard_sha256"][arm][snapshot]
            with path.open(encoding="utf8") as f:
                unit = json.loads(next(f))["ticks_per_bb"]
                for line in f:
                    row = json.loads(line)
                    if row["type"] != "cluster":
                        continue
                    for j, field in enumerate(row["fields"]):
                        rets[j].extend(field["ticks"])
        for name, data in zip([*sources, "all"], [*rets, sum(rets, [])]):
            d = report["scores"][name]
            assert len(data) == d["hands"]
            q, r = divmod(len(data), 10)
            data = sorted(data)
            tail = (sum(data[:q])*10 + (r*data[q] if r else 0)) / (len(data)*unit)
            assert math.isclose(sum(data)/len(data)*100/unit, d[arm+"_net_bb100"], abs_tol=1e-8)
            assert math.isclose(tail, d[arm+"_cvar10_bb_hand"], abs_tol=1e-8)
    gate = settings["adopt_pilot_gates"]
    all_score = report["scores"]["all"]
    source_pass = {s:report["scores"][s]["net_delta_ci95_bb100"][0] >= gate["each_source_delta_ci_lower_at_least_bb100"] for s in sources}
    ratio = model_stats["shared"]["post_full_iterations_per_second"]/model_stats["reject"]["post_full_iterations_per_second"]
    gates = {"overall":all_score["net_delta_bb100"] >= gate["overall_min_bb100"] and all_score["net_delta_ci95_bb100"][0]>0,
             "tail":all_score["cvar_delta_ci95_bb_hand"][0] >= gate["tail_delta_ci_lower_at_least_bb_per_hand"],
             "all_sources":all(source_pass.values()),
             "speed":ratio >= gate["min_shared_to_reject_iterations_per_second"],
             "rules":report["illegal_actions"] == report["settlement_errors"] == 0,
             "restore":all(v["save_restore_byte_identical"] and v["same_next_iteration"] for v in proof["recovery"].values()),
             "resources":all(s["min_host_available_bytes"] >= settings["host_ram_floor_gib"]*1024**3 and
                             s["min_free_disk_bytes"] >= settings["disk_free_floor_gib"]*1024**3 and
                             s["workspace_peak_bytes_sampled"] <= settings["pilot_output_ceiling_gib"]*1024**3 for s in stages)}
    harm = all_score["cvar_delta_ci95_bb_hand"][1] < gate["tail_delta_ci_lower_at_least_bb_per_hand"] or any(
        report["scores"][s]["net_delta_ci95_bb100"][1] < gate["each_source_delta_ci_lower_at_least_bb100"] for s in sources)
    if all(gates.values()):
        verdict = "PASS"
    elif harm or all_score["net_delta_ci95_bb100"][1] < gate["overall_min_bb100"] or not all(gates[k] for k in ("speed","rules","restore","resources")):
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict":verdict, "gates":gates, "source_gates":source_pass,"throughput_ratio":ratio,
            "arm_resources":model_stats, "verified_protocol_sha256":proof["protocol_sha256"],
            "independent_raw_net_and_tail_recalculation":"matched on all panels"}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    result = evaluate(out)
    with (out/"decision.tmp").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)
    (out/"decision.tmp").replace(out/"decision.json")
    print(json.dumps(result,indent=2))
