"""Bounded trained-export interoperability and fresh-process latency verification.

Run from any directory with the training venv Python. No policy training, labels,
frozen-agent inference, or services are used. OS filesystem caches stay enabled.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from neural_multiway.diagnostics import load_export
from neural_multiway.model import batch_observations, masked_probabilities


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def invoke(binary, arguments):
    result = subprocess.run([str(binary), "zoom8-neural", *map(str, arguments)],
                            capture_output=True, text=True, check=True, timeout=60)
    if result.stderr.strip():
        raise RuntimeError(result.stderr)
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def latency_summary(samples):
    a = np.asarray(samples)
    return {"unit": "milliseconds", "count": len(samples),
            **{key: float(np.percentile(a, n)) for key, n in (("p50", 50), ("p95", 95), ("p99", 99))},
            "max": float(a.max()), "min": float(a.min()), "mean": float(a.mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "candidate/target/release/pluribus.exe")
    parser.add_argument("--probes", type=Path, default=ROOT / "experiments/generated/neural-multiway-v1/diverse-probes.jsonl")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("runtime-verification.json"))
    parser.add_argument("--cold-invocations", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--generated-dir", type=Path, default=ROOT / "experiments/generated/neural-multiway-v1/runtime-verification")
    parser.add_argument("--baseline-report", type=Path)
    args = parser.parse_args()
    if args.cold_invocations < 1 or args.batch_size < 1:
        parser.error("positive invocation and batch counts required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    binary = args.binary.resolve()
    binary_hash = sha(binary)
    wrappers = [json.loads(line) for line in args.probes.read_text().splitlines() if line.strip()]
    states = [row.get("observation", row) for row in wrappers]
    legal = torch.tensor([[v > .5 for v in s["global"][20:33]] for s in states])
    generated = args.generated_dir.resolve()
    generated.mkdir(parents=True, exist_ok=True)
    inputs = generated / "observations.jsonl"
    inputs.write_text("".join(json.dumps(s, separators=(",", ":")) + "\n" for s in states))
    cold_input = generated / "one-observation.jsonl"
    replay_input = generated / "simulator-replay.json"
    replay_input.write_text(json.dumps({"deck": list(range(52)), "button": 0, "actions": [1, 1, 1]}))
    report = {
        "format": "zoom8-neural-runtime-verification-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Runtime interoperability and latency only; these results do not measure playing strength.",
        "teacher_fallback": False, "teacher_labels": False, "frozen_models_loaded": False,
        "platform": platform.platform(), "python": sys.version, "torch_version": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(), "tf32": False,
        "cuda_available": torch.cuda.is_available(),
        "binary": {"path": str(binary), "sha256": binary_hash, "bytes": binary.stat().st_size},
        "helper_sha256": sha(__file__),
        "probes": {"path": str(args.probes.resolve()), "sha256": sha(args.probes), "count": len(states),
                   "street_counts": dict(Counter(str(row.get("street", "unknown")) for row in wrappers)),
                   "history_events_min": min(len(s["history"]) for s in states),
                   "history_events_max": max(len(s["history"]) for s in states)},
        "latency_definition": "Fresh Windows executable process per observation; wall time includes process launch, ~5MB checkpoint file read and JSON parse, both network forwards, output serialization, process exit, and parent JSON parsing. OS file caches are not flushed; this is process-cold, not disk-cold. No persistent serving process.",
        "absolute_tolerance": args.tolerance, "models": [],
    }
    baseline = None
    if args.baseline_report:
        baseline = json.loads(args.baseline_report.read_text())
        report["unbuffered_loader_baseline"] = {
            "report_path": str(args.baseline_report.resolve()), "report_sha256": sha(args.baseline_report),
            "binary": baseline["binary"],
            "models": [{"sha256": model["sha256"], "metadata": model["metadata"],
                        "fresh_process_latency": model["fresh_process_latency"]} for model in baseline["models"]],
            "scope": "Earlier process-cold timing under concurrent training; I/O-only loader buffering change. Compare latencies with external workload uncontrolled.",
        }
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for model_index, model_path in enumerate(args.models):
        model_path = model_path.resolve()
        document = json.loads(model_path.read_text())
        model_hash = sha(model_path)
        print(f"Verifying {model_path.name}: {len(states)} observations", flush=True)
        started = time.perf_counter()
        rust = invoke(binary, ["infer", "--checkpoint", model_path, "--observation", inputs])
        elapsed = time.perf_counter() - started
        assert len(rust) == len(states)
        (generated / f"model-{model_index}-rust-inference.jsonl").write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rust))
        rq = torch.tensor([r["q"] for r in rust]); ra = torch.tensor([r["avg"] for r in rust])
        rp = torch.zeros(len(states), 13)
        for i, row in enumerate(rust):
            for action, probability in row["avg_probabilities"]:
                rp[i, action] = probability
        assert torch.all(rp[~legal] == 0) and torch.allclose(rp.sum(1), torch.ones(len(states)), atol=1e-6)
        row = {"path": str(model_path), "sha256": model_hash, "bytes": model_path.stat().st_size,
               "metadata": document["metadata"], "batch_rust_end_to_end_seconds": elapsed, "parity": []}
        if baseline:
            for previous_index, previous_model in enumerate(baseline["models"]):
                if previous_model["sha256"] == model_hash:
                    previous_path = args.baseline_report.parent / f"model-{previous_index}-rust-inference.jsonl"
                    previous = [json.loads(line) for line in previous_path.read_text().splitlines()]
                    row["rust_outputs_exactly_equal_to_unbuffered_baseline"] = rust == previous
                    assert rust == previous, "I/O-only loader change altered inference outputs"
        for device in devices:
            q, average = load_export(document, "q").to(device), load_export(document, "avg").to(device)
            maxima = {"legal_q_logit_max_abs_error": 0., "legal_average_logit_max_abs_error": 0., "masked_average_probability_max_abs_error": 0.}
            q_mode_changes = average_mode_changes = 0
            for offset in range(0, len(states), args.batch_size):
                end = min(offset + args.batch_size, len(states))
                batch = batch_observations(states[offset:end], device)
                with torch.inference_mode():
                    qv, av = q(*batch), average(*batch)
                    ap = masked_probabilities(av, batch[2][:, 20:33] > .5)
                qv, av, ap = qv.cpu(), av.cpu(), ap.cpu()
                mask = legal[offset:end]
                maxima["legal_q_logit_max_abs_error"] = max(maxima["legal_q_logit_max_abs_error"], (qv-rq[offset:end]).abs()[mask].max().item())
                maxima["legal_average_logit_max_abs_error"] = max(maxima["legal_average_logit_max_abs_error"], (av-ra[offset:end]).abs()[mask].max().item())
                maxima["masked_average_probability_max_abs_error"] = max(maxima["masked_average_probability_max_abs_error"], (ap-rp[offset:end]).abs().max().item())
                q_mode_changes += int((qv.masked_fill(~mask,-torch.inf).argmax(1) != rq[offset:end].masked_fill(~mask,-torch.inf).argmax(1)).sum())
                average_mode_changes += int((ap.argmax(1) != rp[offset:end].argmax(1)).sum())
            row["parity"].append({"device": device, **maxima, "legal_q_argmax_changes": q_mode_changes,
                                  "average_probability_argmax_changes": average_mode_changes, "pass": max(maxima.values()) < args.tolerance})
            del q, average
            if device == "cuda": torch.cuda.empty_cache()
        samples = []
        for i in range(args.cold_invocations):
            # Spread across diverse states; keep file creation outside timed region.
            selected = states[(i * len(states)) // args.cold_invocations]
            cold_input.write_text(json.dumps(selected, separators=(",", ":")) + "\n")
            started = time.perf_counter_ns()
            answer = invoke(binary, ["infer", "--checkpoint", model_path, "--observation", cold_input])
            samples.append((time.perf_counter_ns()-started)/1e6)
            assert len(answer) == 1
            (generated / f"model-{model_index}-latency-ms.json").write_text(json.dumps(samples))
        row["fresh_process_latency"] = latency_summary(samples)
        (generated / f"model-{model_index}-latency-ms.json").write_text(json.dumps(samples))
        replay = invoke(binary, ["decide", "--checkpoint", model_path, "--replay", replay_input])[0]
        (generated / f"model-{model_index}-decide.json").write_text(json.dumps(replay, separators=(",", ":")))
        observation = replay["observation"]
        bb = document["profile"]["bb"]
        choices = [{"id": action, "probability": probability,
                    "menu_amount_bb": observation["global"][33+action]*100,
                    "menu_amount_ticks": round(observation["global"][33+action]*100*bb),
                    "amount_semantics": "total street RaiseTo" if action >= 2 else ("call cost" if action == 1 else "fold")}
                   for action, probability in replay["probabilities"]]
        selected = max(choices, key=lambda choice: (choice["probability"], -choice["id"]))
        row["decide_sample"] = {"input_scope": "Simulator replay receives full unique deck to reconstruct environment. Network inference receives only own hole cards, revealed public board, public seat state/menu, and action history. Future board and opponent holes are absent from network input.",
                                "replay_path": str(replay_input), "replay_sha256": sha(replay_input), "seat": replay["seat"],
                                "visible_hole_card_count": sum(observation["cards"][:52]),
                                "visible_board_card_count": sum(observation["cards"][52:]),
                                "public_history_events": len(observation["history"]), "legal_menu": choices,
                                "average_policy_modal_action": selected, "selection": "modal action for illustration; CLI returns the entire policy distribution"}
        row["pass"] = all(p["pass"] for p in row["parity"])
        assert sha(model_path) == model_hash, "export changed during verification"
        report["models"].append(row)
    assert sha(binary) == binary_hash, "binary changed during verification"
    report["pass"] = all(model["pass"] for model in report["models"]) and report["cuda_available"]
    report["generated_artifacts"] = [{"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
                                      for path in generated.iterdir() if path.is_file()]
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "pass": report["pass"], "latency": [r["fresh_process_latency"] for r in report["models"]]}), flush=True)
    assert report["pass"]


if __name__ == "__main__":
    main()
