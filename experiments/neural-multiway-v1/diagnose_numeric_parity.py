"""Separate FP64 diagnostic; never modifies or overrides strict parity results."""
import hashlib
import json
from pathlib import Path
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


def summarize(value, reference, mask):
    error = (value - reference).abs().masked_fill(~mask, -1.)
    index = int(error.flatten().argmax())
    state, action = divmod(index, 13)
    denominator = reference.abs().clamp_min(1e-12)
    relative = ((value - reference).abs()/denominator).masked_fill(~mask, -1.)
    relative_state, relative_action = divmod(int(relative.flatten().argmax()), 13)
    return {"max_abs_error": error[state, action].item(), "mean_abs_error": error[mask].mean().item(),
            "max_relative_error": relative[relative_state,relative_action].item(),
            "relative_definition": "abs(value-reference)/max(abs(reference),1e-12), over legal actions",
            "worst_relative_state_index": relative_state, "worst_relative_action_id": relative_action,
            "worst_relative_value": value[relative_state,relative_action].item(),
            "worst_relative_reference": reference[relative_state,relative_action].item(),
            "absolute_error_at_worst_relative": abs(value[relative_state,relative_action].item()-reference[relative_state,relative_action].item()),
            "worst_abs_state_index": state, "worst_abs_action_id": action,
            "value_at_worst_abs": value[state, action].item(), "reference_at_worst_abs": reference[state, action].item()}


def main():
    started = time.perf_counter()
    base = Path(__file__).parent
    strict_path = base / "runtime-verification-1m.json"
    strict_hash = sha(strict_path)
    strict = json.loads(strict_path.read_text())
    model_info = strict["models"][2]
    model_path = Path(model_info["path"])
    generated = ROOT / "experiments/generated/neural-multiway-v1/runtime-verification-1m"
    observations_path = generated / "observations.jsonl"
    rust_path = generated / "model-2-rust-inference.jsonl"
    states = [json.loads(line) for line in observations_path.read_text().splitlines()]
    rust = [json.loads(line) for line in rust_path.read_text().splitlines()]
    assert len(states) == len(rust) == 2048
    assert sha(model_path) == model_info["sha256"]
    document = json.loads(model_path.read_text())
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    legal = torch.tensor([[v > .5 for v in s["global"][20:33]] for s in states])
    values = {"rust_fp32": {"q": torch.tensor([r["q"] for r in rust], dtype=torch.float64),
                              "avg": torch.tensor([r["avg"] for r in rust], dtype=torch.float64)}}
    rp = torch.zeros(len(states), 13, dtype=torch.float64)
    for i, row in enumerate(rust):
        for action, probability in row["avg_probabilities"]:
            rp[i, action] = probability
    values["rust_fp32"]["avg_probability"] = rp
    for label, device, dtype in (("cpu_fp64_reference", "cpu", torch.float64),
                                  ("cpu_fp32", "cpu", torch.float32), ("cuda_fp32", "cuda", torch.float32)):
        networks = {name: load_export(document, name).to(device=device, dtype=dtype) for name in ("q", "avg")}
        chunks = {"q": [], "avg": [], "avg_probability": []}
        for offset in range(0, len(states), 64):
            batch = batch_observations(states[offset:offset+64], device)
            # Inputs first rounded to FP32 identically to Rust, then promoted.
            batch = tuple(x.to(dtype=dtype) if x.is_floating_point() else x for x in batch)
            with torch.inference_mode():
                q, avg = networks["q"](*batch), networks["avg"](*batch)
                probability = masked_probabilities(avg, batch[2][:,20:33] > .5)
            for name, value in (("q", q), ("avg", avg), ("avg_probability", probability)):
                chunks[name].append(value.cpu().to(torch.float64))
        values[label] = {name: torch.cat(part) for name, part in chunks.items()}
        del networks
    reference = values["cpu_fp64_reference"]
    comparisons = {}
    for label in ("rust_fp32", "cpu_fp32", "cuda_fp32"):
        comparisons[label + "_vs_cpu_fp64_reference"] = {
            name: summarize(values[label][name], reference[name], legal) for name in ("q", "avg", "avg_probability")}
        comparisons[label + "_vs_cpu_fp64_reference"]["legal_q_argmax_changes"] = int((values[label]["q"].masked_fill(~legal,-torch.inf).argmax(1) != reference["q"].masked_fill(~legal,-torch.inf).argmax(1)).sum())
        comparisons[label + "_vs_cpu_fp64_reference"]["average_probability_argmax_changes"] = int((values[label]["avg_probability"].argmax(1) != reference["avg_probability"].argmax(1)).sum())
    for label in ("cpu_fp32", "cuda_fp32"):
        comparisons[label + "_vs_rust_fp32"] = {
            name: summarize(values[label][name], values["rust_fp32"][name], legal) for name in ("q", "avg", "avg_probability")}
    worst = comparisons["cuda_fp32_vs_rust_fp32"]["avg"]
    i, action = worst["worst_abs_state_index"], worst["worst_abs_action_id"]
    outputs = {label: {name: value[name][i,action].item() for name in ("q", "avg", "avg_probability")}
               for label, value in values.items()}
    scalar = np.float32(reference["avg"][i, action].item())
    ulp = abs(float(np.nextafter(scalar, np.float32(np.inf))) - float(scalar))
    original_cuda = next(row for row in model_info["parity"] if row["device"] == "cuda")
    reproduced = abs(worst["max_abs_error"] - original_cuda["legal_average_logit_max_abs_error"]) < 1e-12
    note = {
        "scope": "Numerical diagnosis only; original fixed1e-5 strict failure remains unchanged. No threshold relaxation or production changes.",
        "strict_report": {"path": str(strict_path), "sha256": strict_hash, "pass": strict["pass"], "seed33_cuda_comparison": original_cuda},
        "model": {"path": str(model_path), "sha256": sha(model_path), "metadata": document["metadata"]},
        "inputs": {"count": len(states), "observations_sha256": sha(observations_path), "saved_rust_outputs_sha256": sha(rust_path)},
        "reference_definition": "CPU float64 evaluation after promoting exactly the exported float32 weights and float32-rounded observation inputs; reference improves accumulation precision, not an exact-real arithmetic proof.",
        "torch_version": torch.__version__, "cpu_threads": torch.get_num_threads(), "tf32": False,
        "helper_sha256": sha(__file__),
        "quantity_definitions": {"q": "raw Q-network logits/values", "avg": "raw average-policy logits, not probabilities", "avg_probability": "masked softmax of average-policy logits"},
        "comparisons": comparisons,
        "worst_cuda_vs_rust_average_logit": {"state_index": i, "legal_action_id": action,
            "street_id": states[i]["global"][:4].index(1.), "public_history_events": len(states[i]["history"]),
            "observation_sha256": hashlib.sha256(json.dumps(states[i],sort_keys=True).encode()).hexdigest(),
            "outputs_at_same_state_action": outputs, "float32_ulp_near_reference_average_logit": ulp,
            "cuda_rust_gap_in_float32_ulps": worst["max_abs_error"]/ulp},
        "strict_failure_reproduced": reproduced,
        "elapsed_seconds": time.perf_counter() - started,
        "assessment": "The reproduced worst CUDA/Rust average-logit gap is 11 FP32 ULPs near -12.6704. At that state, Rust lies 5.4405e-6 below the FP64 reference and CUDA 5.0499e-6 above it: the gap is the sum of opposite-signed rounding deviations. Across all 2048 states, each FP32 implementation differs from the FP64 reference by at most 8.43e-6 in legal average logits and 2.04e-6 in average probabilities, with zero Q or average-policy argmax changes. This evidence supports finite-precision accumulation/order differences; no structural layout, gate or masking mismatch is observed on these probes. It does not prove absence of all bugs or convert the original strict FAIL into a pass. Large maximum relative errors occur near cancelling, nearly-zero logits; their absolute errors and denominators are recorded separately.",
    }
    for label, row in outputs.items():
        row["avg_signed_error_vs_fp64"] = row["avg"] - outputs["cpu_fp64_reference"]["avg"]
    assert sha(strict_path) == strict_hash
    (base / "small-numeric-note.json").write_text(json.dumps(note,indent=2)+"\n")
    print(json.dumps({"strict_failure_reproduced": reproduced, "worst_state": note["worst_cuda_vs_rust_average_logit"], "elapsed_seconds": note["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
