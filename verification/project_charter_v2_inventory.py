"""Read-only preparation audit; no episodes, optimizer steps, or API calls.

Loads only this repository's SHA-verified, locally generated training states.
Run with the existing NFSP Python3.12 environment, from the repository root.
"""
import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import psutil
import torch
from neural_multiway.model import batch_observations, masked_probabilities
from neural_multiway.diagnostics import load_export
from neural_multiway.training import Learner


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    if output.exists():raise FileExistsError("Use a new audit output, without replacing old evidence")
    output.parent.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();cpu=time.process_time();torch.set_num_threads(2)
    report={"purpose":"Project Charter V2 lightweight local inventory, not a new strategy experiment",
            "simulation_hands":0,"optimizer_steps":0,"external_api_calls":0,"exports":[],"training_states":[],"raw_archives":[]}
    manifest=read(ROOT/"experiments/neural-multiway-v1/model-checkpoint-manifest.json")
    exe=ROOT/manifest["runtime"]["path"]
    assert sha(exe)==manifest["runtime"]["sha256"]
    fixture=ROOT/"experiments/neural-multiway-v1/inference-fixtures.jsonl"
    observations=[json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line]
    batch=batch_observations(observations,"cpu");mask=batch[2][:,20:33]>.5
    process=psutil.Process()

    def budget():
        if time.perf_counter()-started>180:raise RuntimeError("Lightweight audit reached its180s guard; no further work started")
        if process.memory_info().rss>4*1024**3:raise RuntimeError("Lightweight audit reached4GiB RSS guard")

    try:
        for item in manifest["models"]:
            budget();path=ROOT/item["path"];assert sha(path)==item["sha256"]
            doc=read(path);metadata=doc["metadata"]
            row={"seed":metadata["seed"],"stage":metadata["stage"],"path":item["path"],"sha256_matches":True}
            if metadata["stage"]:
                raw=subprocess.check_output([str(exe),"zoom8-neural","infer","--checkpoint",str(path),"--observation",str(fixture)],cwd=ROOT,text=True,timeout=20)
                native=[json.loads(line) for line in raw.splitlines() if line]
                assert len(native)==len(observations)
                logits={}
                for name in ("q","avg"):
                    network=load_export(doc,name)
                    with torch.inference_mode():logits[name]=network(*batch)
                    assert torch.isfinite(logits[name]).all()
                    del network
                average=masked_probabilities(logits["avg"],mask)
                errors=[]
                for i,n in enumerate(native):
                    legal=set(torch.where(mask[i])[0].tolist())
                    for key in ("avg_probabilities","br_probabilities"):
                        pairs=n[key];assert {a for a,p in pairs}==legal and abs(sum(p for a,p in pairs)-1)<1e-5
                    assert next(a for a,p in n["br_probabilities"] if p==1)==int(logits["q"][i].masked_fill(~mask[i],-torch.inf).argmax())
                    errors.append(max(abs(float(average[i,a])-p) for a,p in n["avg_probabilities"]))
                row.update(checked_observations=len(native),q_and_average_independently_loaded=True,legal_masks_and_probabilities_valid=True,max_average_probability_cpu_difference=max(errors))
                del logits,average,native,doc
            report["exports"].append(row)
        required={"q","average","target","q_optimizer","average_optimizer","replay","reservoir","sampler","python_rng","numpy_rng","torch_rng","cuda_rng"}
        for item in manifest["training_states_local"]:
            budget();path=ROOT/item["path"];assert sha(path)==item["sha256"]
            saved=torch.load(path,map_location="cpu",weights_only=False);state=saved["learner"]
            assert required<=state.keys() and state["samples"]==item["stage"]
            assert saved["extra"]["executable_sha256"]==manifest["sampler"]["sha256"]
            learner=Learner.from_state(state,"cpu")
            assert learner.samples==item["stage"] and learner.seed==item["seed"]
            with torch.inference_mode():
                assert torch.isfinite(learner.q(*batch)).all() and torch.isfinite(learner.average(*batch)).all()
            report["training_states"].append({"seed":learner.seed,"stage":learner.samples,"sha256_matches":True,"cpu_state_restored":True,
                "replay_retained":len(learner.replay),"replay_capacity":learner.replay.maxlen,
                "reservoir_retained":len(learner.reservoir.items),"reservoir_stream_seen":learner.reservoir.seen,
                "optimizer_states_present":bool(state["q_optimizer"]["state"]) and bool(state["average_optimizer"]["state"]),
                "rng_states_present":True,"full_hands":learner.hands,"q_updates":learner.q_updates,"average_updates":learner.average_updates})
            del learner,state,saved;gc.collect();budget()
        archives=read(ROOT/"experiments/neural-multiway-v1/raw-evaluation-manifest.json")
        for item in archives["archives"]:
            budget();path=ROOT/item["archive_path"]
            assert sha(path)==item["archive_sha256"]
            raw=gzip.decompress(path.read_bytes());assert hashlib.sha256(raw).hexdigest()==item["original_sha256"]
            report["raw_archives"].append({"path":item["archive_path"],"compressed_and_original_hash_match":True})
            del raw
        recomputed=output.parent/"recomputed-neural-final.json"
        subprocess.run([sys.executable,"-m","neural_multiway.summarize_final","--output",str(recomputed)],cwd=ROOT,check=True,capture_output=True,timeout=30)
        result=read(recomputed);assert result["decision"]["status"]=="INCONCLUSIVE"
        report.update(status="COMPLETE",prior_final_result_recomputed="INCONCLUSIVE",prior_final_counts=result["actual_final_counts"],new_training_performed=False)
    except Exception as exc:
        report.update(status="PARTIAL_OR_FAILED",error=str(exc));raise
    finally:
        info=process.memory_info();report.update(wall_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,
            peak_working_set_bytes=getattr(info,"peak_wset",info.rss),torch_version=torch.__version__,python_version=sys.version,
            audit_script_sha256=sha(Path(__file__)))
        output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("status","wall_seconds","cpu_seconds","peak_working_set_bytes")}))


if __name__=="__main__":main()
