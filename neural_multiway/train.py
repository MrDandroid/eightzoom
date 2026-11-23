"""Bounded Windows NFSP self-play: Rust trajectories, GPU updates, exact resume.

Run from repository root with the isolated Python3.12 interpreter. All large
replay/checkpoint files go to the explicitly selected generated output folder.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import threading
import ctypes
from ctypes import wintypes
import psutil
import numpy as np
import torch
from neural_multiway.model import batch_observations,masked_probabilities,export_checkpoint
from neural_multiway.training import Learner

ROOT=Path(__file__).resolve().parents[1]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_budget(path):
    budget=json.loads(Path(path).read_text(encoding="utf-8"))
    start=datetime.fromisoformat(budget["started_utc"].replace("Z","+00:00"))
    end=datetime.fromisoformat(budget["deadline_utc"].replace("Z","+00:00"))
    hours=float(budget["maximum_wall_hours"])
    if start.tzinfo is None or end.tzinfo is None or not 0<hours<=72 or not 0<(end-start).total_seconds()<=hours*3600:
        raise ValueError("budget context must specify a timezone-aware positive window of at most 72 hours")
    if datetime.now(timezone.utc)<start:raise ValueError("budget context has not started")
    return budget,end.timestamp()


def mix(value):
    value &= (1<<64)-1
    value=((value^(value>>30))*0xbf58476d1ce4e5b9)&((1<<64)-1)
    value=((value^(value>>27))*0x94d049bb133111eb)&((1<<64)-1)
    return value^(value>>31)


def atomic_json(path,value):
    temporary=Path(str(path)+".pending")
    with temporary.open("w",encoding="utf-8",newline="\n") as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def save_training(path,learner,extra):
    temporary=Path(str(path)+".pending")
    with temporary.open("wb") as stream:
        torch.save({"learner":learner.state(),"extra":extra},stream)
        stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def child_cpu(process):
    if os.name!="nt":return None
    creation,exit_time,kernel,user=(wintypes.FILETIME() for _ in range(4))
    if not ctypes.windll.kernel32.GetProcessTimes(int(process._handle),ctypes.byref(creation),ctypes.byref(exit_time),ctypes.byref(kernel),ctypes.byref(user)):
        return None
    ticks=lambda x:(x.dwHighDateTime<<32)+x.dwLowDateTime
    return (ticks(kernel)+ticks(user))/10_000_000


def validate_resume_sampler(saved_extra,executable):
    expected=saved_extra.get("executable_sha256")
    if not expected or sha(executable)!=expected:
        raise ValueError("resume sampler executable hash mismatch; preserve the exact sampler binary")


class Resources:
    def __init__(self):
        self.started=time.perf_counter();self.process=psutil.Process();self.rows=[];self.stop=threading.Event()
        self.thread=threading.Thread(target=self._monitor,daemon=True);self.thread.start()

    def _monitor(self):
        while not self.stop.is_set():
            row={"seconds":time.perf_counter()-self.started,"rss_bytes":self.process.memory_info().rss,
                 "cpu_seconds":sum(self.process.cpu_times()[:2])}
            try:
                value=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw","--format=csv,noheader,nounits"],creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),timeout=5,text=True).strip().splitlines()[0]
                row["gpu_util_percent"],row["gpu_memory_util_percent"],row["gpu_memory_mib"],row["gpu_power_watts"]=[float(x.strip()) for x in value.split(",")]
            except (OSError,subprocess.SubprocessError,ValueError):row["gpu_sample_unavailable"]=True
            self.rows.append(row)
            self.stop.wait(1.)

    def finish(self):
        self.stop.set();self.thread.join(6)
        return {"wall_seconds":time.perf_counter()-self.started,"python_cpu_seconds":sum(self.process.cpu_times()[:2]),
                "peak_sampled_rss_bytes":max((r["rss_bytes"] for r in self.rows),default=0),"samples":self.rows,
                "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}


def probe(learner,states):
    learner.average.eval();learner.q.eval()
    rows=[]
    with torch.no_grad():
        for start in range(0,len(states),256):
            data=batch_observations(states[start:start+256],learner.device)
            p=masked_probabilities(learner.average(*data),data[2][:,20:33]>.5)
            rows.extend(p.cpu().numpy().tolist())
    probability=np.asarray(rows);mask=probability>0
    entropy=-(probability*np.log(np.maximum(probability,1e-30))).sum(1)
    legal=mask.sum(1);normalized=entropy/np.log(np.maximum(legal,2))
    streets=np.asarray([int(np.argmax(s["global"][:4])) for s in states])
    return {"heldout_states":len(states),"probabilities":rows,"by_street":{
        str(street):{"states":int((streets==street).sum()),
                     "mean_normalized_entropy":float(normalized[streets==street].mean()) if np.any(streets==street) else None,
                     "mean_fold_probability":float(probability[streets==street,0].mean()) if np.any(streets==street) else None,
                     "mean_raise_probability":float(probability[streets==street,2:].sum(1).mean()) if np.any(streets==street) else None}
        for street in range(4)}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--exe",required=True);parser.add_argument("--config",default="configs/neural-multiway-v1.json")
    parser.add_argument("--profile",default="configs/neural-multiway-v1-profile.json")
    parser.add_argument("--seed",type=int,required=True);parser.add_argument("--target-samples",type=int,required=True)
    parser.add_argument("--output",required=True);parser.add_argument("--resume")
    parser.add_argument("--max-seconds",type=float,default=3600)
    parser.add_argument("--budget-context",default="experiments/neural-multiway-v1/resource-budget.json")
    parser.add_argument("--probes",default="experiments/neural-multiway-v1/inference-fixtures.jsonl")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    config=json.loads((ROOT/args.config).read_text(encoding="utf-8"));profile=json.loads((ROOT/args.profile).read_text(encoding="utf-8"))
    if config["discount"]!=1.:raise ValueError("this finite-hand experiment requires undiscounted terminal net returns")
    if args.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("requested GPU unavailable; do not silently change resource design")
    budget,global_deadline=load_budget(ROOT/args.budget_context)
    deadline=min(global_deadline,time.time()+args.max_seconds)
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    executable=Path(args.exe).resolve()
    if args.resume:
        saved=torch.load(args.resume,map_location="cpu",weights_only=False)
        validate_resume_sampler(saved["extra"],executable)
        learner=Learner.from_state(saved["learner"],args.device)
        if learner.seed!=args.seed or learner.config!=config or saved["extra"]["profile"]!=profile:
            raise ValueError("resume seed/config/profile mismatch")
        sampler_cpu=saved["extra"].get("sampler_cpu_seconds",0.)
    else:
        if (output/"state-latest.pt").exists():raise FileExistsError("existing run requires explicit --resume")
        learner=Learner(config,args.seed,args.device);sampler_cpu=0.
    states=[json.loads(line) for line in (ROOT/args.probes).read_text(encoding="utf-8").splitlines() if line]
    metadata=lambda:{"seed":args.seed,"stage":learner.samples,"full_hands":learner.hands,"br_samples":learner.reservoir.seen,
                     "q_updates":learner.q_updates,"average_updates":learner.average_updates,"config_sha256":sha(ROOT/args.config)}
    extra=lambda:{"profile":profile,"sampler_cpu_seconds":sampler_cpu,"executable_sha256":sha(executable)}
    if learner.samples==0:
        export_checkpoint(output/"policy-0.json",learner.q,learner.average,profile,metadata())
        atomic_json(output/"probe-0.json",probe(learner,states))
        save_training(output/"state-latest.pt",learner,extra())
    resources=Resources();started=time.perf_counter();stop_reason=None
    try:
        while learner.samples<args.target_samples:
            if time.time()>=deadline:stop_reason="WALL_BUDGET";break
            if psutil.Process().memory_info().rss>config["maximum_process_ram_gib"]*1024**3:stop_reason="PROCESS_MEMORY_BUDGET";break
            export_checkpoint(output/"working-policy.json",learner.q,learner.average,profile,metadata())
            stem=output/f"rollout-{learner.rollouts:06d}"
            samples=Path(str(stem)+".jsonl");report=Path(str(stem)+".report.json");descriptor=Path(str(stem)+".generation.json")
            epsilon=config["epsilon_start"]+(config["epsilon_end"]-config["epsilon_start"])*min(1.,learner.samples/config["epsilon_decay_samples"])
            seed=mix(int(config["seed_namespace"],16)^mix(args.seed)^mix(learner.rollouts))
            request={"seed":seed,"policy_sha256":sha(output/"working-policy.json"),"eta":config["eta"],"epsilon":epsilon,
                     "transitions":min(config["rollout_batch_transitions"],args.target_samples-learner.samples)}
            if descriptor.exists():
                if json.loads(descriptor.read_text())!=request:raise ValueError("existing rollout belongs to different generation parent")
            else:
                command=[str(executable),"zoom8-neural","rollout","--checkpoint",str(output/"working-policy.json"),"--hands","100000000","--transitions",str(request["transitions"]),"--seed",str(seed),"--eta",str(config["eta"]),"--epsilon",str(epsilon),"--output",str(samples),"--report",str(report)]
                with Path(str(stem)+".stdout.txt").open("w",encoding="utf-8") as stdout,Path(str(stem)+".stderr.txt").open("w",encoding="utf-8") as stderr:
                    process=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    try:code=process.wait(timeout=max(.1,deadline-time.time()))
                    except subprocess.TimeoutExpired:
                        process.kill();process.wait();stop_reason="ROLLOUT_WALL_BUDGET";break
                    cpu=child_cpu(process)
                if code:raise RuntimeError(f"Rust rollout failed ({code}); inspect {stem}.stderr.txt")
                if cpu is not None:sampler_cpu+=cpu
                atomic_json(descriptor,request)
            generation=json.loads(report.read_text());count=0
            behavior_stage=learner.samples
            with samples.open(encoding="utf-8") as stream:
                for line in stream:
                    row=json.loads(line);row["behavior_stage"]=behavior_stage
                    learner.add(row);count+=1
            if count!=generation["decisions"]:raise ValueError("rollout transition/report count mismatch")
            if generation["initial_uniform_baseline"]:raise ValueError("neural training silently used uniform fallback")
            learner.hands+=generation["hands"];learner.rollouts+=1
            updates=max(1,int(count*config["updates_per_transition"]))
            loss=learner.update(updates)
            save_training(output/"state-latest.pt",learner,extra())
            progress=dict(metadata(),epsilon=epsilon,replay_retained=len(learner.replay),reservoir_retained=len(learner.reservoir.items),
                          wall_seconds=time.perf_counter()-started,sampler_cpu_seconds=sampler_cpu,street_samples=learner.street_samples,
                          position_samples=learner.position_samples,loss=loss,rollout=generation)
            with (output/"progress.jsonl").open("a",encoding="utf-8") as stream:stream.write(json.dumps(progress)+"\n")
            print(json.dumps({k:progress[k] for k in ("seed","stage","full_hands","br_samples","q_updates","wall_seconds","loss")}),flush=True)
        snapshot=output/f"policy-{learner.samples}.json"
        if snapshot.exists() and learner.samples:raise FileExistsError("refusing to overwrite a published policy milestone")
        export_checkpoint(snapshot,learner.q,learner.average,profile,metadata())
        atomic_json(output/f"probe-{learner.samples}.json",probe(learner,states))
        save_training(output/f"state-{learner.samples}.pt",learner,extra())
    finally:
        used=resources.finish();used.update(dict(metadata(),stop_reason=stop_reason,sampler_cpu_seconds=sampler_cpu,
                   budget_context_path=str((ROOT/args.budget_context).resolve()),budget_context_sha256=sha(ROOT/args.budget_context),
                   q_parameters=learner.q.parameter_count,average_parameters=learner.average.parameter_count,device=args.device,
                   torch_version=torch.__version__,cuda_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
        atomic_json(output/f"resources-{learner.samples}.json",used)
    print(json.dumps({"policy":str(snapshot),"training_state":str(output/"state-latest.pt"),"stop_reason":stop_reason}),flush=True)


if __name__=="__main__":main()
