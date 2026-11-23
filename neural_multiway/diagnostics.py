"""Held-out input precision, feature usage, and device-resume diagnostics.

These tests contain no action labels and do not establish poker strength.
"""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import torch
from neural_multiway.model import Network, PackedObservation, batch_observations, masked_probabilities
from neural_multiway.training import Learner


def load_export(document, name):
    net=Network().eval()
    with torch.no_grad():
        for group in ("card","seat","head"):
            for layer, saved in zip(getattr(net,group),document[name][group]):
                layer.weight.copy_(torch.tensor(saved["weight"]).reshape_as(layer.weight))
                layer.bias.copy_(torch.tensor(saved["bias"]))
        for field, values in document[name]["gru"].items():
            parameter=getattr(net.gru,field+"_l0")
            parameter.copy_(torch.tensor(values).reshape_as(parameter))
    return net


def probabilities(net, states, packed=False):
    chunks=[];qvalues=[]
    for offset in range(0,len(states),64):
        part=states[offset:offset+64]
        if packed:part=[PackedObservation.pack(x) for x in part]
        batch=batch_observations(part,"cpu")
        with torch.no_grad():
            logits=net(*batch)
            chunks.append(masked_probabilities(logits,batch[2][:,20:33]>.5))
            qvalues.append(logits.masked_fill(~(batch[2][:,20:33]>.5),-torch.inf))
    return torch.cat(chunks),torch.cat(qvalues)


def input_report(probes, models):
    rows=[json.loads(x) for x in Path(probes).read_text().splitlines() if x]
    states=[r.get("observation",r) for r in rows]
    report={"scope":"Unseen synthetic visible inputs; sensitivity and numeric precision are not evidence of profitable decisions",
            "probes_sha256":hashlib.sha256(Path(probes).read_bytes()).hexdigest(),"count":len(rows),
            "streets":dict(collections.Counter(r.get("street","unknown") for r in rows)),
            "history_events":{"min":min(len(s["history"]) for s in states),"max":max(len(s["history"]) for s in states)},"models":[]}
    for model in models:
        document=json.loads(Path(model).read_text());average=load_export(document,"avg");q=load_export(document,"q")
        raw,_=probabilities(average,states);quant,_=probabilities(average,states,True)
        _,rawq=probabilities(q,states);_,quantq=probabilities(q,states,True)
        tv=(raw-quant).abs().sum(1)/2
        row={"metadata":document["metadata"],"sha256":hashlib.sha256(Path(model).read_bytes()).hexdigest(),
             "float16_replay_vs_float32_inference":{"probability_tv_mean":tv.mean().item(),"probability_tv_max":tv.max().item(),
             "average_mode_changes":int((raw.argmax(1)!=quant.argmax(1)).sum()),"q_argmax_changes":int((rawq.argmax(1)!=quantq.argmax(1)).sum())},"by_street":{}}
        for street in sorted(set(r.get("street","unknown") for r in rows)):
            indices=[i for i,r in enumerate(rows) if r.get("street","unknown")==street]
            p=raw[indices];legal=torch.tensor([[x>.5 for x in states[i]["global"][20:33]] for i in indices]);nlegal=legal.sum(1)
            entropy=-(p*p.clamp_min(1e-30).log()).sum(1)/nlegal.clamp_min(2).float().log()
            row["by_street"][street]={"count":len(indices),"normalized_entropy":entropy.mean().item(),
                                      "fold_probability":p[:,0].mean().item(),"check_call_probability":p[:,1].mean().item(),
                                      "raise_probability":p[:,2:].sum(1).mean().item()}
        report["models"].append(row)
    return report


def resume_device(device):
    config={"q_lr":.0003,"average_lr":.0003,"replay_capacity":32,"reservoir_capacity":32,
            "batch_size":4,"warmup_transitions":4,"reward_scale_bb":100.,"gradient_clip":10.,"target_update_steps":2}
    learner=Learner(config,9103,device)
    for i in range(16):
        g=[0.]*46;g[20]=g[21]=1.
        s={"cards":[0.]*208,"seats":[0.]*176,"global":g,"history":[[float(i%2)]*20]}
        learner.add({"state":s,"action":i%2,"reward":float(i-8),"next":None if i%3==0 else s,"br":i%2==0})
    learner.update(2);stream=io.BytesIO();torch.save(learner.state(),stream)
    expected=learner.update(3);weights={k:v.clone() for k,v in learner.average.state_dict().items()}
    stream.seek(0);restored=Learner.from_state(torch.load(stream,map_location="cpu",weights_only=False),device)
    actual=restored.update(3)
    difference=max((weights[k]-v).abs().max().item() for k,v in restored.average.state_dict().items())
    return {"device":device,"losses_exact":actual==expected,"max_average_weight_difference":difference,"pass":actual==expected and difference==0.}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--probes");parser.add_argument("--models",nargs="*");parser.add_argument("--resume",action="store_true");parser.add_argument("--output",required=True)
    args=parser.parse_args();torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    report={"torch_version":torch.__version__}
    if args.probes:report["input_precision"]=input_report(args.probes,args.models)
    if args.resume:report["resume"]=[resume_device(d) for d in (["cpu","cuda"] if torch.cuda.is_available() else ["cpu"])]
    path=Path(args.output)
    if path.exists():raise FileExistsError("diagnostic output already exists")
    path.write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report))
    if args.resume:assert all(r["pass"] for r in report["resume"])


if __name__=="__main__":main()
