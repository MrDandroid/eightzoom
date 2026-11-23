"""Package immutable local Windows runtime and complete resumable milestones."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def archive(path,files,texts):
    if path.exists():raise FileExistsError(path)
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as out:
        for source,name in files:out.write(source,name)
        for name,value in texts.items():out.writestr(name,value)
    with zipfile.ZipFile(path) as check:
        failure=check.testzip()
        if failure:raise RuntimeError(f"archive CRC failed: {failure}")
    return {"path":str(path.resolve()),"bytes":path.stat().st_size,"sha256":sha(path),"crc_verified":True}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=ROOT/"experiments/generated/neural-multiway-v1/delivery")
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();cpu=time.process_time()
    git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    manifest=json.loads((ROOT/"experiments/neural-multiway-v1/model-checkpoint-manifest.json").read_text())
    final=json.loads((ROOT/"experiments/neural-multiway-v1/final-result.json").read_text())
    common=[]
    for path in sorted((ROOT/"models/neural-multiway-v1").glob("*.json")):common.append((path,path.relative_to(ROOT).as_posix()))
    for path in sorted((ROOT/"neural_multiway").glob("*.py")):common.append((path,path.relative_to(ROOT).as_posix()))
    for name in ("neural-multiway-v1.json","neural-multiway-v1-profile.json"):
        path=ROOT/"configs"/name;common.append((path,path.relative_to(ROOT).as_posix()))
    for name in ("final-result.json","model-checkpoint-manifest.json","final-freeze.json","final-decision-rules.json","frozen-feasibility-margins.json","algorithm-selection.json","resource-budget.json"):
        path=ROOT/"experiments/neural-multiway-v1"/name;common.append((path,path.relative_to(ROOT).as_posix()))
    runtime=ROOT/manifest["runtime"]["path"];sampler=ROOT/manifest["sampler"]["path"]
    assert sha(runtime)==manifest["runtime"]["sha256"] and sha(sampler)==manifest["sampler"]["sha256"]
    probe=json.loads((ROOT/"experiments/generated/neural-multiway-v1/diverse-probes.jsonl").read_text().splitlines()[0])["observation"]
    launcher='''param([string]$Observation="sample-observation.jsonl",[string]$Checkpoint="models/neural-multiway-v1/seed22-1000007.json",[int]$Seed=1)
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
python -m neural_multiway.decide --exe ./neural-multiway-win64.exe --checkpoint $Checkpoint --observation $Observation --seed $Seed
if($LASTEXITCODE -ne 0){throw "Neural decision failed; no fallback was used"}
'''
    readme=f'''eightzoom Neural Multiway Learning V1 — experimental offline runtime
Source commit: {git_commit}
Read experiments/neural-multiway-v1/final-result.json for the actual verdict.
This package does not replace the existing practice table or establish human poker strength.

Windows inference (Python standard library only, no Torch required):
  powershell -ExecutionPolicy Bypass -File ./Run-NeuralDecision.ps1
The default visible-state example is a synthetic software smoke test, not a live hand.
Supply your own visible observation with -Observation PATH and a different seed for policy sampling.
RAISE_TO amounts mean total commitment on the current street; CALL amounts mean incremental call cost.
1 BB=2 Chip; tick units are read from the checkpoint rule profile. Policy probability is not confidence.

Training checkpoint ZIP must be extracted into an isolated checkout of the source commit.
It contains complete 100k and 1M optimizer/RNG/replay/reservoir states plus the EXACT original sampler.
Use Python3.12 and requirements-neural-multiway-v1.txt. Same-environment CPU/CUDA continuation was verified.
The original 72-hour budget is never silently renewed. For a future trial explicitly create a new
budget context using scripts/neural-multiway-v1.ps1 -Action setup -NewBudgetContext PATH.
Then pass --budget-context PATH to neural_multiway.train; preserve configuration and pinned sampler.
Example continuation, choosing an intentional new target after reading the result:
  python -m neural_multiway.train --exe experiments/generated/neural-multiway-v1/training-sampler.exe --seed 22 --target-samples TARGET --output experiments/generated/new-trial/seed22 --resume experiments/generated/neural-multiway-v1/seed22/state-1000007.pt --budget-context PATH
No next training round is started by this package.
'''
    texts={"README.txt":readme,"Run-NeuralDecision.ps1":launcher,"sample-observation.jsonl":json.dumps(probe)+"\n","source-commit.txt":git_commit+"\n"}
    windows=archive(output/"eightzoom-neural-v1-windows.zip",common+[(runtime,"neural-multiway-win64.exe")],texts)
    states=[]
    for item in manifest["training_states_local"]:
        path=ROOT/item["path"];assert sha(path)==item["sha256"]
        states.append((path,item["path"]))
    extras=[(sampler,manifest["sampler"]["path"])]
    for name in ("requirements-neural-multiway-v1.txt","scripts/neural-multiway-v1.ps1","experiments/neural-multiway-v1/evaluate.ps1","experiments/neural-multiway-v1/inference-fixtures.jsonl"):
        extras.append((ROOT/name,name))
    training=archive(output/"eightzoom-neural-v1-checkpoints.zip",common+states+extras,texts)
    result={"source_commit":git_commit,"windows":windows,"training":training,"wall_seconds":time.perf_counter()-started,"cpu_seconds":time.process_time()-cpu,
            "notes":["Original multi-gigabyte training trajectories remain local under experiments/generated, with per-file SHA in training-coverage-1m.json. They are not silently included in Git or these ZIPs.","Exact-byte compressed raw evaluation reports are tracked in the source commit. No human-play strength is established."]}
    (output/"delivery-manifest.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":main()
