"""Read frozen PLBP4 exports and compare probabilities on identical development decisions."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"zoom8-mixed-holdout-v1"))
import reference

GENERATED=HERE.parent/"generated"
PILOT=GENERATED/"zoom8-mixed-pilot-v2"
EVAL=GENERATED/"zoom8-mixed-holdout-v2"
MASK=2**64-1


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def classify(weights):
    if not weights:
        return "absent"
    if any(w<0 for w in weights):
        raise ValueError("negative export weight")
    if max(weights)==0:
        return "empty"
    if len(weights)==1:
        return "forced_only"
    return "equal_positive" if min(weights)==max(weights) else "nonuniform"


def common_probes():
    raw=EVAL/"dev/late-11.jsonl"
    receipt=json.loads(raw.with_suffix(".jsonl.receipt.json").read_bytes())
    assert sha(raw)==receipt["raw_sha256"]
    probes=[]
    with raw.open("rb") as f:
        header=json.loads(next(f))
        for line in f:
            r=json.loads(line)
            if not r.get("audit"):
                break
            assert r["cluster"]<16
            for hero,trace in enumerate(r["audit"]):
                s=reference.state_ref.State(r["deck"],7,r["stacks"])
                weights={item["step"]:item for item in trace["hero"]}
                for step,index in enumerate(trace["path"]):
                    menu=reference.menu(s,header["sizing"])
                    if s.actor==hero:
                        rec=weights[step]
                        k=reference.coarse_key(s,menu,header["sizing"])
                        assert rec["key"]==k
                        key=reference.public.scramble(k^(((rec["bucket"]+1)*reference.public.GOLDEN)&MASK))|1
                        shove=next((i for i,a in enumerate(menu) if a["kind"]=="raise"
                                    and a["to"]==s.paid[hero]+s.stacks[hero]),None)
                        probes.append((key,s.street,len(menu),shove,rec["weights"]))
                    s.apply(menu[index])
                assert s.terminal
    return probes,receipt["raw_sha256"]


def export_rows(path,lookups):
    data=path.read_bytes()
    magic,n,slots=struct.unpack_from("<8sQQ",data)
    assert magic==b"PLBP4\0\0\0" and len(data)==24+n*18+slots*4
    counts=[Counter(),Counter()]
    found={}
    offset=24+n*18
    for key,start,width,pre in struct.iter_unpack("<QQBB",memoryview(data)[24:offset]):
        assert pre<=1 and 0<width<=24 and start+width*(1+pre)<=slots
        weights=struct.unpack_from(f"<{width}i",data,offset+4*start)
        classification=classify(weights)
        counts[pre][classification]+=1
        if key in lookups:
            assert key not in found
            found[key]=weights
    return {"preflop":counts[1],"postflop_all":counts[0]},found


def compare_probes(probes,found,reference_arm):
    rows=[Counter() for _ in range(4)]
    pre=Counter()
    for key,street,width,shove,original in probes:
        weights=found.get(key)
        if reference_arm:
            assert (list(weights) if weights is not None else None)==original
        assert weights is None or len(weights)==width
        cls=classify(weights)
        rows[street][cls]+=1
        if street==0 and shove is not None:
            p=(weights[shove]/sum(weights)) if weights and sum(weights) else 1/width
            pre["legal_shove_opportunities"]+=1
            pre["shove_probability_sum"]+=p
            if cls in ("forced_only","equal_positive","nonuniform"):
                pre["positive_rows"]+=1
                pre["positive_rows_shove_probability_sum"]+=p
    pre["mean_shove_probability_on_legal_opportunities"]=pre["shove_probability_sum"]/pre["legal_shove_opportunities"]
    pre["mean_shove_probability_on_supported_legal_opportunities"]=(
        pre["positive_rows_shove_probability_sum"]/pre["positive_rows"] if pre["positive_rows"] else None)
    return {"by_street":rows,"preflop":pre}


def main():
    inputs=json.loads((EVAL/"freeze.json").read_bytes())
    probes,reference_hash=common_probes()
    lookups={p[0] for p in probes}
    summary={}
    for s in (11,22,33):
        for stage in ("early","late"):
            arm=f"{stage}-{s}"
            item=inputs["models"][arm]
            path=Path(item["file"])
            assert sha(path)==item["sha256"] and item["rules"]=="zoom8-mixed-depth-v2"
            meta=json.loads(Path(str(path)+".export.json").read_bytes())
            marker=json.loads((Path(meta["source"])/"complete.json").read_bytes())
            assert meta["mode"]=="average_or_uniform" and marker["rules"]==item["rules"]
            distribution,witnesses=export_rows(path,lookups)
            for street,sc in [("preflop",meta["counts_by_street"]["preflop"]),("postflop_all",meta["postflop_unknown_street"])]:
                assert sum(distribution[street].values())==sc["infosets"]
                assert distribution[street]["empty"]==sc["average_empty"]
            summary[arm]={"model_sha256":item["sha256"],"stage":item["stage"],
                "reported_training_key_shape_collisions":marker["collisions"],"rows":distribution,
                "common_decisions":compare_probes(probes,witnesses,arm=="late-11")}
    result={"reference":"development late-11, first 16 deal clusters, all 3 opponent fields and all eight seats; all six exports evaluated at exactly the same decisions",
            "reference_raw_sha256":reference_hash,"decisions":len(probes),"unique_keys":len(lookups),
            "whole_store_note":"Only pre/post group is encoded by PLBP4, per-street figures come from common probes. Equal positive means all exported weights exactly equal. Source support and actual nonuniform choices differ.",
            "models":summary}
    with (PILOT/"export-inspection.json").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:{"nonuniform":v["rows"]["preflop"]["nonuniform"],"shove":v["common_decisions"]["preflop"]["mean_shove_probability_on_legal_opportunities"]} for k,v in summary.items()}))


if __name__=="__main__":
    main()
