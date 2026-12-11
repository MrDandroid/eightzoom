"""Exact post-split diagnostic, separate from the frozen whole-window decision."""
import argparse
import json
from pathlib import Path


def paired_tail(fixed, online):
    if (fixed["start"],fixed["end"])!=(online["start"],online["end"]):
        raise ValueError("unequal test windows")
    f={p:t for p,t,_ in fixed["batch_times"]}
    o={p:t for p,t,_ in online["batch_times"]}
    if f.keys()!=o.keys():
        raise ValueError("unequal batch boundaries")
    cuts=[p for p,_,grew in online["batch_times"] if grew]
    if not cuts:
        raise ValueError("no observed growth")
    p=cuts[-1];iterations=fixed["end"]-p
    secs_f=fixed["seconds"]-f[p];secs_o=online["seconds"]-o[p]
    if min(iterations,secs_f,secs_o)<=0:raise ValueError("empty post-split observation")
    return dict(start=p,end=fixed["end"],iterations=iterations,fixed_seconds=secs_f,online_seconds=secs_o,
                fixed_ips=iterations/secs_f,online_ips=iterations/secs_o,ratio=secs_f/secs_o)


def main(path):
    details=json.loads(path.read_text())["details"]
    report={}
    for workers in (112,224):
        matched=[]
        for ia,ib in [(0,1),(3,2)]:
            a=details["{}-growth-{}-fixed".format(workers,ia)]["measure"]
            b=details["{}-growth-{}-online".format(workers,ib)]["measure"]
            matched.append(paired_tail(a,b))
        f=sum(x["fixed_seconds"] for x in matched)
        o=sum(x["online_seconds"] for x in matched)
        iterations=sum(x["iterations"] for x in matched)
        report[str(workers)]=dict(matched=matched,ratio=f/o,fixed_ips=iterations/f,online_ips=iterations/o)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("downloaded_gate",type=Path)
    main(p.parse_args().downloaded_gate)
