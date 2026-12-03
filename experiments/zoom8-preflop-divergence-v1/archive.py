"""Publish compact verified results and losslessly compressed full tables from a finished run."""
import argparse
import gzip
import shutil
from pathlib import Path

from protocol import HERE, OUTPUT, publish, read, sha


def compact(block):
    s = block["weighted_bb100"]
    return dict(hands=block["exposed_hands"], forks=block["events"],
                forks_per_100=block["occurrence_per100"]["point"], bb100=s["point"], ci95=s["ci95"])


def archive(base):
    run = read(base/"run.json")
    if run["freeze_sha256"] != sha(HERE/"freeze.json"):
        raise ValueError("protocol differs from the completed run")
    selected = run["selection"]["selected"]
    summary = {}
    for phase in run["result_sha256"]:
        source = base/(phase+".result.json")
        verified = base/(phase+".verified.json")
        if sha(source) != run["result_sha256"][phase] or sha(verified) != run["verified_sha256"][phase]:
            raise ValueError("result or verification changed")
        result = read(source)
        dest = HERE/(phase+".result.json.gz")
        with source.open("rb") as reader, dest.open("xb") as file:
            with gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed:
                shutil.copyfileobj(reader, compressed)
        shutil.copyfile(verified, HERE/verified.name)
        summary[phase] = dict(hands=result["hands"], applied=result["applied"],
                              all_first_forks=result["all_divergences"],
                              overall=compact(result["total_applied"]["overall"]), groups={})
        for group, detail in result["groups"].items():
            row = dict(overall=compact(detail["overall"]),
                       by_source={f:compact(v) for f,v in detail["by_source"].items()})
            if group == selected:
                row["by_position"] = {p:compact(v["overall"]) for p,v in detail["by_position"].items()}
                row["by_action_family"] = [
                    dict(early=t["early_family"], late=t["late_family"], overall=compact(t["overall"]),
                         by_source={f:compact(v) for f,v in t["by_source"].items()})
                    for t in detail["by_action_family"]]
                row["paired_source_contrasts_bb100"] = detail["paired_source_contrasts_bb100"]
                row["fork_informed_support"] = detail["fork_informed_support"]
            summary[phase]["groups"][group] = row
        if "replication" in result:
            summary[phase]["replication"] = result["replication"]
    shutil.copyfile(base/"run.json", HERE/"run.json")
    publish(HERE/"results.json", dict(selected=selected, phases=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    archive(parser.parse_args().out)
