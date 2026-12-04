"""Reprice the archived AA witness and inspect the frozen pure-average exports."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from judge import BASE, EXPS, GEN, HERE, SIZING, check, publish, read, sha
from judge_verify import price_key, ref


ARCHIVED = EXPS / "zoom8-mixed-rank-audit-v1/receipts/exact-alias.json"
OLD = "zoom8-mixed-depth-v2"
NEW = "zoom8-mixed-depth-v3"
RIVALS = [[44,45], [32,33], [41,42], [36,37], [28,29]]
BOARD, HERO = [0,21,30,39,40], [48,49]
LAYOUTS = [
    ("original", [40000]*8, [16000,30000]),
    ("interior1", [11001,15571,27771,30021,58801,21231,49991,30039], [15025,33067]),
    ("interior2", [52571,19001,21933,29431,49991,30513,17271,25007], [16438,38889]),
    ("boundary", [10000,24001,49999,36013,60000,10000,27513,59001], [16000,30000]),
]


def lookup_bucket(directory):
    source = EXPS / "zoom8-fixed200-compact-validation-v1/judge/bucket_index.rs"
    deps = GEN / "zoom8-fixed200-compact-validation-judge-build/target/release/deps"
    library, = deps.glob("libiso-*.rlib")
    check(sha(source)=="a1a70a861ca87165b48b1507fa6c32604b5486f24297e46c90452487c344151d"
          and sha(library)=="636c67d6e28a9a0add7942493c70c24a60970832d9167d3168198750e01d91fa",
          "independent canonical card index changed")
    exe = BASE / ("price-witness-index.exe" if os.name=="nt" else "price-witness-index")
    subprocess.run(["rustc", "--edition", "2021", "-O", source, "--extern", f"iso={library}",
                    "-L", f"dependency={deps}", "-o", exe], check=True)
    index = int(subprocess.run([exe], input=" ".join(map(str,HERO+BOARD))+"\n", text=True,
                               capture_output=True, check=True).stdout)
    path = directory / "river.u16"
    with path.open("rb") as f:
        f.seek(index*2)
        bucket, = struct.unpack("<H", f.read(2))
    return {"canonical_row":index, "bucket":bucket, "river_table_sha256":sha(path)}


def build_state(stacks, rival):
    known = dict(zip([6,7,8,9,16,17,18,19,20], rival+HERO+BOARD, strict=True))
    remaining = iter(c for c in range(52) if c not in known.values())
    deck = [known[i] if i in known else next(remaining) for i in range(52)]
    state = ref.state_ref.State(deck, 7, stacks)
    for move in ([{"kind":"raise","to":1200},{"kind":"raise","to":4300}] +
                 [{"kind":"fold"}]*6 + [{"kind":"call"}]*5 +
                 [{"kind":"raise","to":stacks[3]-4300}]):
        check(move in ref.menu(state,SIZING), "illegal witness path")
        state.apply(move)
    check(state.actor==4 and state.street==3 and state.board==BOARD and state.holes[4]==HERO,
          "river seat/cards changed")
    return state


def call_value(state):
    payouts = []
    for action in ref.menu(state,SIZING):
        terminal = deepcopy(state)
        terminal.apply(action)
        check(terminal.terminal, "witness is not a final decision")
        pots = ref.math_ref.settle(terminal.total,terminal.folded,terminal.holes,BOARD,7,500,2000,False,True)
        payouts.append(pots["utilities"][4])
    return payouts[1]-payouts[0]


def native_pairs():
    manifest = EXPS.parent / "learning/zoom8_mccfr/Cargo.toml"
    proc = subprocess.run(["cargo","test","--locked","--offline","--release","--manifest-path",manifest,
        "--target-dir",BASE/"core-regression-build","--test","mixed_price","archived_price_alias",
        "--","--nocapture","--test-threads=1"], check=True, text=True, capture_output=True)
    return [json.loads(line[line.index("{"):]) for line in proc.stdout.splitlines()
            if '"opponent_stack_ticks"' in line]


def engineering():
    historical = read(ARCHIVED)
    check(historical["hero_board"]==BOARD and historical["hero_hole"]==HERO, "archived cards changed")
    old_freeze = read(EXPS/"zoom8-mixed-rank-scale-v1/receipts/freeze.json")
    bucket_info = lookup_bucket(Path(old_freeze["buckets"]))
    check(bucket_info["bucket"]==historical["hero_bucket"] and bucket_info["river_table_sha256"]==
          old_freeze["bucket_hashes"]["river.u16"],"wrong bucket table or index")
    cases = {}
    for (layout,template,depths),native in zip(LAYOUTS,native_pairs(),strict=True):
        check(native["opponent_stack_ticks"]==depths,"native and independent fixture layouts differ")
        for pos,depth in enumerate(depths):
            stacks=template.copy()
            stacks[3]=depth
            values=[]
            for rival in RIVALS:
                state=build_state(stacks,rival)
                options=ref.menu(state,SIZING)
                check(options==[{"kind":"fold"},{"kind":"call"}], "wrong river menu")
                key2, key3 = (price_key(state,options,SIZING,version) for version in (OLD,NEW))
                check(key2==native["v2_keys"][pos]==historical["public_key"] and
                      key3==native["v3_keys"][pos], "native and independent keys differ")
                values.append(call_value(state))
            gain=sum(values)/1000
            check(gain==native["call_minus_fold_bb"][pos] and (gain>0)==(pos==0), "native/independent EV disagreement")
            if layout=="original":
                check(values==historical["outcomes"][str(depth//200)]["call_minus_fold_ticks_by_rival"],
                      "failed to reproduce archived five exact EVs")
            cases[f"{layout}-{'small' if pos==0 else 'large'}"] = {
                "all_stacks_ticks":stacks, "call_ticks":depth-4300, "v2_public_key":key2, "v3_public_key":key3,
                "fixed_range_call_minus_fold_ticks_by_rival":values, "call_minus_fold_bb":gain,
                "fixed_range_best_action":"call" if gain>0 else "fold"}
    return {"bucket":bucket_info, "cases":cases, "range_equal_weights":historical["range_equal_weights"],
            "hero":HERO, "board":BOARD, "archived_receipt_sha256":sha(ARCHIVED)}


def rows(path, wanted):
    """Read matching PLBP4 index rows directly, without materializing the learned strategy."""
    dt=np.dtype([("key","<u8"),("offset","<u8"),("count","u1"),("avg","u1")])
    keys=np.array(sorted(wanted),dtype="<u8")
    found={}
    with path.open("rb") as f:
        magic,count,slots=struct.unpack("<8sQQ",f.read(24))
        start=24+18*count
        check(magic==b"PLBP4\0\0\0" and path.stat().st_size==start+4*slots,"invalid PLBP4")
        for i in range(0,count,65536):
            block=np.fromfile(f,dt,count=min(65536,count-i))
            for row in block[np.isin(block["key"],keys)]:
                key, offset = int(row["key"]),int(row["offset"])
                check(key not in found and int(row["count"])==2 and offset+2<=slots,"invalid selected strategy row")
                found[key]=offset
        weights={}
        for key in wanted:
            if key not in found:
                weights[key]=None
                continue
            f.seek(start+4*found[key])
            weights[key]=list(struct.unpack("<ii",f.read(8)))
            check(min(weights[key])>=0,"negative average strategy weight")
    return weights


def policy_probes(engineering):
    freeze=read(BASE/"freeze.json")
    bucket=engineering["bucket"]["bucket"]
    all_models={}
    for label,model in sorted(freeze["models"].items()):
        path=Path(model["file"])
        identity=sha(path)
        export=read(str(path)+".export.json")
        check(identity==model["sha256"]==export["policy_sha256"] and export["mode"]=="average_or_uniform"
              and model["rules"]==export["rules"] and model["rules"] in (OLD,NEW),"changed policy or format")
        public_field="v2_public_key" if model["rules"]==OLD else "v3_public_key"
        targets={k:ref.public.scramble(c[public_field] ^ ((bucket+1)*ref.public.GOLDEN & ref.public.MASK))|1
                 for k,c in engineering["cases"].items()}
        entries=rows(path,set(targets.values()))
        probes={}
        for name,key in targets.items():
            w=entries[key]
            src="missing_uniform" if w is None else ("empty_uniform" if not any(w) else "average")
            prob=w[1]/sum(w) if src=="average" else .5
            gain=engineering["cases"][name]["call_minus_fold_bb"]
            probes[name]={"infoset":key,"source":src,"weights_fold_call":w,"p_call":prob,
                          "ev_loss_vs_fixed_range_best_bb":max(0,gain)-prob*gain}
        all_models[label]={"rules":model["rules"],"policy_sha256":identity,"iteration":export["iteration"],
                           "seed":export["seed"],"probes":probes}
    check(len(all_models)==12,"expected nine V3 and three V2 policies")
    return all_models


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engineering-only",action="store_true")
    args=parser.parse_args()
    report=engineering()
    if args.engineering_only:
        output=BASE/"price-engineering.json"
    else:
        report["protocol_sha256"]=sha(HERE/"protocol.json")
        report["policy_binding_sha256"]=sha(BASE/"freeze.json")
        report["policies"]=policy_probes(report)
        report["scope"]="Fixed five-combo range with equal weights at eight constructed states; probabilities read from real exports, including separately identified uniform fallback. Not a representative whole-table or real-player measure."
        output=HERE/"price-witness.json"
    publish(output,report)
    print(output,flush=True)
