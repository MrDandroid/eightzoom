"""Independently validate lineup randomization, terminal ledgers and private-card policy traces."""
from collections import Counter
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "generated" / HERE.name
PREVIOUS = EXP / "generated/zoom8-fixed200-100m-validation-v1/specs"
module = spec_from_file_location("previous_policy_replay", EXP/"zoom8-fixed200-100m-actions-v1/verify.py")
replay = module_from_spec(module)
module.loader.exec_module(replay)
ref = replay.ref
check, read = replay.check, replay.read
SEEDS = (11,22,33)
MASK_DOMAIN = tuple(m for m in range(256) if m.bit_count()==4)
LATE_SEATS = {m:tuple(s for s in range(8) if m & (1<<s)) for m in MASK_DOMAIN}


@lru_cache(maxsize=70)
def masks(base):
    rotations = [sum(1<<((s+i)%8) for s in LATE_SEATS[base]) for i in range(8)]
    singles = [1<<s for s in range(8)]
    two_way = rotations+[255-m for m in rotations]
    check(all(sum(bool(m & (1<<s)) for m in two_way)==8 for s in range(8)), "4v4 exposure")
    return two_way + singles + [255-m for m in singles]


def random_base(seed, cluster):
    state = ref.mix(seed ^ ref.mix(cluster) ^ 0x4c494e4555503031)
    # Discard the incomplete interval of the unsigned 64-bit sample space.
    while (sample := ref.mix(state)) < (1 << 64) % len(MASK_DOMAIN):
        state = (state+ref.public.GOLDEN) & ref.public.MASK
    return MASK_DOMAIN[sample % len(MASK_DOMAIN)]


def independent_hand(seed, cluster, mask, config, buckets, models):
    deck = ref.deck(seed,cluster)
    h = ref.state_ref.State(deck,7,config["game"]["stacks"])
    counts, trace = Counter(), []
    while not h.terminal:
        seat, street = h.actor, h.street
        u = ref.draw(seed,cluster,0,0,seat,street,counts[seat,street])
        counts[seat,street] += 1
        menu = ref.menu(h,config["sizing"])
        bucket = buckets[tuple(h.holes[seat])+tuple(h.board)]
        key = ref.coarse_key(h,menu,config["sizing"])
        action, source = models[(mask>>seat)&1].choose(key,bucket,len(menu),u)
        trace.append([seat,street,action,source])
        h.apply(menu[action])
    settled = ref.math_ref.settle(h.total,h.folded,h.holes,deck[16:21],7,500,2000,
                                  False,len(h.live)>1 or street>0)
    return settled["utilities"],settled["rake"],trace


def verify():
    protocol = HERE/"protocol.json"
    receipt = read(DATA/"judge-complete.json")
    design = read(protocol)
    prior = EXP/"zoom8-fixed200-100m-validation-v1/protocol.json"
    check(receipt["accepted"] and receipt["protocol_sha256"]==replay.sha(protocol) and
          replay.sha(prior)==design["source_protocol_sha256"],"invalid provenance")
    policy_hash = read(prior)["models"]
    deck_seed,n = (design["evaluation"][k] for k in ("deck_seed","clusters"))
    base_masks = [random_base(deck_seed,c) for c in range(n)]
    base_counts = Counter(base_masks)
    counts = Counter()
    sums = np.zeros((2,n),dtype=np.int64)
    buckets = dev_buckets = None
    for seed in SEEDS:
        specs = [read(PREVIOUS/f"compact-{stage}-{seed}.json") for stage in replay.STAGES]
        for s in specs:
            check(s["model_sha256"]==policy_hash[s["arm"]],"model provenance")
        models = [replay.Policy(s) for s in specs]
        config = specs[0]
        bucket_root = Path(config["buckets"])
        if buckets is None:
            check(all(replay.sha(bucket_root/key)==v for key,v in config["bucket_hashes"].items()), "changed buckets")
            buckets = replay.sample_buckets(deck_seed,bucket_root)
            dev_buckets = replay.sample_buckets(0x4445564e554c4c31,bucket_root)
        path = DATA/"raw"/f"seed-{seed}.jsonl"
        check(replay.sha(path)==receipt["raw_sha256"][path.stem],"changed ledger")
        with path.open("rb") as f:
            header=json.loads(next(f))
            check(header["type"]=="header" and header["seed"]==seed and header["deck_seed"]==deck_seed and
                  header["clusters"]==n and header["protocol_sha256"]==receipt["protocol_sha256"] and
                  [header["early_sha256"],header["late_sha256"]]==[s["model_sha256"] for s in specs] and
                  header["game"]==config["game"] and header["sizing"]==config["sizing"],"wrong header")
            null=header["null_control"]
            check(null["deck_seed"]==0x4445564e554c4c31 and null["masks_checked"]==32,"wrong negative control")
            outcome=independent_hand(null["deck_seed"],0,0,config,dev_buckets,[models[0],models[0]])
            check(outcome==(null["net"],null["rake"],null["trace"]),"identical-policy control mismatch")
            counts["native_identical_policy_symmetry_checks"]+=null["masks_checked"]
            counts["independent_identical_policy_replays"]+=1
            for c,base in enumerate(base_masks):
                row=json.loads(next(f))
                schedule=masks(base)
                check(row["type"]=="cluster" and row["cluster"]==c and row["base"]==base and
                      row["masks"]==schedule and len(row["net"])==len(row["rake"])==32, "wrong lineup/deal")
                if c<8:
                    check(tuple(row["deck"])==ref.deck(deck_seed,c) and len(row["trace"])==32, "wrong dealt cards")
                matched={}
                four=sum_rake=0
                for i,(mask,net,rake) in enumerate(zip(schedule,row["net"],row["rake"],strict=True)):
                    check(len(net)==8 and sum(net)==-rake and 0<=rake<=2000 and
                          min(net)>=-40000 and max(net)<=280000, "terminal utilities/rake")
                    if mask in matched:
                        p=matched[mask]
                        check(net==row["net"][p] and rake==row["rake"][p], "identical lineup, different result")
                        counts["repeated_lineup_pairs"]+=1
                    matched[mask]=i
                    if c<replay.SAMPLE:
                        u,r,t=independent_hand(deck_seed,c,mask,config,buckets,models)
                        check((u,r)==(net,rake), f"independent settlement at {seed}/{c}/{i}")
                        counts["independent_terminal_hands"]+=1
                        if c<8:
                            check(t==row["trace"][i],f"actor/private policy selection at {seed}/{c}/{i}")
                            counts["independent_action_checks"]+=len(t)
                    if i<16:
                        four+=sum(net[s] for s in LATE_SEATS[mask])
                        sum_rake+=rake
                sums[0,c] += 2*four + sum_rake
                sums[1,c] += sum(row["net"][16+s][s]-row["net"][24+s][s] for s in range(8))
            end=json.loads(next(f))
            check(end["type"]=="summary" and end["complete_hands"]==32*n and
                  end["illegal"]==end["settlement_errors"]==0 and next(f,None) is None,"trailer")
    metrics={}
    for v,den,key in zip(sums,(64,8),("symmetric_4v4","reciprocal_singleton"),strict=True):
        vals=v.astype(float)*0.5/(den*len(SEEDS))
        m=float(vals.mean())
        se=float(vals.std(ddof=1))/math.sqrt(n)
        hw=2.241402727604947*se
        metrics[key]={"bb100":m,"simultaneous95":[m-hw,m+hw]}
    return dict(accepted=True, protocol_sha256=receipt["protocol_sha256"], raw_sha256=receipt["raw_sha256"],
                checks=dict(counts), terminal_tables_checked=n*32*len(SEEDS),
                terminal_seats_checked=n*32*len(SEEDS)*8, mask_sample_distinct=len(base_counts),
                min_base_mask_count=min(base_counts.values()),max_base_mask_count=max(base_counts.values()),
                independent_paired_metrics=metrics)


if __name__=="__main__":
    report=verify()
    replay.publish(HERE/"verification.json",report)
    print(json.dumps(report))
