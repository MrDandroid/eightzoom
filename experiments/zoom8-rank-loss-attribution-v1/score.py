"""Rank/price-tree full-hand attribution on three frozen training seeds."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

STREETS = ("preflop", "flop", "turn", "river")
FAMILIES = ("fold", "check", "call", "raise")
SOURCES = ("matched", "empty_uniform", "missing_uniform")
SWAPS = (*FAMILIES, "allin_to_small_raise")
SWAP_LABELS = ("fold_to_call","check_to_small_raise","call_to_fold","raise_to_passive","allin_to_small_raise")
FALLBACK = ("unsupported_check_fold", "matched_check_fold", "unsupported_check_call")
ARMS = tuple(s+"_"+a for s in STREETS for a in SWAP_LABELS) + FALLBACK
SEEDS = (11, 22, 33)
BB = 200


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stats(tick_sum, exposures_per_deal, multiplicity=1):
    values = np.asarray(tick_sum, dtype=float) * (100/(BB*exposures_per_deal))
    require(values.ndim == 1 and values.size > 1, "need multiple independent paired deals")
    point = float(values.mean())
    se = float(values.std(ddof=1)/math.sqrt(len(values)))
    z = NormalDist().inv_cdf(1-.05/(2*multiplicity))
    return dict(bb100=point, ci95=[point-1.96*se,point+1.96*se],
                simultaneous_ci95=[point-z*se,point+z*se], clusters=len(values))


class Book:
    """Each stored row sums over seat rotations of the same deal; no row per action for inference."""
    def __init__(self, n):
        self.n = n
        self.net = np.zeros(n, dtype=np.int64)
        self.delta = np.zeros((len(ARMS), n), dtype=np.int64)
        self.changed = np.zeros((len(ARMS), n), dtype=np.int64)
        self.branch = defaultdict(Counter)
        self.pay_band = defaultdict(Counter)
        self.branch_terminal = defaultdict(Counter)
        self.support = defaultdict(Counter)
        self.action = defaultdict(Counter)
        self.terminal = defaultdict(Counter)
        self.last_hero = defaultdict(Counter)
        self.allin = defaultdict(Counter)
        self.ledger = Counter()

    def add(self, c, h):
        net, forced, committed = h["net"], h["forced"], h["committed"]
        gross, refund, pot_award = h["award"], h["refund"], h["pot_award"]
        require(net == gross-committed and gross == refund+pot_award, "net/return/refund ledger mismatch")
        paid = forced
        self.net[c] += net
        self.ledger.update(dict(forced=forced, refund=refund, pot_award=pot_award,
                                committed=committed, rake=h["rake"], net=net))
        rows = h["events"]
        last_action = "no_hero_decision"
        first_allin = "no_allin"
        eligible_fallback = [False,False,False]
        done = set()
        for event in rows:
            st, action, source = event["street"], event["family"], event["source"]
            require(st in range(4) and source in SOURCES and action in (*FAMILIES,"allin_raise"), "bad action or source")
            family = "raise" if action == "allin_raise" else action
            p = event["paid"]
            paid += p
            street = STREETS[st]
            self.ledger[street] += p
            self.support[street,source].update(dict(decisions=1,paid=p))
            self.action[street,action,source].update(dict(decisions=1, paid=p))
            last_action = street+"_"+action
            if first_allin == "no_allin" and p > 0 and p == event["stack"]:
                first_allin = street+"_"+action
            passive = "check" if event["price"] == 0 else "fold"
            if st and action != passive:
                eligible_fallback[int(source == "matched")] = True
            if st and source != "matched" and action != ("call" if event["price"] > 0 else "check"):
                eligible_fallback[2] = True
            for i,alt in ((5*st+SWAPS.index(family),event["alt"]),(5*st+4,event["size_alt"])):
                if alt is None:
                    continue
                require(i not in done, "more than one branch for a hand/street/family")
                done.add(i)
                change = alt["net"] - net
                self.delta[i,c] += change
                self.changed[i,c] += 1
                detail = self.branch[ARMS[i], action, alt["action"], source]
                detail.update(dict(events=1, baseline_net=net, alternative_net=alt["net"], signed=change,
                                   baseline_paid=p, alternative_paid=alt["paid"]))
                band = "under_10BB" if p < 10*BB else "10_to_under_50BB" if p < 50*BB else "50BB_or_more"
                self.pay_band[ARMS[i], action, band].update(dict(events=1, signed=change))
                if family in ("raise","call"):
                    terminal = ("hero_folded" if h["fold_street"] is not None else
                                "showdown" if h["live"] > 1 else "won_uncontested")
                    self.branch_terminal[ARMS[i],action,terminal].update(dict(events=1, signed=change,
                                baseline_net=net, alternative_net=alt["net"]))
        require(paid == committed, "mandatory plus voluntary commitments do not reconcile")
        for counter, key in ((self.terminal,STREETS[h["last_street"]]), (self.last_hero,last_action),
                             (self.allin,first_allin)):
            counter[key].update(dict(hands=1,net=net,committed=committed,award=gross))
        for j,(eligible,alternative) in enumerate(zip(eligible_fallback,h["fallback"],strict=True)):
            require(eligible or alternative==net, "fallback equals baseline until the first changed action")
            self.changed[20+j,c] += eligible
            self.delta[20+j,c] += alternative-net


def collect(path, f, model, phase, n, deck):
    book = Book(n)
    seen = set()
    ended = False
    with path.open("rb") as stream:
        header = json.loads(next(stream))
        require(header["type"] == "protocol" and header["version"] == "zoom8-rank-loss-attribution-v1"
                and header["training_seed"] == model["seed"]
                and header["stage"] == model["stage"] and header["field_index"] == 0
                and header["arm"] == model["manifest"] and header["clusters"] == n and header["phase"] == phase
                and header["deck_seed"] == deck and header["game"] == f["config"]["game"]
                and header["sizing"] == f["config"]["sizing"] and header["hero_rotations"] == 8, "wrong cohort")
        for line in stream:
            r = json.loads(line)
            require(not ended, "data after summary")
            if r["type"] == "summary":
                ended = True
                continue
            c = r["cluster"]
            require(r["type"] == "cluster" and r["field"] == 0 and c not in seen and 0 <= c < n,
                    "duplicate or unrecognized deal")
            seen.add(c)
            hs = r["hands"]
            require(len(hs) == 8 and {h["hero"] for h in hs} == set(range(8)), "bad rotation")
            for h in hs:
                book.add(c,h)
    require(ended and len(seen)==n, "incomplete raw data")
    return book


def merged(books, attr):
    result = defaultdict(Counter)
    for b in books:
        for k, v in getattr(b,attr).items():
            result[k].update(v)
    return result


def score_books(books, family_tests):
    seeds = len(books)
    require(seeds and len({b.n for b in books}) == 1 and family_tests>=len(ARMS), "mismatched fixed sample")
    n = books[0].n
    denom = 8*seeds
    hands = n*denom
    scale = 100/(BB*hands)
    actual = sum(b.net for b in books)
    delta = sum(b.delta for b in books)
    changed = sum(b.changed for b in books)
    cash = Counter()
    for b in books:
        cash.update(b.ledger)
    require(int(actual.sum()) == cash["net"] == cash["refund"]+cash["pot_award"]-cash["forced"]
            -sum(cash[s] for s in STREETS), "aggregate original-BB ledger differs from payoff")
    base = stats(actual,denom)
    effects = {}
    for i, arm in enumerate(ARMS):
        comparisons=stats(delta[i],denom,family_tests)
        events=int(changed[i].sum())
        require(events > 0 or np.all(delta[i]==0), "untriggered intervention returns a difference")
        lo, hi = comparisons["simultaneous_ci95"]
        effects[arm] = dict(**comparisons, alternative_net_bb100=stats(actual+delta[i],denom)["bb100"],
                             changed_hands=events, changed_per100=100*events/hands,
                             per_changed_hand_bb=int(delta[i].sum())/(BB*events) if events else None,
                             simultaneous_direction="gain" if lo > 0 else "loss" if hi < 0 else "unresolved")
    details = []
    branch = merged(books,"branch")
    for (arm,action,alternative,source),v in sorted(branch.items()):
        events=v["events"]
        details.append(dict(arm=arm,base_action=action,alternative_action=alternative,source=source,events=events,
                       contribution_bb100=v["signed"]*scale,
                       baseline_net_bb_per_trigger=v["baseline_net"]/(events*BB),
                       alternative_net_bb_per_trigger=v["alternative_net"]/(events*BB),
                       baseline_paid_bb_per_trigger=v["baseline_paid"]/(events*BB),
                       alternative_paid_bb_per_trigger=v["alternative_paid"]/(events*BB)))
    for i,arm in enumerate(ARMS[:20]):
        subset=[v for k,v in branch.items() if k[0]==arm]
        require(sum(v["signed"] for v in subset)==int(delta[i].sum()) and
                sum(v["events"] for v in subset)==int(changed[i].sum()), "decomposed branch gain differs")
    lookup = merged(books,"support")
    usage = {}
    for s in STREETS:
        counts = {k:lookup[s,k]["decisions"] for k in SOURCES}
        total = sum(counts.values())
        usage[s] = dict(decisions=total, by_source=counts,
                        matched_pct=100*counts["matched"]/total if total else None)

    def describe(key):
        totals = merged(books,key)
        require(sum(x["net"] for x in totals.values()) == cash["net"] and
                sum(x["hands"] for x in totals.values()) == hands, "grouped net failed to sum")
        return {k:dict(hands=v["hands"], net_contribution_bb100=scale*v["net"],
                       avg_net_bb_per_group_hand=v["net"]/(v["hands"]*BB)) for k,v in sorted(totals.items())}

    return dict(hands=hands, baseline=base, effects=effects, branch_details=details,
                branches_by_incremental_price=[dict(arm=arm,action=a,original_paid_band=k,
                    events=v["events"],contribution_bb100=v["signed"]*scale)
                    for (arm,a,k),v in sorted(merged(books,"pay_band").items())],
                branches_by_original_terminal=[dict(arm=arm,action=a,terminal=k,events=v["events"],
                    contribution_bb100=v["signed"]*scale, baseline_net_bb_per_hand=v["baseline_net"]/(BB*v["events"]),
                    alternative_net_bb_per_hand=v["alternative_net"]/(BB*v["events"]))
                    for (arm,a,k),v in sorted(merged(books,"branch_terminal").items())],
                support=usage,
                baseline_money_bb100=dict(forced_paid=cash["forced"]*scale,
                    voluntary_paid_by_street={s:cash[s]*scale for s in STREETS},
                    uncalled_returned=cash["refund"]*scale, awards_excluding_refunds=cash["pot_award"]*scale,
                    table_rake_paid_to_house_bb100=cash["rake"]*scale,
                    net=cash["net"]*scale),
                action_frequency_and_money=[dict(street=s,action=a,source=p,decisions=v["decisions"],
                    paid_bb100=v["paid"]*scale) for (s,a,p),v in sorted(merged(books,"action").items())],
                by_street_of_last_table_action=describe("terminal"), by_last_hero_action=describe("last_hero"),
                by_first_hero_allin=describe("allin"))


def compare_stages(early, late):
    count = len(early)
    require(count and len(late)==count, "unpaired training snapshots")
    exposures = 8*count
    change = sum(b.net-a.net for a,b in zip(early,late,strict=True))
    mixed = sum(b.delta-a.delta for a,b in zip(early,late,strict=True))
    return dict(full_hand_net_change=stats(change,exposures),
                intervention_gain_late_minus_early={arm:stats(mixed[i],exposures)
                                                    for i,arm in enumerate(ARMS)})


def evaluate_phase(f, phase, directory, proof, models, family_tests):
    n = f[phase+"_clusters"]
    deck = f[phase+"_deck_seed"]
    stages = {}
    books = {}
    for stage in (500000,1000000):
        current = []
        for seed in SEEDS:
            m = models[seed,stage]
            relative = f"seed-{seed}-{stage}/{phase}.jsonl"
            path = directory/relative
            require(digest(path) == proof["raw_sha256"][relative], "raw data differ from independent verification")
            current.append(collect(path,f,m,phase,n,deck))
        books[stage] = current
        stages[str(stage)] = dict(pooled=score_books(current,family_tests),
                                  by_seed={str(s):score_books([b],family_tests) for s,b in zip(SEEDS,current,strict=True)})
    a,b = books[500000],books[1000000]
    maturation = dict(pooled=compare_stages(a,b), by_seed={str(s):compare_stages([x],[y])
                                      for s,x,y in zip(SEEDS,a,b,strict=True)})
    return dict(clusters=n, deck_seed=deck, stages=stages, maturation=maturation)


def score(freeze, directory, receipt):
    f, proof = read(freeze), read(receipt)
    sealed = digest(freeze)
    require(proof["accepted"] is True and proof["freeze_sha256"] == sealed, "invalid verification receipt")
    require(f["family_tests"]==len(ARMS) and set(f["probes"])==set(SWAP_LABELS)
            and f["fallback"]==list(FALLBACK), "preregistered comparison family differs")
    models = {(m["seed"],m["stage"]):m for m in f["models"]}
    require(set(models) == {(s,t) for s in SEEDS for t in (500000,1000000)}
            and len(f["models"])==len(models) and f["config"]["game"]["bb"]==BB
            and f["config"]["game"]["cap_bb"]==10 and f["config"]["game"]["stacks"]==[40000]*8,
            "wrong seed/stage, units, rules or stacks")
    require(f["fresh_deck_seed"] != f["replay_deck_seed"], "confirmation reuses replay deck")
    trials = {p:evaluate_phase(f,p,directory,proof,models,len(ARMS)) for p in ("replay","fresh")}
    original = trials["replay"]["stages"]["1000000"]["pooled"]["effects"]
    confirmation = trials["fresh"]["stages"]["1000000"]["pooled"]["effects"]
    replicated = {}
    for k in ARMS:
        if original[k]["bb100"]>0 and confirmation[k]["simultaneous_ci95"][0]>0:
            replicated[k] = "beneficial"
        elif original[k]["bb100"]<0 and confirmation[k]["simultaneous_ci95"][1]<0:
            replicated[k] = "harmful"
        else:
            replicated[k] = "unresolved"
    return dict(phases=trials, confirmed_direction_at_1000000=replicated, family_tests=len(ARMS),
                freeze_sha256=sealed, verified_sha256=digest(receipt), raw_sha256=proof["raw_sha256"],
                method="Equal-weight fixed training seeds. Net original BB per 100 of all rotated hands. "
                       "Paired intervals use independent deals, preserving seats and seeds within each deal. "
                       "Positive switch effect means its entire hand earned more than the unmodified strategy. "
                       "Single-switch arms replace at most one eligible sampled Hero action per hand; "
                       "the three fallback arms change the named postflop policy repeatedly through settlement. "
                       "Interventions overlap and gains across arms cannot be added. Within one arm, contribution "
                       "subgroups on the original eligible action add to that arm's effect. Uncalled refunds "
                       "are separated from pot awards. Last-street and last-action partitions describe original "
                       "outcomes; they do not measure gains caused by an action or street. Only pooled fresh "
                       "1M familywise 95% intervals compared to replay direction are confirmatory. Other "
                       "intervals, chip-flow, terminal outcomes, and splits are descriptive.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze","rawdir","receipt","result"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    output = score(args.freeze,args.rawdir,args.receipt)
    with args.result.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(output,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps(output["confirmed_direction_at_1000000"]),flush=True)
