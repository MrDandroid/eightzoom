"""Recover the immediate opponent reply on each played branch using the archived deals and action tickets."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SRC = EXP / "generated/zoom8-mixed-v3-turn-search-10s-v1"
OUT = EXP / "generated" / HERE.name
sys.path.insert(0, str(EXP / "zoom8-mixed-holdout-v1"))
import reference as ref

FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
NO_REPLY = {"hand_ended", "street_closed"}
RANKS = ("high_card","one_pair","two_pair","three_kind","straight","flush","full_house","four_kind","straight_flush")
CAP = (4,14,40,90,200,200,200,200,200)


def check(p, msg):
    if not p:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def fold_change(a,b):
    if a == b == "fold":
        return "both_fold"
    if a == "fold":
        return "fold_to_no_new_reply" if b in NO_REPLY else "fold_to_continue"
    if b == "fold":
        return "no_previous_reply_to_fold" if a in NO_REPLY else "continue_to_fold"
    return "neither_folds"


def name(st,action):
    if action["kind"] == "raise":
        return "raise" if st.to_call() else "bet"
    if action["kind"] == "call":
        return "call" if st.to_call() else "check"
    return "fold"


def offered(st, action):
    if action["kind"] != "raise":
        return None
    v = next(p for p in st.live if p != st.actor)
    price = action["to"] - st.paid[v]
    return {"ticks_to":action["to"],"opponent_cost_ticks":price,
            "effective_allin":price>=st.stacks[v] or action["to"]==st.paid[st.actor]+st.stacks[st.actor]}


def branch(row, arm, d, st, ordinals, schedule, sizing):
    field = FIELDS.index(row["source"])
    hero = row["hero"]
    opts = ref.menu(st,sizing)
    idx = d["direct" if arm == "a" else "chosen"]
    move = opts[idx]
    original = st.clone()
    offer = offered(original,move)
    share = None
    observed = row.get(f"audit_{arm}_path")
    prefix = d["public_path"]
    if observed is not None:
        check(observed[:len(prefix)+1] == prefix + [idx], "first switch does not match recorded path")
    st.apply(move)
    checked = False
    opponent = {}
    if st.terminal:
        reply = "hand_ended"
    elif st.street != 2:
        reply = "street_closed"
    else:
        v = st.actor
        check(v != hero and len(st.live) == 2,"expected immediate river or HU opponent response")
        menu = ref.menu(st,sizing)
        coin = ref.draw(schedule["deck_seed"],row["cluster"],field,hero,v,2,ordinals[v,2])
        idx_next = ref.opponent(field,st,menu,coin)
        reply = name(st,menu[idx_next])
        if observed is not None:
            check(observed[len(prefix)+1] == idx_next, "immediate reply differs from recorded path")
            checked = True
        cat = ref.math_ref.rank_cards((*st.holes[v],*st.board))[0]
        opponent = dict(turn_category=RANKS[cat],cost_ticks=st.to_call(),
                        pot_ticks=sum(st.total),committed_ticks=st.total[v])
        if field==1:
            remaining = max(0,200*CAP[cat]-st.total[v])
            check((st.to_call()>remaining)==(reply=="fold"), "budget decision inconsistent")
            opponent.update(remaining_budget_ticks=remaining)
        elif field==0:
            q = (.18,.43,.62,.76,.85,.90,.96,.99,1.)[cat]
            threshold = .30+.60*st.to_call()/(sum(st.total)+st.to_call())
            check((bool(st.to_call()) and q<threshold)==(reply=="fold"), "rank/price decision inconsistent")
            opponent.update(category_value=q, price_threshold=threshold)
        st.apply(menu[idx_next])
    if st.terminal:
        pay = ref.math_ref.settle(st.total,st.folded,st.holes,st.fullboard,7,500,2000,False,True)
        check(pay["utilities"][hero]==row[f"{arm}_ticks"] and pay["rake"]==row[f"{arm}_rake_ticks"],
              "terminal net/rake mismatch after immediate reply")
        share = "fold" if len(st.live)==1 else "showdown"
    return dict(action=name(original,move), offer=offer, reply=reply, reply_detail=opponent,
                compared_native_reply=checked, terminal_verified=share)


def analyse(row,d,schedule,sizing):
    hero, c = row["hero"], row["cluster"]
    st = ref.state_ref.State(ref.deck(schedule["deck_seed"],c),7,schedule["stacks"][c])
    ordinals = Counter()
    for idx in d["public_path"]:
        opts = ref.menu(st,sizing)
        check(not st.terminal and 0<=idx<len(opts),"invalid original history")
        ordinals[st.actor,st.street] += 1
        st.apply(opts[idx])
    check(st.actor==hero and st.street==2 and len(st.live)==2 and all(st.stacks[p]>0 for p in st.live),
          "ineligible first switch")
    check(list(st.board)==d["board"] and list(st.holes[hero])==d["hole"] and sum(st.total)==d["pot_ticks"]
          and st.to_call()==d["call_ticks"],"recorded observed state differs")
    a,b=(branch(row,arm,d,st.clone(),ordinals,schedule,sizing) for arm in ("a","b"))
    return {**{k:row[k] for k in ("cluster","seed","hero","source","a_ticks","b_ticks")},
            "switch_ordinal":d["ordinal"], "a":a, "b":b, "fold_change":fold_change(a["reply"],b["reply"]),
            "complete_path_available":"audit_a_path" in row}


def group(items,key,den):
    rows = defaultdict(list)
    for r in items:
        rows[key(r)].append(r)
    return {name:dict(hands=len(group), gain_ticks=sum(r["b_ticks"]-r["a_ticks"] for r in group),
                      contribution_bb100=sum(r["b_ticks"]-r["a_ticks"] for r in group)/(2*den))
            for name,group in sorted(rows.items())}


def run():
    schedule = read(SRC/"confirm.json")
    sizing = read(EXP/"generated/mixed-v3-desktop-16m-review-v1/selfmatch/late-11.json")["sizing"]
    score = read(SRC/"confirm-score.json")
    for r in score["raw"]:
        path = SRC/"confirm-runs"/r["path"]
        with path.open("rb") as f:
            check(hashlib.file_digest(f,"sha256").hexdigest()==r["sha256"], "archive hash mismatch")
    witnesses = []
    field_hands, all_deltas = Counter(), Counter()
    for seed in (11,22,33):
        root = SRC/"confirm-runs"/f"seed-{seed}"
        first = {}
        for d in rows(root/"decisions.jsonl"):
            if d["chosen"] != d["direct"]:
                k = (d["cluster"],d["source"],d["hero"])
                if k not in first or d["ordinal"]<first[k]["ordinal"]:
                    first[k]=d
        for r in rows(root/"hands.jsonl"):
            source=r["source"]
            field_hands[source]+=1
            delta=r["b_ticks"]-r["a_ticks"]
            all_deltas[source]+=delta
            d=first.pop((r["cluster"],source,r["hero"]),None)
            if d is None:
                check(delta==0,"payoff change without a turn action switch")
            else:
                witnesses.append(analyse(r,d,schedule,sizing))
        check(not first,"decision without hand")
    report={}
    for field in FIELDS:
        ws=[r for r in witnesses if r["source"]==field]
        den=field_hands[field]
        check(sum(r["b_ticks"]-r["a_ticks"] for r in ws)==all_deltas[field],"incomplete attribution")
        def reaction(r):
            return f'{r["a"]["reply"]}->{r["b"]["reply"]}'
        def transition(r):
            return f'{r["a"]["action"]}->{r["b"]["action"]}'
        open_bets = [r for r in ws if transition(r)=="check->bet"]
        def showdown_class(r):
            return r["b"]["reply"]+" / "+r["b"]["reply_detail"]["turn_category"]
        report[field] = dict(paired_hands=den, switched_hands=len(ws), gain_bb100=all_deltas[field]/(2*den),
            verified_path_pairs=sum(r["complete_path_available"] for r in ws),
            audited_native_replies=sum(r[arm]["compared_native_reply"] for r in ws for arm in ("a","b")),
            independently_verified_terminal_ledgers=sum(r[arm]["terminal_verified"] is not None for r in ws for arm in ("a","b")),
            by_transition=group(ws,transition,den),by_fold_change=group(ws,lambda r:r["fold_change"],den),
            by_reply_pair=group(ws,reaction,den),by_b_reply=group(ws,lambda r:r["b"]["reply"],den),
            check_to_bet_actual_replies=group(open_bets,lambda r:r["b"]["reply"],den),
            check_to_bet_opponent_visible_categories=group(open_bets,showdown_class,den),
            transition_by_folds=group(ws,lambda r:transition(r)+" / "+r["fold_change"],den))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"response-witnesses.jsonl").open("w",encoding="utf8",newline="\n") as f:
        for r in witnesses:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
    result = dict(meaning="Observed complete-hand paired gains grouped by first turn action switch and the opponent's immediate same-street reply; script, archived deck and actor action-ticket replay. A closed street does not count as a fold or a call. Payoffs include all later decisions.", fields=report)
    (OUT/"responses.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    for field,r in report.items():
        print(field,r["switched_hands"],r["verified_path_pairs"],r["audited_native_replies"],r["independently_verified_terminal_ledgers"],r["by_fold_change"])


if __name__=="__main__":
    run()
