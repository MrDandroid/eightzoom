"""Describe the locked opposition using only the fixed development ledger and its public transcripts."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "generated" / HERE.name
sys.path.insert(0,str(EXP / "zoom8-mixed-holdout-v1"))
import reference as ref


def main(stage):
    schedule = json.loads((DATA/"dev.json").read_bytes())
    spec = json.loads((EXP/"generated/mixed-v3-desktop-16m-review-v1/selfmatch/late-11.json").read_bytes())
    out = {}
    for path in sorted((DATA/stage).glob("seed-*/hands.jsonl")):
        with path.open("rb") as stream:
            for line in stream:
                r=json.loads(line)
                c=out.setdefault(r["source"],Counter())
                c["development_complete_hands"]+=1
                c["river_eligible_B"]+=int(r["b_river_count"]>0)
                c["turn_eligible_C"]+=int(r["c_turn_count"]>0)
                if r["cluster"]>=32:
                    continue
                trace=r["audit_a_path"]
                deck=ref.deck(schedule["deck_seed"],r["cluster"])
                st=ref.state_ref.State(deck,7,schedule["stacks"][r["cluster"]])
                entered,raised=set(),set()
                for action_index in trace:
                    actor=st.actor
                    opt=ref.menu(st,spec["sizing"])[action_index]
                    if actor!=r["hero"]:
                        call=st.to_call()
                        if st.street==0:
                            if opt["kind"]=="raise" or (opt["kind"]=="call" and call>0):
                                entered.add(actor)
                            if opt["kind"]=="raise":raised.add(actor)
                        else:
                            c["postflop_actions"]+=1
                            c["postflop_bets_or_raises"]+=int(opt["kind"]=="raise")
                            c["postflop_faced_bet"]+=int(call>0)
                            c["postflop_fold_facing_bet"]+=int(call>0 and opt["kind"]=="fold")
                    st.apply(opt)
                if not st.terminal:raise ValueError("incomplete A-arm transcript")
                c["audited_A_hands"]+=1
                c["audited_nonhero_seat_hands"]+=7
                c["voluntarily_put_chips_in_preflop"]+=len(entered)
                c["raised_preflop"]+=len(raised)
    for name,c in out.items():
        if not c["turn_eligible_C"] or not c["river_eligible_B"]:
            raise ValueError(name+" lacked a natural qualifying street in the development schedule")
        c["vpip_fraction"]=c["voluntarily_put_chips_in_preflop"]/c["audited_nonhero_seat_hands"]
        c["pfr_fraction"]=c["raised_preflop"]/c["audited_nonhero_seat_hands"]
        c["postflop_bet_or_raise_fraction"]=c["postflop_bets_or_raises"]/c["postflop_actions"]
    (DATA/"opponent-development-profile.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dev_stage")
    main(p.parse_args().dev_stage)
