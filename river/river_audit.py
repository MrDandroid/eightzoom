#!/usr/bin/env python3
"""Freeze-first exact audit of closing calls with rake. Standard library only."""
import argparse
import csv
import functools
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = tuple(r + s for r in RANKS for s in SUITS)
BB = 200
BLUFF_WEIGHTS = (0, .15, .35, .6, 1)
ROOT = Path(__file__).resolve().parent

def rank_ids(cards):
    return sorted((2 + RANKS.index(c[0]) for c in cards), reverse=True)

def straight(ranks):
    unique = set(ranks)
    if 14 in unique:
        unique.add(1)
    for hi in range(14, 4, -1):
        if all(x in unique for x in range(hi - 4, hi + 1)):
            return hi
    return 0

def seven(cards):
    rs = rank_ids(cards)
    groups = sorted(((rs.count(r), r) for r in set(rs)), reverse=True)
    flush = next((rank_ids([c for c in cards if c[1] == s]) for s in SUITS
                  if sum(c[1] == s for c in cards) >= 5), [])
    if flush and straight(flush):
        return (8, straight(flush))
    if groups[0][0] == 4:
        return (7, groups[0][1], max(r for r in rs if r != groups[0][1]))
    if groups[0][0] == 3 and groups[1][0] >= 2:
        return (6, groups[0][1], groups[1][1])
    if flush:
        return (5, *flush[:5])
    if straight(rs):
        return (4, straight(rs))
    if groups[0][0] == 3:
        return (3, groups[0][1], *[r for r in rs if r != groups[0][1]][:2])
    pairs = [r for cnt,r in groups if cnt == 2]
    if len(pairs) >= 2:
        return (2,*pairs[:2],max(r for r in rs if r not in pairs[:2]))
    if pairs:
        return (1,pairs[0],*[r for r in rs if r != pairs[0]][:3])
    return (0,*rs[:5])

@functools.lru_cache(maxsize=150000)
def five(cards):
    # Transparent choose-five oracle, independent from the seven-card extractor.
    rs = rank_ids(cards)
    same_suit = len({c[1] for c in cards}) == 1
    ordered = sorted(set(rs), key=lambda r: (rs.count(r),r), reverse=True)
    pattern = tuple(rs.count(r) for r in ordered)
    sequential = 0
    if len(ordered) == 5:
        if rs[0] - rs[-1] == 4: sequential = rs[0]
        if rs == [14,5,4,3,2]: sequential = 5
    if sequential and same_suit: return (8,sequential)
    if pattern == (4,1): return (7,*ordered)
    if pattern == (3,2): return (6,*ordered)
    if same_suit: return (5,*rs)
    if sequential: return (4,sequential)
    if pattern == (3,1,1): return (3,*ordered)
    if pattern == (2,2,1): return (2,*ordered)
    if pattern == (2,1,1,1): return (1,*ordered)
    return (0,*rs)

@functools.lru_cache(maxsize=32)
def board_ranking(board, verify):
    remaining = [c for c in DECK if c not in board]
    values = {}
    for opponent in itertools.combinations(remaining,2):
        cards = board + opponent
        value = seven(cards)
        if verify:
            assert value == max(five(tuple(sorted(f))) for f in itertools.combinations(cards,5)), cards
        values[opponent] = value
    strength = sorted(values.values(),reverse=True)
    assert len(strength) == 1081
    # Include tied boundary ranks for ceil(.15*n) strongest and ceil(.30*n) weakest.
    return values, strength[(len(strength)*15+99)//100-1], strength[-((len(strength)*30+99)//100)]

def query(row):
    depth,pre,f,t,actor = (int(row[k]) for k in ("depth","pre","flop","turn","hero_seat"))
    actions = ["fold"]*6 + (["call","check"] if pre == 2 else [pre,"call"])
    for bet in (f,t): actions += ["check","check"] if bet == 0 else [bet,"call"]
    if actor == 2: actions += ["check"]
    cost = depth-pre-f-t
    assert cost > 0
    actions += [cost]
    return dict(id=row['case'],hero=actor,hole=row['hole'].split(),board=row['board'].split(),
                stacks_bb=[depth]*8,actions=actions)

def exact(row, verify):
    board, hole = tuple(row['board'].split()), tuple(row['hole'].split())
    assert len(set(board+hole)) == 7
    val, high, low = board_ranking(board,verify)
    hero = seven(board+hole)
    counts = [0,0,0]
    depth,pre,f,t,actor = (int(row[k]) for k in ("depth","pre","flop","turn","hero_seat"))
    cost = (depth-pre-f-t)*BB
    final = int((2*depth+0.5)*BB)
    rake = min(final*5//100,5*BB)
    distributable = final-rake
    split = distributable//2 + (distributable%2 if actor==2 else 0)
    results = [-cost,split-cost,distributable-cost]
    values = {key:[] for key in ('all','value','bluff')}
    for pair,rank in val.items():
        if any(c in hole for c in pair): continue
        result = 2 if hero>rank else int(hero==rank)
        counts[result] += 1
        delta = results[result]/BB
        values['all'].append(delta)
        if rank >= high: values['value'].append(delta)
        elif rank <= low: values['bluff'].append(delta)
    assert len(values['all']) == 990
    avg = {k:sum(a)/len(a) if a else None for k,a in values.items()}
    v,b = avg['value'],avg['bluff']
    threshold = None
    mixed = {}
    if v is not None and b is not None:
        for x in BLUFF_WEIGHTS: mixed[str(x)] = (1-x)*v + x*b
        if v != b and min(v,b) <= 0 <= max(v,b):
            threshold = -v/(b-v)
    least,most = min(values['all']),max(values['all'])
    hard = 'call' if least>0 else 'fold' if most<0 else None
    return dict(cost_bb=cost/BB,pot_before_call_bb=(final-cost)/BB,rake_if_call_bb=rake/BB,
                net_on_call_bb=distributable/BB,call_equity_threshold=cost/distributable,
                win=counts[2],tie=counts[1],loss=counts[0],min_call_delta_bb=least,max_call_delta_bb=most,
                exact_for_all_ranges=hard,uniform_call_delta_bb=avg['all'],value_combo_n=len(values['value']),
                bluff_combo_n=len(values['bluff']),value_call_delta_bb=v,bluff_call_delta_bb=b,
                mixed_call_delta_bb=mixed,breakeven_bluff_fraction=threshold,
                mixed_sign_reversal=bool(mixed and min(mixed.values())<0<max(mixed.values())))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',default=os.getenv('PROBE','zoom8probe'))
    parser.add_argument('--model',default=os.getenv('MODEL','zoom8-mix-trained.nrm'))
    parser.add_argument('--phase',choices=['primary','reserved','all'],default='primary')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verify-ranks',action='store_true',help='Cross-check every 7-card rank with independent choose-five evaluator')
    parser.add_argument('--oracle-only',action='store_true')
    parser.add_argument('--exact-river-guard',action='store_true',help='Score optional dominance guard alongside returned original action')
    args=parser.parse_args()
    with (ROOT/'frozen.tsv').open() as fp: rows=list(csv.DictReader(fp,delimiter='\t'))
    rows=[r for r in rows if args.phase=='all' or r['set']==args.phase]
    queries=[query(r) for r in rows]
    results={r['case']:exact(r,args.verify_ranks) for r in rows}
    if not args.oracle_only:
        cmd=[args.probe,args.model]
        if args.exact_river_guard: cmd.append('--exact-river-guard')
        run=subprocess.run(cmd,input=''.join(json.dumps(q)+'\n' for q in queries),capture_output=True,text=True,check=True)
        actual={r['id']:r for r in map(json.loads,run.stdout.splitlines())}
        assert len(actual)==len(rows),run.stdout
        for k,r in results.items():
            d=actual[k]
            assert 'error' not in d and d['action'] in ('call','fold'),d
            assert abs(r['cost_bb']-d['cost_bb'])<1e-8 and abs(r['pot_before_call_bb']-d['pot_bb'])<1e-8,(r,d)
            r['model_action']=d['action'];r['model_source']=d['source']
            r['hard_mistake']=bool(r['exact_for_all_ranges'] and r['exact_for_all_ranges'] != d['action'])
            if args.exact_river_guard:
                base = d['base_action']
                assert base in ('call','fold'), d
                r['base_action'] = base
                r['changed'] = base != d['action']
                r['conditional_action_changed'] = bool(r['changed'] and not r['exact_for_all_ranges'])
    payload=dict(phase=args.phase,guard=bool(args.exact_river_guard),model_sha256=hashlib.sha256(Path(args.model).read_bytes()).hexdigest() if not args.oracle_only else None,
                 manifest_sha256=hashlib.sha256((ROOT/'frozen.tsv').read_bytes()).hexdigest(),rows=results)
    args.output.write_text(json.dumps(payload,indent=2)+'\n')
    for k,r in results.items():
        print(k,r.get('model_action'),r['exact_for_all_ranges'],r['min_call_delta_bb'],r['max_call_delta_bb'],r['mixed_sign_reversal'],r.get('hard_mistake'))
if __name__=='__main__': main()
