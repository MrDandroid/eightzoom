"""Standalone independent JSON action-value calculator, with no model imports.

Input: {replay:{deck,button,stacks?,actions}, joint_worlds:[{holes:{seat:[a,b]},weight}],
response:'station'|'price_rank'|'polar', mode:'river'|'paired', samples?:128, seed?:1}.
Joint worlds are supplied directly: arbitrary card/action correlations are kept.
"""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time
from verification.action_oracle.state_ref import State
from verification.action_oracle.oracle_core import river_values,paired_rollout_values


def calculate(document,max_seconds=30):
    if not math.isfinite(max_seconds) or not 0<max_seconds<=7200:raise ValueError('time limit must be in(0,7200]seconds')
    started=time.monotonic();deadline=started+max_seconds
    def guard():
        if time.monotonic()>=deadline:raise TimeoutError('Independent calculator time limit reached')
    replay=document['replay'];root=State(replay['deck'],replay['button'],replay.get('stacks',[20000]*8))
    for action in replay.get('actions',[]):
        if action['kind']=='fold' and root.to_call()==0:raise ValueError('Fold when checking is free is not a legal policy action')
        root.apply(action)
    hero=root.actor;worlds=[]
    for row in document['joint_worlds']:
        supplied={int(i) for i in row['holes']}
        if not (set(root.live)-{hero}).issubset(supplied):raise ValueError('Every live opponent requires an explicit conditional pair in every joint world')
        if any(len(pair)!=2 for pair in row['holes'].values()):raise ValueError('Each joint hand must contain exactly two cards')
        if not supplied.issubset(set(root.live)):raise ValueError('World must not supply unobserved folded hands as blockers')
        s=root.clone()
        for seat,pair in row['holes'].items():s.holes[int(seat)]=list(pair)
        known=[c for i in s.live for c in s.holes[i]]+s.board
        if len(set(known))!=len(known) or any(type(c) is not int or not 0<=c<52 for c in known):raise ValueError('Joint world has colliding or invalid visible/live cards')
        if s.holes[hero]!=root.holes[hero]:raise ValueError('Hero private cards must be fixed')
        worlds.append({'state':s,'weight':float(row['weight'])})
    mode=document.get('mode','river');response=document.get('response','station')
    if mode=='river':result={'means_bb':river_values(worlds,hero,response,guard=guard),'method':'exact public-belief finite-menu BR to declared joint worlds'}
    elif mode=='paired':result=paired_rollout_values(worlds,hero,response,document.get('samples',128),document.get('seed',1),guard=guard)
    else:raise ValueError('mode must be river or paired')
    return {'result':result,'wall_seconds':time.monotonic()-started,'complete':True,'hero':hero,'units':'originalBB=200 integer ticks',
            'limits':'Declared ranges and continuation only; not a real-player oracle or Nash guarantee. Root-folded hands are unobserved and marginalized; exposed dead cards unsupported.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--max-seconds',type=float,default=30)
    args=p.parse_args()
    if not 0<args.max_seconds<=7200:raise ValueError('time limit must be in(0,7200]seconds')
    if args.output.exists():raise FileExistsError(args.output)
    result=calculate(json.loads(args.input.read_text(encoding='utf-8-sig')),args.max_seconds)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':main()
