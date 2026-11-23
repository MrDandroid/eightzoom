"""Independent fixed-range action references; no neural or Teacher imports.

River uses exact finite joint-world/action integration and a public-belief Hero
best response. Earlier streets use paired trajectories with a declared fixed
Hero continuation. Neither environment is the unknown historical training pool.
"""
from __future__ import annotations
import itertools
import math
import random
from collections import defaultdict
from verification.action_oracle.math_ref import rank_cards,settle


def terminal_net(state):
    return settle(state.total,state.folded,[[] if state.folded[i] else state.holes[i] for i in range(8)],
                  state.board,state.button,flop_seen=state.street>0)['utilities']


def exact_equity(holes,board):
    known=[c for pair in holes for c in pair]+list(board)
    if len(set(known))!=len(known):raise ValueError('colliding known cards')
    if not 2<=len(holes)<=8 or any(len(pair)!=2 for pair in holes) or len(board) not in (3,4,5):raise ValueError('equity supports2–8 two-card seats on flop/turn/river')
    remaining=[c for c in range(52) if c not in known];equity=[0.]*len(holes);count=0
    for runout in itertools.combinations(remaining,5-len(board)):
        full=list(board)+list(runout);ranks=[rank_cards(list(pair)+full) for pair in holes]
        best=max(ranks);winners=[i for i,r in enumerate(ranks) if r==best]
        for i in winners:equity[i]+=1/len(winners)
        count+=1
    return {'equity':[v/count for v in equity],'runouts':count,'known_cards':len(known),'future_cards_blocked':True}


def response_distribution(state,name):
    """Frozen synthetic rule sees only actor's holes and current public state."""
    menu=state.menu();actor=state.actor
    if name=='station':return [(next(a for a in menu if a['kind']=='call'),1.)]
    call=next(a for a in menu if a['kind']=='call');raises=[a for a in menu if a['kind']=='raise']
    fold=next((a for a in menu if a['kind']=='fold'),None)
    # Made-hand category is public-board plus this actor's own pair, never Hero's.
    if len(state.board)>=3:strength=rank_cards(state.holes[actor]+state.board)[0]
    else:strength=float(state.holes[actor][0]//4==state.holes[actor][1]//4)
    price=min(state.to_call(),state.stacks[actor])/max(1,sum(state.total)+min(state.to_call(),state.stacks[actor]))
    if name=='price_rank':
        continue_p=max(.05,min(.98,.28+.15*strength-.65*price)) if fold else 1.
        raise_p=min(continue_p,.10 if strength>=2 else .015) if raises else 0.
    elif name=='polar':
        continue_p=max(.08,min(.99,.35+.14*strength-.40*price)) if fold else 1.
        raise_p=min(continue_p,.35 if strength>=2 else .10) if raises else 0.
    else:raise ValueError('unknown fixed response mechanism')
    result=[]
    if fold and 1-continue_p>0:result.append((fold,1-continue_p))
    if continue_p-raise_p>0:result.append((call,continue_p-raise_p))
    if raise_p:
        chosen=next((a for a in raises if a['id']==10),raises[-1])
        result.append((chosen,raise_p))
    return result


def _public_key(state):
    return (state.terminal,state.actor,state.street,tuple(state.board),tuple(state.total),tuple(state.paid),
            tuple(state.stacks),tuple(state.folded),tuple(state.acted),state.bet,state.increment,state.raises)


def _validate_worlds(worlds,hero):
    if not worlds:raise ValueError('no joint worlds')
    root=worlds[0]['state']
    if root.terminal or root.actor!=hero:raise ValueError('nonterminal Hero root required')
    key=_public_key(root);own=tuple(root.holes[hero]);menu=root.menu()
    if any(not math.isfinite(w['weight']) or w['weight']<0 for w in worlds) or sum(w['weight'] for w in worlds)<=0:
        raise ValueError('finite nonnegative joint mass required')
    if any(_public_key(w['state'])!=key or tuple(w['state'].holes[hero])!=own or w['state'].menu()!=menu for w in worlds):
        raise ValueError('joint worlds must share public state, Hero cards and menu')


def river_values(worlds,hero,response,extra_actions=None,guard=None,node_limit=200000):
    _validate_worlds(worlds,hero)
    if any(w['state'].street!=3 for w in worlds):raise ValueError('river exact reference requires exposed river')
    if any(w['state'].actor!=hero for w in worlds):raise ValueError('Hero must act at root')
    mass=sum(w['weight'] for w in worlds)
    root=worlds[0]['state'];actions={str(a['id']):a for a in root.menu()}
    actions.update(extra_actions or {})
    nodes=0

    def solve(particles):
        nonlocal nodes
        nodes+=1
        if nodes>node_limit:raise RuntimeError('independent finite-tree node cap reached')
        if guard and nodes%128==0:guard()
        groups=defaultdict(list)
        for p in particles:groups[_public_key(p['state'])].append(p)
        if len(groups)>1:return sum(solve(group) for group in groups.values())
        state=particles[0]['state']
        if state.terminal:return sum(p['weight']*terminal_net(p['state'])[hero]/200 for p in particles)
        if state.actor==hero:
            # Max AFTER summing hidden-world values; no clairvoyant per-world max.
            return max(solve([{'state':apply(p['state'],a),'weight':p['weight']} for p in particles]) for a in state.menu())
        branches=defaultdict(list)
        for p in particles:
            for a,probability in response_distribution(p['state'],response):
                if probability:branches[(a['kind'],a.get('to'))].append({'state':apply(p['state'],a),'weight':p['weight']*probability})
        return sum(solve(branch) for branch in branches.values())

    values={name:solve([{'state':apply(p['state'],a),'weight':p['weight']} for p in worlds])/mass for name,a in actions.items()}
    return values


def apply(state,action):
    clone=state.clone();clone.apply(action);return clone


def paired_rollout_values(worlds,hero,response,samples,seed,extra_actions=None,guard=None):
    """Whole multiway trajectories; Hero check/calls after the root action.

    Joint cards/runouts and seat/street action uniforms are paired over actions.
    This is Q^fixed-continuation, not a best-response value or a Q-training label.
    """
    _validate_worlds(worlds,hero)
    if samples<2:raise ValueError('paired confidence estimates need at least two clusters')
    root=worlds[0]['state'];actions={str(a['id']):a for a in root.menu()};actions.update(extra_actions or {})
    weights=[w['weight'] for w in worlds];values={name:[] for name in actions}
    for trial in range(samples):
        if guard:guard()
        rng=random.Random(seed+trial*0x9e3779b1)
        world=rng.choices(worlds,weights=weights,k=1)[0]['state'].clone()
        visible=world.board;livecards=[c for i in world.live for c in world.holes[i]]
        unseen=[c for c in range(52) if c not in set(visible+livecards)]
        world.fullboard=visible+rng.sample(unseen,5-len(visible))
        for name,a in actions.items():
            state=apply(world,a);ordinals=defaultdict(int);steps=0
            while not state.terminal:
                steps+=1
                if steps>256:raise RuntimeError('reference trajectory failed to terminate')
                if state.actor==hero:chosen={'kind':'call'}
                else:
                    key=(state.actor,state.street);ordinal=ordinals[key];ordinals[key]+=1
                    key_seed=seed+trial*0x9e3779b1+state.actor*971+state.street*37+ordinal*104729
                    ticket=random.Random(key_seed).random();distribution=response_distribution(state,response);chosen=distribution[-1][0]
                    for candidate,probability in distribution:
                        ticket-=probability
                        if ticket<=0:chosen=candidate;break
                state.apply(chosen)
            values[name].append(terminal_net(state)[hero]/200)
    return {'means':{name:sum(v)/len(v) for name,v in values.items()},'paired_terminal_bb':values,'independent_joint_runout_clusters':samples,
            'hero_continuation':'check/call after root; not BR and not a valid numerical Q-target truth'}
