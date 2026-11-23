"""CPU neural NFSP diagnostics. Exact evaluators are independent of this learner.

Each player's mode is drawn once per episode. Replay includes both modes;
uniform reservoir stores sampled own actions only in BR mode (including epsilon
exploration). Average NN learns cross entropy. Double DQN learns terminal chip
returns and nonterminal own-decision transitions with gamma=1.
"""
from __future__ import annotations
import argparse
from collections import deque
import importlib.util
import itertools
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

def masked_probs(logits, legal):
    legal=np.asarray(legal,dtype=bool)
    if not legal.any(): raise ValueError('no legal actions')
    logits=np.where(legal,np.asarray(logits,dtype=np.float64),-np.inf)
    e=np.exp(logits-np.max(logits)); return e/e.sum()

class Reservoir:
    def __init__(self, capacity, rng): self.capacity=capacity; self.rng=rng; self.seen=0; self.data=[]
    def add(self, item):
        self.seen+=1
        if len(self.data)<self.capacity: self.data.append(item)
        else:
            j=int(self.rng.integers(self.seen))
            if j<self.capacity: self.data[j]=item

def kuhn_observation(player, own_card, history):
    histories=('', 'pb') if player==0 else ('p','b')
    if player not in (0,1) or own_card not in (0,1,2) or history not in histories:
        raise ValueError('invalid own information set')
    return own_card*2+histories.index(history)

def kuhn_episode(cards, choose):
    h=''; decisions=[[],[]]
    while h not in ('pp','bb','pbb','bp','pbp'):
        p=len(h)%2; s=kuhn_observation(p,cards[p],h); a=int(choose(p,s))
        if a not in (0,1): raise ValueError('illegal action')
        decisions[p].append((s,a)); h+='p' if a==0 else 'b'
    win=1. if cards[0]>cards[1] else -1.
    v=win if h=='pp' else 2*win if h in ('bb','pbb') else 1. if h=='bp' else -1.
    rewards=[v,-v]; traces=[[],[]]
    for p in range(2):
        for j,(s,a) in enumerate(decisions[p]):
            done=j==len(decisions[p])-1
            traces[p].append((s,a,rewards[p] if done else 0.,0 if done else decisions[p][j+1][0],done))
    return traces,rewards

class Agent:
    def __init__(self, states, actions, rng, reservoir_size, replay_size=50000):
        self.states=states; self.actions=actions; self.rng=rng
        def network(): return nn.Sequential(nn.Linear(states,32),nn.ReLU(),nn.Linear(32,actions))
        self.q=network(); self.target=network(); self.target.load_state_dict(self.q.state_dict()); self.avg=network()
        # Uniform initial average is an honest known-answer baseline.
        self.random_initial_avg = torch.softmax(self.avg(torch.eye(states)),dim=1).detach().numpy().tolist()
        nn.init.zeros_(self.avg[-1].weight); nn.init.zeros_(self.avg[-1].bias)
        self.qopt=torch.optim.Adam(self.q.parameters(),lr=.002)
        self.aopt=torch.optim.Adam(self.avg.parameters(),lr=.001)
        self.replay=deque(maxlen=replay_size); self.average=Reservoir(reservoir_size,rng)
        self.eye=torch.eye(states); self.updates=0; self.sl_updates=0
        self.initial_q=torch.cat([p.detach().flatten() for p in self.q.parameters()]).clone()
        self.initial_avg=torch.cat([p.detach().flatten() for p in self.avg.parameters()]).clone()
        self.last_losses={}; self.rl_seen=0
    def tables(self,epsilon):
        with torch.no_grad():
            avg=torch.softmax(self.avg(self.eye),dim=1).numpy().astype(np.float64)
            greedy=self.q(self.eye).argmax(1).numpy()
        avg/=avg.sum(1,keepdims=True)
        br=np.full_like(avg,epsilon/self.actions); br[np.arange(self.states),greedy]+=1-epsilon
        return avg,br
    def train(self,batch=128):
        if len(self.replay)>=batch:
            ids=self.rng.integers(len(self.replay),size=batch)
            data=np.asarray([self.replay[i] for i in ids])
            s=torch.as_tensor(data[:,0],dtype=torch.long); a=torch.as_tensor(data[:,1],dtype=torch.long)
            r=torch.as_tensor(data[:,2],dtype=torch.float32); ns=torch.as_tensor(data[:,3],dtype=torch.long)
            d=torch.as_tensor(data[:,4],dtype=torch.float32)
            with torch.no_grad():
                na=self.q(self.eye[ns]).argmax(1)
                target=r+(1-d)*self.target(self.eye[ns]).gather(1,na[:,None]).squeeze(1)
            loss=nn.functional.smooth_l1_loss(self.q(self.eye[s]).gather(1,a[:,None]).squeeze(1),target)
            self.qopt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.q.parameters(),5.); self.qopt.step()
            self.updates+=1; self.last_losses['rl']=float(loss.detach())
            if self.updates%100==0: self.target.load_state_dict(self.q.state_dict())
        if len(self.average.data)>=batch:
            data=np.asarray([self.average.data[i] for i in self.rng.integers(len(self.average.data),size=batch)])
            loss=nn.functional.cross_entropy(self.avg(self.eye[data[:,0]]),torch.as_tensor(data[:,1],dtype=torch.long))
            self.aopt.zero_grad(); loss.backward(); self.aopt.step(); self.sl_updates+=1
            self.last_losses['sl']=float(loss.detach())
    def counts(self):
        q=torch.cat([p.detach().flatten() for p in self.q.parameters()]); a=torch.cat([p.detach().flatten() for p in self.avg.parameters()])
        return dict(rl_transitions_seen=self.rl_seen,replay_size=len(self.replay),br_reservoir_seen=self.average.seen,
                    reservoir_size=len(self.average.data),rl_updates=self.updates,sl_updates=self.sl_updates,
                    q_parameter_l2_change=float(torch.linalg.vector_norm(q-self.initial_q)),
                    average_parameter_l2_change=float(torch.linalg.vector_norm(a-self.initial_avg)),last_losses=self.last_losses)

class NFSP:
    def __init__(self, players, states, actions, seed, eta=.1, reservoir_size=50000, replay_size=50000):
        torch.manual_seed(seed); self.rng=np.random.default_rng(seed); self.eta=eta
        self.agents=[Agent(states,actions,self.rng,reservoir_size,replay_size) for _ in range(players)]
    def sample_modes(self,n): return self.rng.random((n,len(self.agents)))<self.eta
    def ingest(self,traces,modes):
        for p,transitions in enumerate(traces):
            agent=self.agents[p]
            for t in transitions:
                agent.replay.append(t); agent.rl_seen+=1
                if modes[p]: agent.average.add((t[0],t[1]))
    def train(self,updates):
        for _ in range(updates):
            for agent in self.agents: agent.train()

def references():
    path=Path(__file__).resolve().parents[1]/'experiments/neural-multiway-v1/references.py'
    spec=importlib.util.spec_from_file_location('independent_refs',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def evaluate(learner,game,ref):
    tables=[a.tables(0)[0] for a in learner.agents]
    if game=='kuhn':
        profile=[{k:tables[p][kuhn_observation(p,*k)].tolist() for k in ref.kuhn_infosets(p)} for p in range(2)]
        result=ref.kuhn_metrics(profile)
        result['profile']=[{str(k):v for k,v in row.items()} for row in profile]
    else:
        profile=[a[0].tolist() for a in tables]
        payoff=getattr(ref,game)(); result=ref.normal_form_metrics(payoff,profile,constant_sum=game!='three_player_coordination'); result['profile']=profile
    components=[]
    for p,agent in enumerate(learner.agents):
        with torch.no_grad(): q=agent.q(agent.eye).numpy().astype(float)
        greedy=q.argmax(1)
        counts=np.zeros_like(q)
        for state,action in agent.average.data: counts[state,action]+=1
        visited=counts.sum(1)>0
        empirical=counts/np.maximum(counts.sum(1,keepdims=True),1)
        diagnostic=dict(q_values=q.tolist(),q_greedy=greedy.tolist(),
                        reservoir_action_counts=counts.tolist(),reservoir_empirical_profile=empirical.tolist(),
                        sl_mean_absolute_error=float(np.abs(tables[p][visited]-empirical[visited]).mean()) if visited.any() else None)
        if game=='kuhn':
            response=[dict(row) for row in profile]
            response[p]={k:[float(a==greedy[kuhn_observation(p,*k)]) for a in range(2)] for k in ref.kuhn_infosets(p)}
            response_value=ref.kuhn_value(response)[p]
        else:
            response=[list(row) for row in profile]
            response[p]=[float(a==greedy[0]) for a in range(agent.actions)]
            response_value=ref.normal_form_metrics(payoff,response)['on_policy_values'][p]
            diagnostic['exact_action_values_vs_average']=result['action_values'][p]
            behavior=[]
            for j,other in enumerate(learner.agents):
                avg,br=other.tables(.05)
                behavior.append(((1-learner.eta)*avg[0]+learner.eta*br[0]).tolist())
            behavior_metrics=ref.normal_form_metrics(payoff,behavior)
            diagnostic['exact_action_values_vs_behavior']=behavior_metrics['action_values'][p]
            diagnostic['greedy_regret_vs_behavior']=max(behavior_metrics['action_values'][p])-behavior_metrics['action_values'][p][greedy[0]]
        diagnostic['q_greedy_response_value']=response_value
        diagnostic['exact_br_value']=result['best_response_values'][p]
        diagnostic['q_greedy_response_gap']=result['best_response_values'][p]-response_value
        components.append(diagnostic)
    result['components']=components
    return result

def run(game,seed,episodes,chunk=128,updates=4,replay_size=50000):
    ref=references(); players=3 if game=='three_player_coordination' else 2; actions=3 if game=='rock_paper_scissors' else 2
    learner=NFSP(players,6 if game=='kuhn' else 1,actions,seed,replay_size=replay_size)
    random_tables=[np.asarray(a.random_initial_avg,dtype=float) for a in learner.agents]
    random_tables=[x/x.sum(1,keepdims=True) for x in random_tables]
    if game=='kuhn':
        random_profile=[{k:random_tables[p][kuhn_observation(p,*k)].tolist() for k in ref.kuhn_infosets(p)} for p in range(players)]
        random_metrics=ref.kuhn_metrics(random_profile)
    else:
        random_metrics=ref.normal_form_metrics(getattr(ref,game)(),[x[0].tolist() for x in random_tables],constant_sum=players==2)
    start=time.perf_counter(); curve=[dict(episodes=0,elapsed_seconds=0,**evaluate(learner,game,ref))]
    payoff=None if game=='kuhn' else getattr(ref,game)()
    deals=list(itertools.permutations(range(3),2))
    every=max(chunk,episodes//10)
    for offset in range(0,episodes,chunk):
        n=min(chunk,episodes-offset); epsilon=max(.05,.2*(1-(offset/episodes)))
        tables=[a.tables(epsilon) for a in learner.agents]; modes=learner.sample_modes(n)
        for j in range(n):
            def choose(p,s): return learner.rng.choice(actions,p=tables[p][int(modes[j,p])][s])
            if game=='kuhn': traces,_=kuhn_episode(deals[int(learner.rng.integers(6))],choose)
            else:
                joint=tuple(choose(p,0) for p in range(players)); rewards=payoff[joint]
                traces=[[(0,joint[p],float(rewards[p]),0,True)] for p in range(players)]
            learner.ingest(traces,modes[j])
        learner.train(updates)
        count=offset+n
        if count//every>offset//every or count==episodes:
            curve.append(dict(episodes=count,elapsed_seconds=time.perf_counter()-start,**evaluate(learner,game,ref)))
    return dict(game=game,seed=seed,config=dict(episodes=episodes,chunk=chunk,updates_per_chunk=updates,replay_size=replay_size,reservoir_size=50000,eta=.1,epsilon_start=.2,epsilon_final=.05,
                network='onehot own-infoset -> Linear32 ReLU LinearActions',algorithm='episodic NFSP; Double DQN; CE average; uniform BR-only reservoir',device='cpu',torch_threads=torch.get_num_threads(),torch_version=torch.__version__),
                elapsed_seconds=time.perf_counter()-start,initial_random_average_profiles=[a.random_initial_avg for a in learner.agents],initial_random_average_metrics=random_metrics,counts=[a.counts() for a in learner.agents],curve=curve)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--episodes',type=int,default=50000); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--games',nargs='+',default=['matching_pennies','rock_paper_scissors','kuhn','three_player_coordination']); p.add_argument('--output',type=Path,required=True); p.add_argument('--updates',type=int,default=4); p.add_argument('--replay-size',type=int,default=50000)
    args=p.parse_args(); torch.set_num_threads(2); args.output.parent.mkdir(parents=True,exist_ok=True)
    results=dict(scope='Actual neural NFSP toy diagnostics; not proof of full-poker convergence',runs=[])
    for game in args.games:
        for seed in args.seeds:
            result=run(game,seed,args.episodes,updates=args.updates,replay_size=args.replay_size); results['runs'].append(result)
            args.output.write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
            print(json.dumps(dict(game=game,seed=seed,seconds=result['elapsed_seconds'],initial=result['curve'][0]['nash_conv'],final=result['curve'][-1]['nash_conv'])),flush=True)

if __name__=='__main__': main()
