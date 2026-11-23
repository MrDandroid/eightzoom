"""NFSP update primitives. Terminal net BB is the only game reward.

Double DQN is the documented best-response approximation; this is not Deep CFR.
No poker baseline is imported, queried for labels, or used as a fallback.
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
import random
import numpy as np
import torch
from torch.nn import functional as F
from neural_multiway.model import Network,PackedObservation,batch_observations,masked_probabilities


class Reservoir:
    """Algorithm R: uniform over the supplied BR behavior sample stream."""
    def __init__(self,capacity,seed):
        if capacity<=0: raise ValueError("capacity must be positive")
        self.capacity=capacity;self.items=[];self.seen=0;self.rng=random.Random(seed)

    def add(self,item):
        self.seen+=1
        if len(self.items)<self.capacity:self.items.append(item)
        else:
            index=self.rng.randrange(self.seen)
            if index<self.capacity:self.items[index]=item

    def sample(self,count): return self.rng.sample(self.items,min(count,len(self.items)))
    def state(self): return {"capacity":self.capacity,"items":self.items,"seen":self.seen,"rng":self.rng.getstate()}
    @classmethod
    def from_state(cls,state):
        value=cls(state["capacity"],0);value.items=state["items"];value.seen=state["seen"];value.rng.setstate(state["rng"]);return value


@dataclass
class Transition:
    state:PackedObservation
    action:int
    reward:float
    next_state:PackedObservation|None
    behavior_stage:int=0


def masked_double_q_target(reward,terminal,online_next,target_next,next_mask):
    if torch.any((~terminal)&(~next_mask.any(dim=1))): raise ValueError("nonterminal next state has no legal actions")
    safe=next_mask.clone();safe[terminal,0]=True
    action=online_next.masked_fill(~safe,-torch.inf).argmax(1)
    continuation=target_next.gather(1,action[:,None]).squeeze(1)
    return torch.where(terminal,reward,reward+continuation).detach()


class Learner:
    def __init__(self,config,seed,device):
        self.config=dict(config);self.seed=seed;self.device=device
        random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
        self.q=Network().to(device);self.average=Network().to(device)
        self.target=copy.deepcopy(self.q).to(device).eval()
        self.q_optimizer=torch.optim.Adam(self.q.parameters(),lr=config["q_lr"])
        self.average_optimizer=torch.optim.Adam(self.average.parameters(),lr=config["average_lr"])
        self.replay=deque(maxlen=config["replay_capacity"])
        self.reservoir=Reservoir(config["reservoir_capacity"],seed^0x9A33)
        self.sampler=random.Random(seed^0x1F31)
        self.samples=0;self.hands=0;self.q_updates=0;self.average_updates=0;self.rollouts=0
        self.street_samples=[0]*4;self.position_samples=[0]*8

    def add(self,row):
        state=PackedObservation.pack(row["state"])
        transition=Transition(state,int(row["action"]),float(row["reward"]),
                              None if row["next"] is None else PackedObservation.pack(row["next"]),int(row.get("behavior_stage",self.samples)))
        if not 0<=transition.action<13 or state.global_features[20+transition.action]<.5:
            raise ValueError("training action is outside the legal mask")
        self.replay.append(transition);self.samples+=1
        street=int(np.argmax(state.global_features[:4]));self.street_samples[street]+=1
        pos=int(round(float(state.global_features[18])*7));self.position_samples[pos]+=1
        # Only the actor's epsilon-greedy BR behavior is copied into the average.
        if row["br"]:self.reservoir.add((state,transition.action))

    def update(self,steps):
        batch_size=self.config["batch_size"]
        if len(self.replay)<max(batch_size,self.config["warmup_transitions"]):return {"q_loss":None,"average_loss":None,"updates":0}
        q_losses=[];average_losses=[];scales=[];ages=[]
        replay=list(self.replay)
        self.q.train();self.average.train()
        for _ in range(steps):
            batch=self.sampler.sample(replay,batch_size)
            ages.extend(self.samples-t.behavior_stage for t in batch)
            current=batch_observations([t.state for t in batch],self.device)
            next_states=batch_observations([t.next_state if t.next_state is not None else t.state for t in batch],self.device)
            actions=torch.tensor([t.action for t in batch],dtype=torch.int64,device=self.device)
            rewards=torch.tensor([t.reward/self.config["reward_scale_bb"] for t in batch],device=self.device)
            terminal=torch.tensor([t.next_state is None for t in batch],device=self.device)
            with torch.no_grad():
                target=masked_double_q_target(rewards,terminal,self.q(*next_states),self.target(*next_states),next_states[2][:,20:33]>.5)
            prediction=self.q(*current).gather(1,actions[:,None]).squeeze(1)
            loss=F.smooth_l1_loss(prediction,target)
            self.q_optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(self.q.parameters(),self.config["gradient_clip"])
            if not torch.isfinite(loss) or not torch.isfinite(norm):raise FloatingPointError("nonfinite best-response update")
            self.q_optimizer.step();self.q_updates+=1;q_losses.append(loss.item());scales.append(float(norm))
            if self.q_updates%self.config["target_update_steps"]==0:self.target.load_state_dict(self.q.state_dict())
            if len(self.reservoir.items)>=batch_size:
                supervised=self.reservoir.sample(batch_size)
                observations=batch_observations([x[0] for x in supervised],self.device)
                labels=torch.tensor([x[1] for x in supervised],dtype=torch.int64,device=self.device)
                logits=self.average(*observations).masked_fill(~(observations[2][:,20:33]>.5),-torch.inf)
                sl=F.cross_entropy(logits,labels)
                self.average_optimizer.zero_grad(set_to_none=True);sl.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.average.parameters(),self.config["gradient_clip"])
                if not torch.isfinite(sl) or not torch.isfinite(norm):raise FloatingPointError("nonfinite average-policy update")
                self.average_optimizer.step();self.average_updates+=1;average_losses.append(sl.item())
        return {"q_loss":float(np.mean(q_losses)),"average_loss":float(np.mean(average_losses)) if average_losses else None,
                "q_gradient_norm":float(np.mean(scales)),"updates":len(q_losses),
                "replay_behavior_age_mean_transitions":float(np.mean(ages)),"replay_behavior_age_p95_transitions":float(np.quantile(ages,.95))}

    def state(self):
        return {"version":1,"config":self.config,"seed":self.seed,"q":self.q.state_dict(),"average":self.average.state_dict(),
                "target":self.target.state_dict(),"q_optimizer":self.q_optimizer.state_dict(),"average_optimizer":self.average_optimizer.state_dict(),
                "replay":self.replay,"reservoir":self.reservoir.state(),"sampler":self.sampler.getstate(),
                "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"torch_rng":torch.get_rng_state(),
                "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "samples":self.samples,"hands":self.hands,"q_updates":self.q_updates,"average_updates":self.average_updates,
                "rollouts":self.rollouts,"street_samples":self.street_samples,"position_samples":self.position_samples}

    @classmethod
    def from_state(cls,state,device):
        if state["version"]!=1:raise ValueError("unsupported training checkpoint")
        learner=cls(state["config"],state["seed"],device)
        for name in ("q","average","target","q_optimizer","average_optimizer"):getattr(learner,name).load_state_dict(state[name])
        learner.replay=state["replay"];learner.reservoir=Reservoir.from_state(state["reservoir"]);learner.sampler.setstate(state["sampler"])
        for name in ("samples","hands","q_updates","average_updates","rollouts","street_samples","position_samples"):setattr(learner,name,state[name])
        random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"]);torch.set_rng_state(state["torch_rng"].cpu())
        if device.startswith("cuda") and state["cuda_rng"]:torch.cuda.set_rng_state_all(state["cuda_rng"])
        return learner
