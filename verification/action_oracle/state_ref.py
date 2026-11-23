"""Independent integer betting/reference encoder for diagnostic public replays.

No production-engine import and no learned policy or Teacher value function.
Action identifiers follow the frozen feature schema for comparison only.
"""
from __future__ import annotations
import copy

BB=200


def belief_best_value(action_world_values,weights):
    return max(sum(v*w for v,w in zip(values,weights)) for values in action_world_values)


class State:
    def __init__(self,deck,button,stacks):
        if len(deck)!=52 or any(type(c) is not int for c in deck) or sorted(deck)!=list(range(52)):raise ValueError('unique full integer deck required')
        if type(button) is not int or not 0<=button<8:raise ValueError('button must be an integer seat0..7')
        if len(stacks)!=8 or any(type(n) is not int or n<=0 for n in stacks):raise ValueError('eight positive integer tick stacks required')
        self.deck=list(deck);self.holes=[list(deck[2*i:2*i+2]) for i in range(8)]
        self.fullboard=list(deck[16:21]);self.button=button;self.initial=list(stacks);self.stacks=list(stacks)
        self.total=[0]*8;self.paid=[0]*8;self.folded=[False]*8;self.acted=[False]*8
        self.street=0;self.bet=400;self.increment=400;self.raises=0;self.terminal=False;self.history=[];self.actions=[]
        for offset,n in [(1,100),(2,200),(3,400)]:self._pay((button+offset)%8,min(n,self.stacks[(button+offset)%8]))
        self.bet=max(self.paid);self.actor=self._next((button+3)%8)
        if self.actor is None:self.street=3;self.terminal=True

    def clone(self):return copy.deepcopy(self)
    @property
    def board(self):return self.fullboard[:[0,3,4,5][self.street]]
    @property
    def live(self):return [i for i in range(8) if not self.folded[i]]
    def to_call(self,seat=None):return self.bet-self.paid[self.actor if seat is None else seat]
    def _pay(self,seat,n):
        self.stacks[seat]-=n;self.paid[seat]+=n;self.total[seat]+=n
    def _next(self,after):
        return next((i for j in range(1,9) if not self.folded[i:=(after+j)%8] and self.stacks[i]>0 and (not self.acted[i] or self.paid[i]!=self.bet)),None)
    def bounds(self,seat=None):
        seat=self.actor if seat is None else seat
        if self.terminal or self.folded[seat] or self.stacks[seat]==0:return None
        high=self.paid[seat]+self.stacks[seat]
        if high<=self.bet:return None
        if self.acted[seat] and self.to_call(seat)<self.increment:return None
        if not any(i!=seat and not self.folded[i] and self.stacks[i]>0 for i in range(8)):return None
        return min(self.bet+self.increment,high),high

    def menu(self):
        if self.terminal:return []
        out=[]
        if self.to_call()>0:out.append({'id':0,'kind':'fold'})
        out.append({'id':1,'kind':'call'})
        bounds=self.bounds()
        if bounds is None or self.raises>=[3,2,2,2][self.street]:return out
        low,high=bounds
        if self.street==0 and self.raises==0:candidates=[(4,800),(5,1000)]
        elif self.street==0:candidates=[(6,self.bet*2),(7,self.bet*5//2),(8,self.bet*3)]
        else:
            pot=sum(self.total)+min(self.to_call(),self.stacks[self.actor])
            candidates=[(9,self.bet+pot//3),(10,self.bet+pot//2),(11,self.bet+pot*3//4),(12,self.bet+pot)]
        candidates.append((2,low));used=set()
        for identity,amount in candidates:
            amount=max(low,min(high,amount))
            if amount<high and amount not in used:out.append({'id':identity,'kind':'raise','to':amount});used.add(amount)
        out.append({'id':3,'kind':'raise','to':high})
        return sorted(out,key=lambda a:a['id'])

    def apply(self,action):
        if self.terminal:raise ValueError('action after terminal')
        p=self.actor;kind=action['kind'];call=min(self.to_call(),self.stacks[p]);paid=0;increase=0
        if kind=='raise':
            if type(action['to']) is not int:raise ValueError('raise amount must be integer ticks')
            bounds=self.bounds()
            if bounds is None:raise ValueError('raise unavailable')
            amount=int(action['to'])
            if not bounds[0]<=amount<=bounds[1]:raise ValueError('raise outside legal bounds')
            paid=amount-self.paid[p];increase=amount-self.bet
        elif kind=='call':paid=call
        elif kind!='fold':raise ValueError('unknown action kind')
        self.history.append({'actor':p,'street':self.street,'kind':kind,
            'scalars':[paid/BB/100,call/BB/100,sum(self.total)/BB/100,increase/max(1,sum(self.total)+call),self.bet/BB/100]})
        self.actions.append({k:v for k,v in action.items() if k in ('kind','to')})
        if kind=='fold':
            if self.to_call()>0:self.folded[p]=True
            self.acted[p]=True
        elif kind=='call':self._pay(p,paid);self.acted[p]=True
        else:
            self._pay(p,paid)
            if increase>=self.increment:
                self.increment=increase
                for i in range(8):
                    if i!=p:self.acted[i]=False
            self.bet=amount;self.raises+=1;self.acted[p]=True
        if len(self.live)==1:self.terminal=True;return
        nxt=self._next(p)
        if nxt is not None:self.actor=nxt;return
        if self.street==3:self.terminal=True;return
        self.street+=1;self.paid=[0]*8;self.bet=0;self.increment=BB;self.raises=0;self.acted=[False]*8
        if sum(not self.folded[i] and self.stacks[i]>0 for i in range(8))<=1:
            self.street=3;self.terminal=True;return
        self.actor=self._next(self.button)

    def observation(self):
        actor=self.actor;cards=[0.]*208
        for c in self.holes[actor]:cards[c]=1.
        for index,c in enumerate(self.board):cards[(1 if index<3 else index-1)*52+c]=1.
        seats=[];pot=sum(self.total)
        for rel in range(8):
            seat=(actor+rel)%8;pos=(seat-self.button)%8;x=[0.]*22
            x[:6]=[self.stacks[seat]/20000,self.paid[seat]/20000,self.total[seat]/20000,float(self.folded[seat]),float(self.stacks[seat]==0),float(rel==0)]
            for i in range(4):x[6+i]=float(pos==i)
            x[10]=float(self.bounds(seat) is not None);x[11]=float(not self.folded[seat]);x[12+pos]=1.
            x[20]=min(self.stacks[seat]/max(pot,1),100)/100
            x[21]=self.total[seat]/max(self.stacks[seat]+self.total[seat],1)
            seats.extend(x)
        g=[0.]*46;g[self.street]=1.;g[4:7]=[pot/20000,self.to_call()/20000,self.bet/20000]
        bounds=self.bounds()
        if bounds:g[7:9]=[n/20000 for n in bounds]
        g[9:20]=[self.raises/8,len(self.live)/8,sum(not self.folded[i] and self.stacks[i]>0 for i in range(8))/8,.05,.05,.5,2.,(self.stacks[actor]+self.total[actor])/20000,float(self.to_call()==0),(actor-self.button)%8/7,len(self.history)/256]
        for a in self.menu():
            g[20+a['id']]=1.
            g[33+a['id']]=(a['to'] if a['kind']=='raise' else min(self.to_call(),self.stacks[actor]) if a['kind']=='call' else 0)/20000
        tokens=[]
        for e in self.history:
            t=[0.]*20;t[(e['actor']-actor)%8]=1.;t[8+e['street']]=1.;t[12+{'fold':0,'call':1,'raise':2}[e['kind']]]=1.;t[15:]=e['scalars'];tokens.append(t)
        return {'cards':cards,'seats':seats,'global':g,'history':tokens}

    @classmethod
    def replay(cls,request):
        s=cls(request['deck'],request['button'],request.get('stacks',[20000]*8))
        for a in request.get('actions',[]):s.apply(a)
        return s
