"""Visible-information encoder shared across positions, not player identities.

The exported layout is deliberately identical to neural_multiway.rs. Recurrent
inputs contain the entire public sequence; padding is not an observation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

CARD_DIM, SEAT_DIM, GLOBAL_DIM, TOKEN_DIM, ACTIONS = 208, 22, 46, 20, 13


@dataclass
class PackedObservation:
    cards: np.ndarray
    seats: np.ndarray
    global_features: np.ndarray
    history: np.ndarray

    @classmethod
    def pack(cls, value):
        if isinstance(value, cls): return value
        history = np.asarray(value["history"], dtype=np.float16).reshape(-1, TOKEN_DIM)
        return cls(np.asarray(value["cards"], dtype=np.uint8),
                   np.asarray(value["seats"], dtype=np.float16),
                   np.asarray(value["global"], dtype=np.float16), history)


def _array(value, key):
    if isinstance(value, PackedObservation):
        return getattr(value, "global_features" if key == "global" else key)
    return value[key]


def batch_observations(values, device):
    if not values: raise ValueError("empty observation batch")
    cards = np.asarray([_array(v,"cards") for v in values],dtype=np.float32)
    seats = np.asarray([_array(v,"seats") for v in values],dtype=np.float32)
    global_features = np.asarray([_array(v,"global") for v in values],dtype=np.float32)
    lengths = np.asarray([len(_array(v,"history")) for v in values],dtype=np.int64)
    histories = np.zeros((len(values),max(1,int(lengths.max())),TOKEN_DIM),dtype=np.float32)
    for i,v in enumerate(values):
        if lengths[i]: histories[i,:lengths[i]]=np.asarray(_array(v,"history"),dtype=np.float32)
    if cards.shape[1:] != (CARD_DIM,) or seats.shape[1:] != (8*SEAT_DIM,) or global_features.shape[1:] != (GLOBAL_DIM,):
        raise ValueError("observation feature dimensions disagree with version1")
    tensors = tuple(torch.as_tensor(v,device=device) for v in (cards,seats,global_features,histories))
    return (*tensors,torch.as_tensor(lengths))


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.card = nn.ModuleList([nn.Linear(CARD_DIM,64),nn.Linear(64,32)])
        self.seat = nn.ModuleList([nn.Linear(SEAT_DIM,32),nn.Linear(32,16)])
        self.gru = nn.GRU(TOKEN_DIM,32,batch_first=True)
        self.head = nn.ModuleList([nn.Linear(238,256),nn.Linear(256,128),nn.Linear(128,ACTIONS)])

    def forward(self,cards,seats,global_features,history,lengths):
        card = cards
        for layer in self.card: card=torch.relu(layer(card))
        seat = seats.reshape(-1,8,SEAT_DIM)
        for layer in self.seat: seat=torch.relu(layer(seat))
        packed=pack_padded_sequence(history,lengths.clamp(min=1),batch_first=True,enforce_sorted=False)
        _,hidden=self.gru(packed)
        hidden=hidden[0]*((lengths>0).to(history.device).unsqueeze(1))
        value=torch.cat((card,seat.flatten(1),hidden,global_features),dim=1)
        for index,layer in enumerate(self.head):
            value=layer(value)
            if index+1<len(self.head): value=torch.relu(value)
        return value

    @property
    def parameter_count(self): return sum(p.numel() for p in self.parameters())

    def export(self):
        def array(tensor): return tensor.detach().cpu().flatten().tolist()
        def dense(layer):
            return {"input":layer.in_features,"output":layer.out_features,
                    "weight":array(layer.weight),"bias":array(layer.bias)}
        return {"card":[dense(x) for x in self.card],"seat":[dense(x) for x in self.seat],
                "gru":{name:array(getattr(self.gru,name+"_l0")) for name in ("weight_ih","weight_hh","bias_ih","bias_hh")},
                "head":[dense(x) for x in self.head]}


def masked_probabilities(logits,mask):
    if not torch.all(mask.any(dim=1)): raise ValueError("no legal policy action")
    return torch.softmax(logits.masked_fill(~mask,-torch.inf),dim=1)


def export_checkpoint(path,q,average,profile,metadata):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+".pending")
    document={"version":1,"profile":profile,"q":q.export(),"avg":average.export(),
              "metadata":dict(metadata,algorithm="NFSP with masked DoubleDQN approximate best response",
                              feature_version=1,teacher_fallback=False,teacher_labels=False)}
    with temporary.open("w",encoding="utf-8",newline="\n") as stream:
        json.dump(document,stream,separators=(",",":"),allow_nan=False)
        stream.flush()
        import os
        os.fsync(stream.fileno())
    temporary.replace(path)
