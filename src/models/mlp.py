"""Feed-forward MLP: expand by `mlp_mult`, ReLU, project back. (Faithful to reference repo.)"""
from __future__ import annotations
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = cfg.mlp_mult * cfg.n_embed
        self.fc = nn.Linear(cfg.n_embed, hidden)
        self.proj = nn.Linear(hidden, cfg.n_embed)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.relu(self.fc(x))))
