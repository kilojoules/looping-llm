"""Multi-head self-attention with an optional causal mask.

Implemented explicitly (rather than via F.scaled_dot_product_attention) for clarity and
to stay on well-supported MPS ops. `causal=False` gives bidirectional attention, which the
non-autoregressive refinement variant needs.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg, causal: bool | None = None):
        super().__init__()
        assert cfg.n_embed % cfg.n_head == 0, "n_embed must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embed // cfg.n_head
        self.causal = cfg.causal if causal is None else causal

        self.qkv = nn.Linear(cfg.n_embed, 3 * cfg.n_embed)
        self.proj = nn.Linear(cfg.n_embed, cfg.n_embed)
        self.drop = nn.Dropout(cfg.dropout)

        if self.causal:
            mask = torch.tril(torch.ones(cfg.context_length, cfg.context_length))
            self.register_buffer("mask", mask.view(1, 1, cfg.context_length, cfg.context_length))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal:
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)
