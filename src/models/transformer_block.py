"""The transformer block — and the shared CoreBlock that every looping variant iterates.

Pre-LayerNorm block with residual connections (faithful to the reference repo, which uses
LN before each sub-layer). The only addition is optional *input injection*, so the same block
can be applied repeatedly in latent space with the embedded input re-fed each step:

    inject='none'   -> h' = block(h)                          # vanilla stacked block
    inject='add'    -> h' = block(h + x_inject)               # Universal-Transformer style
    inject='concat' -> h' = block(W[h ; x_inject])            # Geiping recurrent-depth style

A "loop step" may chain `core_width` of these blocks (group recurrence); width 1 is the
classic single-block recurrence.
"""
from __future__ import annotations
import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .mlp import MLP


class Block(nn.Module):
    def __init__(self, cfg, inject: str = "none", causal: bool | None = None):
        super().__init__()
        self.inject = inject
        if inject == "concat":
            self.in_proj = nn.Linear(2 * cfg.n_embed, cfg.n_embed)
            # pass-through init: in_proj([h, x]) = x at start (weight = [0 | I], bias = 0).
            # Without this the input is mangled by an untrained projection at step 1, which
            # measurably degrades the per-step computation vs. feeding x directly.
            with torch.no_grad():
                D = cfg.n_embed
                self.in_proj.weight.zero_()
                self.in_proj.weight[:, D:].copy_(torch.eye(D))
                self.in_proj.bias.zero_()
        self.ln1 = nn.LayerNorm(cfg.n_embed)
        self.attn = MultiHeadAttention(cfg, causal=causal)
        self.ln2 = nn.LayerNorm(cfg.n_embed)
        self.mlp = MLP(cfg)

    def forward(self, h, x_inject=None):
        if x_inject is not None and self.inject != "none":
            if self.inject == "add":
                h = h + x_inject
            elif self.inject == "concat":
                h = self.in_proj(torch.cat([h, x_inject], dim=-1))
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h


class CoreBlock(nn.Module):
    """One loop step: `core_width` injected blocks applied in sequence, weight-tied across loops.

    Signature is the contract every looping controller relies on:  h_next = core(h, x_inject)
    """
    def __init__(self, cfg, causal: bool | None = None):
        super().__init__()
        self.blocks = nn.ModuleList(
            [Block(cfg, inject=cfg.inject, causal=causal) for _ in range(cfg.core_width)]
        )

    def forward(self, h, x_inject=None):
        for blk in self.blocks:
            h = blk(h, x_inject)
        return h
