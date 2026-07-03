"""Shared LM backbone + the vanilla (non-looping) baseline.

`LMBase` owns the pieces every variant shares — token/position embeddings, the final
LayerNorm + LM head, and the loss — so looping controllers only have to define the *trunk*
(how the latent `h` is produced from the embedded input). Every variant's `forward` returns
a dict with at least {'logits'} and optionally {'loss', plus per-variant telemetry like
'n_steps', 'ponder_cost', 'residual'}.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_block import Block


class LMBase(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.n_embed)
        self.pos_embed = nn.Embedding(cfg.context_length, cfg.n_embed)
        self.ln_f = nn.LayerNorm(cfg.n_embed)
        self.lm_head = nn.Linear(cfg.n_embed, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embed.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def embed(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        return self.token_embed(idx) + self.pos_embed(pos).unsqueeze(0)

    def readout(self, h):
        return self.lm_head(self.ln_f(h))

    def ce_loss(self, logits, targets, ignore_index=-100):
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=ignore_index,
        )


class VanillaTransformer(LMBase):
    """N distinct stacked blocks, applied once. The depth-from-parameters reference point."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList([Block(cfg, inject="none") for _ in range(cfg.n_blocks)])

    def forward(self, idx, targets=None, readout_pos=None, ignore_index=-100, **kw):
        h = self.embed(idx)
        for blk in self.blocks:
            h = blk(h)
        logits = self.readout(h)
        B = idx.shape[0]
        ar = torch.arange(B, device=idx.device)
        rpos = readout_pos if readout_pos is not None else torch.full((B,), idx.shape[1] - 1, device=idx.device)
        out = {
            "logits": logits,
            "answer_logits": logits[ar, rpos],   # canonical single-answer prediction
            "n_steps": float(self.cfg.n_blocks),
        }
        if targets is not None:
            out["loss"] = self.ce_loss(logits, targets, ignore_index)
            out["task_loss"] = out["loss"].detach()
        return out
