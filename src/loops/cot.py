"""Token-level chain-of-thought baseline (and the hook for CoT x latent-loop combination).

The model emits the intermediate trajectory as scratchpad tokens, then the answer — trading
inference tokens for serial computation that IS observable (unlike silent latent loops). Trains
as a causal LM on the 'cot' view; at eval it must autoregressively GENERATE the trajectory.

`latent_loops > 0` runs J weight-tied CoreBlock steps on the last hidden between emitted tokens
(Coconut-style continuous latent reasoning) to study redundancy vs. complementarity with explicit
CoT. (Pure CoT = latent_loops=0.)
"""
from __future__ import annotations
import torch
import torch.nn as nn

from src.models.base_transformer import LMBase
from src.models.transformer_block import Block, CoreBlock

IGNORE = -100


class CoT(LMBase):
    def __init__(self, cfg, think_id, ans_id, pad_id, max_emit=34, latent_loops=0):
        super().__init__(cfg)
        self.blocks = nn.ModuleList([Block(cfg, inject="none") for _ in range(cfg.n_blocks)])  # causal
        self.think_id = think_id
        self.ans_id = ans_id
        self.pad_id = pad_id
        self.max_emit = max_emit
        self.latent_loops = latent_loops
        if latent_loops > 0:
            self.core = CoreBlock(cfg)

    def _trunk(self, idx):
        x = self.embed(idx)
        h = x
        for blk in self.blocks:
            h = blk(h)
        # Coconut-style continuous latent reasoning: extra weight-tied core loops (with input
        # injection) per forward, giving each emitted token more *latent* depth between tokens.
        for _ in range(self.latent_loops):
            h = self.core(h, x)
        return h

    def forward(self, idx, targets=None, readout_pos=None, ignore_index=IGNORE, **kw):
        B, T = idx.shape
        dev = idx.device
        ar = torch.arange(B, device=dev)
        rpos = readout_pos if readout_pos is not None else torch.full((B,), T - 1, device=dev)
        h = self._trunk(idx)
        logits = self.readout(h)
        out = {"logits": logits, "answer_logits": logits[ar, rpos]}
        if targets is not None:
            n_emit = (targets != ignore_index).sum(dim=1).float()        # ~ emitted tokens per example
            out["loss"] = self.ce_loss(logits, targets, ignore_index)
            out["task_loss"] = out["loss"].detach()
            out["n_steps"] = float(n_emit.mean())
            out["steps_per_example"] = n_emit.detach()
        return out

    @torch.no_grad()
    def generate_answer(self, prompt, max_new):
        """Greedy-decode from `prompt` (… THINK) until ANS; return (answer_token, n_emitted)."""
        self.eval()
        dev = prompt.device
        B = prompt.shape[0]
        seq = prompt.clone()
        emitted = torch.zeros(B, dtype=torch.long, device=dev)
        last_tok = torch.full((B,), self.pad_id, dtype=torch.long, device=dev)
        prev_tok = last_tok.clone()
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for _ in range(max_new):
            logits = self.readout(self._trunk(seq))
            nxt = logits[:, -1].argmax(-1)                               # (B,)
            newly = (nxt == self.ans_id) & ~done
            prev_tok = torch.where(newly, last_tok, prev_tok)            # token before ANS = s_k
            done = done | (nxt == self.ans_id)
            emitted = emitted + (~done).long()
            last_tok = torch.where(done, last_tok, nxt)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            if bool(done.all()):
                break
        # if a stream never emitted ANS, fall back to its last produced token
        answer = torch.where(prev_tok == self.pad_id, last_tok, prev_tok)
        return answer, emitted
