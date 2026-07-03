"""Iterative refinement over the OUTPUT sequence (loop around the answer, not the latent).

A bidirectional trunk fills `k` answer slots, revised over `R` passes. Training = conditional
masked LM (CMLM / SUNDAE-style random corruption): reveal a random subset of gold slots, predict
the rest. Inference = Mask-Predict: start all-masked, and over R passes progressively commit the
highest-confidence slots and re-mask the rest (easy-first decoding).

This is the only variant whose loop is over discrete output tokens, so it can revise an early
token after seeing a later one — the global-revision property autoregression lacks.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn

from src.models.base_transformer import LMBase
from src.models.transformer_block import Block

IGNORE = -100


class Refine(LMBase):
    def __init__(self, cfg, mask_token_id, refine_layers=2, R=4):
        super().__init__(cfg)
        # bidirectional trunk (distinct layers), reused each refinement pass
        self.trunk = nn.ModuleList([Block(cfg, inject="none", causal=False) for _ in range(refine_layers)])
        self.mask_id = mask_token_id
        self.R = R

    def _encode(self, idx):
        h = self.embed(idx)
        for blk in self.trunk:
            h = blk(h)
        return self.readout(h)                       # (B, T, V)

    def forward(self, idx, targets=None, readout_pos=None, n_steps_override=None, ignore_index=IGNORE, **kw):
        B, T = idx.shape
        dev = idx.device
        ar = torch.arange(B, device=dev)
        rpos = readout_pos if readout_pos is not None else torch.full((B,), T - 1, device=dev)

        if self.training and targets is not None:
            # ---- CMLM training: reveal a random subset of gold slots, predict the rest ----
            slot = targets != ignore_index                          # (B,T) answer slots
            ratio = 0.1 + 0.9 * torch.rand(B, 1, device=dev)        # per-example mask ratio
            masked = slot & (torch.rand(B, T, device=dev) < ratio)
            # guarantee >=1 masked slot per example that has any slot
            has_slot = slot.any(dim=1)
            none_masked = has_slot & ~masked.any(dim=1)
            if none_masked.any():
                for i in torch.where(none_masked)[0]:
                    pos = torch.where(slot[i])[0]
                    masked[i, pos[torch.randint(len(pos), (1,), device=dev)]] = True
            inp = idx.clone()
            reveal = slot & ~masked
            inp[reveal] = targets[reveal]
            inp[masked] = self.mask_id
            logits = self._encode(inp)
            loss = self.ce_loss(logits, torch.where(masked, targets, torch.full_like(targets, ignore_index)))
            out = {"logits": logits, "answer_logits": logits[ar, rpos],
                   "loss": loss, "task_loss": loss.detach(), "n_steps": float(self.R)}
            return out

        # ---- inference: Mask-Predict over R passes ----
        R = n_steps_override or self.R
        cur = idx.clone()
        slot = (idx == self.mask_id)                               # slots are the masked positions
        nslot = slot.sum(dim=1).clamp(min=1)                       # (B,)
        committed = torch.zeros(B, T, dtype=torch.bool, device=dev)
        changes = []
        logits = None
        for r in range(1, R + 1):
            logits = self._encode(cur)
            probs = logits.softmax(dim=-1)
            conf, pred = probs.max(dim=-1)                          # (B,T)
            # number of slots to keep committed after this pass
            keep_n = torch.ceil(nslot.float() * r / R).long()
            new_cur = cur.clone()
            changed = 0
            for i in range(B):
                spos = torch.where(slot[i])[0]
                if len(spos) == 0:
                    continue
                # rank slots by confidence; commit the top keep_n
                order = torch.argsort(conf[i, spos], descending=True)
                commit_pos = spos[order[: int(keep_n[i])]]
                # fill ALL slots with current predictions, then re-mask the non-committed
                new_cur[i, spos] = pred[i, spos]
                remask = spos[order[int(keep_n[i]):]]
                new_cur[i, remask] = self.mask_id
                committed[i, commit_pos] = True
                changed += int((new_cur[i, spos] != cur[i, spos]).sum())
            changes.append(changed)
            cur = new_cur
        # final logits already computed for last pass
        out = {
            "logits": logits,
            "answer_logits": logits[ar, rpos],
            "final_tokens": cur,
            "n_steps": float(R),
            "changes_per_pass": changes,
            "steps_per_example": torch.full((B,), float(R), device=dev),
        }
        if targets is not None:
            out["loss"] = self.ce_loss(logits, targets, ignore_index)
            out["task_loss"] = out["loss"].detach()
        return out
