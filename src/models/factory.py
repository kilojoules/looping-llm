"""Uniform construction of every variant from a name + config."""
from __future__ import annotations
from src.models.base_transformer import VanillaTransformer
from src.loops.recurrent import RecurrentDepth
from src.loops.deq import DEQ
from src.loops.refine import Refine
from src.loops.cot import CoT

VIEW = {"vanilla": "latent", "recurrent": "latent", "deq": "latent",
        "refine": "refine", "cot": "cot"}


def build_model(name, cfg, task=None, **kw):
    name = name.lower()
    if name == "vanilla":
        return VanillaTransformer(cfg)
    if name == "recurrent":
        return RecurrentDepth(cfg, **kw)
    if name == "deq":
        return DEQ(cfg, **kw)
    if name == "refine":
        return Refine(cfg, mask_token_id=task.MASK, **kw)
    if name == "cot":
        return CoT(cfg, think_id=task.THINK, ans_id=task.ANS, pad_id=task.PAD, **kw)
    raise ValueError(f"unknown model {name!r}")


def view_for(name):
    return VIEW[name.lower()]
