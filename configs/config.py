"""Model + run configuration.

A single dataclass drives every variant so parameter budgets stay comparable.
The reference repo's ~13M preset is `n_embed=128, n_head=8` — we keep that shape but
shrink vocab/context to the synthetic tasks.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class ModelConfig:
    # --- shared transformer shape ---
    vocab_size: int = 64
    context_length: int = 64
    n_embed: int = 128
    n_head: int = 8
    mlp_mult: int = 4
    dropout: float = 0.0

    # --- vanilla baseline depth ---
    n_blocks: int = 4            # number of distinct stacked blocks (vanilla only)

    # --- shared CoreBlock behavior (used by looping variants) ---
    causal: bool = True          # causal masking (False -> bidirectional, for refinement)
    inject: str = "concat"       # how x_inject combines with latent: none | add | concat
    core_width: int = 1          # how many tied blocks form ONE loop step (group recurrence)

    tie_embeddings: bool = False

    def replace(self, **kw) -> "ModelConfig":
        d = asdict(self)
        d.update(kw)
        return ModelConfig(**d)


# Convenience presets (tiny, MPS-friendly).
PRESETS = {
    "tiny":  ModelConfig(n_embed=128, n_head=8, n_blocks=4, context_length=64, vocab_size=64),
    "small": ModelConfig(n_embed=256, n_head=8, n_blocks=6, context_length=128, vocab_size=128),
}
