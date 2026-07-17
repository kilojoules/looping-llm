"""PARAMETER-DECOMPOSITION Phase 0 (pre-reg docs/PD_PREREG.md): train TIED vs UNTIED to matched accuracy on
the single-cycle chase, then test P0 (are the untied blocks a redundant re-implementation of one hop?).

TIED   = one Block, looped `depth` times (recurrence).
UNTIED = `depth` distinct Blocks applied once (feedforward, equal effective depth).
Identical per-step architecture; the ONLY difference is weight-tying.

P0 metrics on the trained UNTIED stack:
  - weight cosine similarity between blocks (high => blocks converge to one operator),
  - layer-SWAP accuracy (replace block i by block j; small drop => interchangeable => redundant).
"""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn, torch.nn.functional as F
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.models.base_transformer import LMBase
from src.models.transformer_block import Block


class TiedLoop(LMBase):
    def __init__(self, cfg, depth):
        super().__init__(cfg); self.block = Block(cfg, inject="add"); self.depth = depth
    def run(self, idx, rpos, all_steps=False):
        x = self.embed(idx); h = torch.zeros_like(x); ar = torch.arange(idx.shape[0], device=idx.device); outs = []
        for _ in range(self.depth):
            h = self.block(h, x); outs.append(self.readout(h)[ar, rpos])   # re-inject the table every step
        return outs if all_steps else outs[-1]


class UntiedStack(LMBase):
    def __init__(self, cfg, depth):
        super().__init__(cfg); self.blocks = nn.ModuleList([Block(cfg, inject="add") for _ in range(depth)])
    def run(self, idx, rpos, all_steps=False, swap=None):
        x = self.embed(idx); h = torch.zeros_like(x); ar = torch.arange(idx.shape[0], device=idx.device); outs = []
        for i in range(len(self.blocks)):
            blk = self.blocks[swap[i]] if swap is not None else self.blocks[i]
            h = blk(h, x); outs.append(self.readout(h)[ar, rpos])
        return outs if all_steps else outs[-1]

    @torch.no_grad()
    def block_states(self, idx):
        x = self.embed(idx); h = torch.zeros_like(x); states = [h]
        for blk in self.blocks:
            h = blk(h, x); states.append(h)
        return x, states


def train(model, task, depth, S, dev, steps, lr=1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for step in range(steps):
        b = task.sample(256, ks=torch.full((256,), depth), view="latent").to(dev)
        outs = model.run(b.input_ids, b.readout_pos, all_steps=True)     # deep supervision on the trajectory
        loss = sum(F.cross_entropy(outs[t - 1], b.trajectory[:, t]) for t in range(1, depth + 1)) / depth
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


@torch.no_grad()
def acc(model, task, depth, S, dev, n=512, swap=None):
    b = task.sample(n, ks=torch.full((n,), depth), view="latent", seed=123).to(dev)
    logit = model.run(b.input_ids, b.readout_pos, **({"swap": swap} if swap is not None else {}))
    return (logit.argmax(-1) == b.answer).float().mean().item()


@torch.no_grad()
def functional_redundancy(stack, ids):
    """Permutation-invariant P0 metric: on the SAME residual-stream input, do different blocks produce
    similar OUTPUTS (=> they are redundant one-hop operators)? mean pairwise cosine of block outputs."""
    x, states = stack.block_states(ids); k = len(stack.blocks); sims = []
    for i in range(k):
        outs = [blk(states[i], x).flatten(1) for blk in stack.blocks]   # every block on the same input
        for a, b2 in itertools.combinations(range(k), 2):
            sims.append(F.cosine_similarity(outs[a], outs[b2], dim=1).mean().item())
    return sum(sims) / len(sims)


def main():
    S = int(os.environ.get("S", 8)); depth = int(os.environ.get("DEPTH", 4))
    steps = int(os.environ.get("STEPS", 3000)); dev = get_device(os.environ.get("DEVICE"))
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=2 * S + 8, n_embed=96, n_head=4, inject="none")
    print(f"single-cycle chase S={S} depth={depth}, tiny models n_embed=96\n", flush=True)

    set_seed(0); tied = TiedLoop(cfg, depth).to(dev); train(tied, task, depth, S, dev, steps)
    set_seed(0); untied = UntiedStack(cfg, depth).to(dev); train(untied, task, depth, S, dev, steps)
    a_t, a_u = acc(tied, task, depth, S, dev), acc(untied, task, depth, S, dev)
    nparam = lambda m: sum(p.numel() for p in m.parameters())
    print(f"TASK ACCURACY (depth-{depth} chase):  TIED={a_t:.3f} ({nparam(tied)//1000}k params)   "
          f"UNTIED={a_u:.3f} ({nparam(untied)//1000}k params)\n", flush=True)

    # P0: untied block FUNCTIONAL redundancy (permutation-invariant)
    b = task.sample(256, ks=torch.full((256,), depth), view="latent", seed=7).to(dev)
    fr = functional_redundancy(untied, b.input_ids)
    set_seed(1); rnd = UntiedStack(cfg, depth).to(dev); fr_rnd = functional_redundancy(rnd, b.input_ids)
    swap = [(i + 1) % depth for i in range(depth)]                # replace each block i by block i+1
    a_swap = acc(untied, task, depth, S, dev, swap=swap)
    print(f"P0  functional redundancy (mean pairwise cosine of block outputs on same input):")
    print(f"      trained UNTIED = {fr:.3f}   |   random-init baseline = {fr_rnd:.3f}")
    print(f"    layer-swap accuracy (block i -> i+1):  {a_swap:.3f}   (vs unswapped {a_u:.3f})")
    print(f"\n  reading (P0): trained redundancy >> random baseline AND small swap-drop => untied blocks are a "
          f"REDUNDANT re-implementation of one hop => weight-tying captures the minimal mechanism. redundancy ~ "
          f"random + big swap-drop => blocks functionally distinct (P0 FALSIFIED, premise wrong).")


if __name__ == "__main__":
    main()
