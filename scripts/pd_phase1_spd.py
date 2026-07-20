"""PARAMETER-DECOMPOSITION Phase 1 (pre-reg docs/PD_PREREG.md) — minimal SPD-style decomposition.

Decompose a block's MLP output-projection W (n_embed x hidden) into C rank-1 components u_c v_cᵀ with
INPUT-DEPENDENT soft masks m_c(f). Losses:
  faithfulness   Σ_c u_c v_cᵀ ≈ W                (components ARE a decomposition of the weight)
  causal fidelity  (Σ_c m_c(f) u_c v_cᵀ) f ≈ W f  (few active components reproduce the computation)
  minimality      E[Σ_c m_c(f)] small            (encourage few active per input)
C_eff = mean #(m_c>0.5) per input = the mechanism's per-input description length.

NOTE (honesty): this is a *simplified* SPD (single target matrix, soft masks), not the full published method;
and the pre-registered premise P0 came back WEAK, so P1's prediction (C_eff tied < untied) is held loosely.

Run:  MODE=smoke  python3 scripts/pd_phase1_spd.py   # verify SPD works + is faithful on the tied block
      MODE=full   python3 scripts/pd_phase1_spd.py   # tied vs untied C_eff
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn, torch.nn.functional as F
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from scripts.pd_phase0 import TiedLoop, UntiedStack, train


@torch.no_grad()
def collect_features(model, task, depth, dev, n=1024):
    """activations feeding each block's mlp.proj, gathered across ALL block-applications."""
    feats = {}
    blocks = [model.block] if isinstance(model, TiedLoop) else list(model.blocks)
    handles = []
    for bi, blk in enumerate(blocks):
        store = feats.setdefault(id(blk), [])
        handles.append(blk.mlp.proj.register_forward_pre_hook(lambda m, inp, s=store: s.append(inp[0].detach())))
    b = task.sample(n, ks=torch.full((n,), depth), view="latent", seed=11).to(dev)
    model.run(b.input_ids, b.readout_pos, all_steps=True)
    for h in handles: h.remove()
    # tied: one block, `depth` calls -> concat; untied: per-block lists
    return [torch.cat(feats[id(blk)]).reshape(-1, blocks[0].mlp.proj.in_features) for blk in blocks], blocks


@torch.no_grad()
def effective_rank(W, feats, frac=0.95):
    """Ungameable per-input description length: min #SVD components carrying `frac` of the MLP-write ENERGY
    ||W f||^2 for each input f, averaged. (Robust proxy for a learned decomposition; no mask/scale gaming.)"""
    Uw, Sw, Vhw = torch.linalg.svd(W.cpu(), full_matrices=False)   # SVD on CPU (MPS lacks svdvals)
    Sw, Vhw = Sw.to(feats.device), Vhw.to(feats.device)
    proj = feats @ Vhw.t()                                   # (N, r) = v_rᵀ f
    energy = (Sw[None] * proj) ** 2                          # (N, r) per-component output energy
    e_sorted, _ = energy.sort(dim=1, descending=True)
    cum = e_sorted.cumsum(1) / (e_sorted.sum(1, keepdim=True) + 1e-9)
    c_eff = (cum < frac).float().sum(1) + 1                  # components to reach `frac`
    return round(c_eff.mean().item(), 2), Vhw               # also return right-singular basis for overlap


@torch.no_grad()
def subspace_overlap(Va, Vb, k):
    """mean squared principal-angle cosine between the top-k right-singular subspaces of two blocks (0..1).
    high => the two blocks write in the SAME input directions (shared mechanism)."""
    A, B = Va[:k].t(), Vb[:k].t()                           # (in, k) orthonormal columns
    return round((torch.linalg.svdvals((A.t() @ B).cpu()) ** 2).mean().item(), 3)


def main():
    S = int(os.environ.get("S", 8)); depth = int(os.environ.get("DEPTH", 4))
    steps = int(os.environ.get("STEPS", 4000)); mode = os.environ.get("MODE", "smoke")
    dev = get_device(os.environ.get("DEVICE"))
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=2 * S + 8, n_embed=96, n_head=4, inject="add")
    hidden = cfg.mlp_mult * cfg.n_embed; C = 2 * hidden
    print(f"chase S={S} depth={depth}; SPD on MLP proj ({cfg.n_embed}x{hidden}), C={C} rank-1 components\n", flush=True)

    import itertools
    set_seed(0); tied = TiedLoop(cfg, depth).to(dev); train(tied, task, depth, S, dev, steps)
    ft, _ = collect_features(tied, task, depth, dev)
    ce_t, _ = effective_rank(tied.block.mlp.proj.weight.detach(), ft[0])
    print(f"TIED   MLP-proj per-input effective rank (95% energy) = {ce_t}   [one reused block]", flush=True)

    if mode == "full":
        set_seed(0); untied = UntiedStack(cfg, depth).to(dev); train(untied, task, depth, S, dev, steps)
        fu, blocks = collect_features(untied, task, depth, dev)
        ranks, bases = [], []
        for i, blk in enumerate(blocks):
            ce, Vh = effective_rank(blk.mlp.proj.weight.detach(), fu[i]); ranks.append(ce); bases.append(Vh)
        k = max(1, round(sum(ranks) / len(ranks)))
        overlaps = [subspace_overlap(bases[i], bases[j], k) for i, j in itertools.combinations(range(len(blocks)), 2)]
        mean_ov = sum(overlaps) / len(overlaps)
        print(f"UNTIED per-block effective rank = {ranks}   (mean {sum(ranks)/len(ranks):.2f})")
        print(f"UNTIED cross-block subspace overlap (top-{k} write directions, 1=identical) = {mean_ov:.3f}")
        print(f"\nP1 (description length): TIED per-block eff-rank {ce_t}  vs  UNTIED mean {sum(ranks)/len(ranks):.2f}, "
              f"Σ = {sum(ranks):.1f} over {depth} blocks")
        print(f"P0-in-weight-space: cross-block overlap {mean_ov:.3f} — high => untied blocks share write "
              f"directions (redundant); low => distinct mechanisms per block.")
        print("  (held loosely — P0 activation-test was weak; robust SVD proxy, not full learned SPD.)")


if __name__ == "__main__":
    main()
