"""2D recurrent conv maze-solver (Deep-Thinking-style) — the 2D analogue of our recurrent-depth core.

One weight-tied residual-conv block applied T times with input injection; each step propagates the
solution ~1 cell (local 3x3 receptive field), so a path of length L needs ~L iterations — depth-bound,
and the per-step operator is the SAME position-independent conv (pure operator-reuse → should extrapolate
to more iterations / bigger mazes). Exposes halting modes: convergence (the predicted path stops
changing — operator-produced, extrapolation-safe), a learned gate, fixed-T, and oracle (read at max T).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvCore(nn.Module):
    """One step: inject the input features, n_convs 3x3 convs, residual. n_convs controls the per-step
    receptive field (1 conv => ~1 cell/iter, strongly depth-bound; 2 convs => ~2 cells/iter)."""
    def __init__(self, C, n_convs=2):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(n_convs)])

    def forward(self, h, xi):
        z = h + xi                              # add-injection (the recipe that worked in 1D)
        for i, c in enumerate(self.convs):
            z = c(z)
            if i < len(self.convs) - 1:
                z = F.relu(z)
        return F.relu(h + z)                    # residual


class MazeRecurrent(nn.Module):
    """core_convs: convs per step (depth-bound sharpness). n_cores=1 => weight-TIED recurrent (extrapolates
    to more steps); n_cores>1 => UNTIED feed-forward stack (step t uses core[min(t,n_cores-1)] — distinct
    weights per step, so it cannot supply compute beyond n_cores: the recurrence-vs-depth control)."""
    def __init__(self, C=48, in_ch=3, n_classes=2, halt_sup_weight=0.3, core_convs=2, n_cores=1):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, C, 3, padding=1)
        self.cores = nn.ModuleList([ResidualConvCore(C, core_convs) for _ in range(n_cores)])
        self.head = nn.Conv2d(C, n_classes, 1)
        self.halt_head = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, 1))  # learned gate (pooled)
        self.halt_sup_weight = halt_sup_weight

    def forward(self, x, n_steps, y=None, halt_target=None):
        xi = F.relu(self.proj(x))               # (B,C,H,W) injected input features
        h = torch.zeros_like(xi)
        step_logits, halt_logits = [], []
        for t in range(n_steps):
            h = self.cores[min(t, len(self.cores) - 1)](h, xi)
            step_logits.append(self.head(h))     # (B, n_classes, H, W)
            halt_logits.append(self.halt_head(h.mean(dim=(2, 3))).squeeze(-1))  # (B,) pooled gate
        SL = torch.stack(step_logits, dim=1)     # (B, T, n_classes, H, W)
        HL = torch.stack(halt_logits, dim=1)     # (B, T)
        out = {"step_logits": SL.detach(), "halt_logits": HL.detach()}
        if y is not None:
            # deep supervision: CE on EVERY step toward the path map (local conv => iterative propagation)
            B, T = SL.shape[:2]
            ce = F.cross_entropy(SL.reshape(B * T, *SL.shape[2:]),
                                 y[:, None].expand(B, T, *y.shape[1:]).reshape(B * T, *y.shape[1:]))
            loss = ce
            if halt_target is not None and self.halt_sup_weight > 0:
                # supervise the gate (PonderNet-free): BCE that step t>=halt_target is "halt now"
                tgt = (torch.arange(T, device=x.device)[None, :] >= halt_target[:, None]).float()
                loss = loss + self.halt_sup_weight * F.binary_cross_entropy_with_logits(HL, tgt)
            out["loss"] = loss
            out["ce"] = ce.detach()
        return out


@torch.no_grad()
def path_iou(pred_map, y):
    """Mean IoU of predicted path vs true path over the batch (pred_map,y: (B,H,W) {0,1})."""
    inter = ((pred_map == 1) & (y == 1)).sum(dim=(1, 2)).float()
    union = ((pred_map == 1) | (y == 1)).sum(dim=(1, 2)).float().clamp(min=1)
    return (inter / union)


@torch.no_grad()
def convergence_step(SL):
    """First step where the decoded path map stops changing (operator-produced halt). SL:(B,T,2,H,W)."""
    dec = SL.argmax(dim=2)                        # (B,T,H,W) predicted path map per step
    B, T = dec.shape[:2]
    changed = (dec[:, 1:] != dec[:, :-1]).any(dim=(2, 3))   # (B,T-1): did the map change at step t
    same = ~changed
    has = same.any(dim=1)
    first = torch.where(has, same.float().argmax(dim=1) + 1,
                        torch.full((B,), T - 1, device=SL.device, dtype=torch.long))
    return first                                  # (B,) convergence step index
