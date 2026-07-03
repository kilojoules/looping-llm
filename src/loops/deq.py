"""Deep Equilibrium model: loop the shared CoreBlock until a fixed point h* = f(h*, x).

Forward solves the fixed point with a root-finder under no_grad (damped Picard or Anderson
acceleration), tracking the residual trajectory. Backward uses the Jacobian-Free / phantom
gradient (Fung et al. JFB; Geng et al.): detach the solved h*, then take `grad_steps` extra
f-steps WITH grad. grad_steps=1 is exact JFB (O(1) memory, very stable at small scale); larger
values are the phantom-gradient family. Exact implicit differentiation is a planned ablation.
"""
from __future__ import annotations
import torch
import torch.nn as nn

from src.models.base_transformer import LMBase
from src.models.transformer_block import CoreBlock

EPS = 1e-6


def _rel_res(a, b):
    return ((a - b).flatten(1).norm(dim=1) / (b.flatten(1).norm(dim=1) + EPS))


@torch.no_grad()
def picard_solve(f, x0, max_iter=30, tol=1e-3, beta=0.5):
    h = x0
    residuals = []
    iters = 0
    for it in range(max_iter):
        h_new = f(h)
        h_new = (1 - beta) * h + beta * h_new      # damping for stability
        res = _rel_res(h_new, h).mean().item()
        residuals.append(res)
        h = h_new
        iters = it + 1
        if res < tol:
            break
    return h, residuals, iters


@torch.no_grad()
def anderson_solve(f, x0, m=5, max_iter=30, tol=1e-3, beta=1.0, lam=1e-4):
    B = x0.shape[0]
    shape = x0.shape
    d = x0[0].numel()
    Xs = torch.zeros(B, m, d, device=x0.device, dtype=x0.dtype)
    Fs = torch.zeros(B, m, d, device=x0.device, dtype=x0.dtype)
    Xs[:, 0] = x0.reshape(B, d)
    Fs[:, 0] = f(x0).reshape(B, d)
    Xs[:, 1] = Fs[:, 0]
    Fs[:, 1] = f(Fs[:, 0].reshape(shape)).reshape(B, d)

    H = torch.zeros(B, m + 1, m + 1, device=x0.device, dtype=x0.dtype)
    H[:, 0, 1:] = 1
    H[:, 1:, 0] = 1
    y = torch.zeros(B, m + 1, 1, device=x0.device, dtype=x0.dtype)
    y[:, 0] = 1
    residuals = []
    k = 2
    for k in range(2, max_iter):
        n = min(k, m)
        G = Fs[:, :n] - Xs[:, :n]
        Hk = G @ G.transpose(1, 2) + lam * torch.eye(n, device=x0.device, dtype=x0.dtype)[None]
        H[:, 1:n + 1, 1:n + 1] = Hk
        # tiny linear solve on CPU (robust across backends incl. MPS)
        sol = torch.linalg.solve(H[:, :n + 1, :n + 1].cpu(), y[:, :n + 1].cpu()).to(x0.device)
        alpha = sol[:, 1:n + 1, 0]                                  # (B, n)
        xk = beta * (alpha[:, None] @ Fs[:, :n])[:, 0] + (1 - beta) * (alpha[:, None] @ Xs[:, :n])[:, 0]
        Xs[:, k % m] = xk
        Fs[:, k % m] = f(xk.reshape(shape)).reshape(B, d)
        res = _rel_res(Fs[:, k % m], Xs[:, k % m]).max().item()
        residuals.append(res)
        if res < tol:
            break
    return Xs[:, k % m].reshape(shape), residuals, k


class DEQ(LMBase):
    def __init__(self, cfg, solver="anderson", max_iter=30, tol=1e-3, beta=0.5,
                 grad_steps=1, anderson_m=5):
        super().__init__(cfg)
        self.core = CoreBlock(cfg)
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.beta = beta
        self.grad_steps = grad_steps
        self.anderson_m = anderson_m

    def _f(self, h, x):
        return self.core(h, x)

    def forward(self, idx, targets=None, readout_pos=None, n_steps_override=None, ignore_index=-100, **kw):
        B, T = idx.shape
        dev = idx.device
        ar = torch.arange(B, device=dev)
        rpos = readout_pos if readout_pos is not None else torch.full((B,), T - 1, device=dev)
        x = self.embed(idx)
        f = lambda h: self._f(h, x)
        max_iter = n_steps_override or self.max_iter

        x0 = torch.zeros_like(x)
        if self.solver == "anderson":
            h_star, residuals, iters = anderson_solve(f, x0, m=self.anderson_m, max_iter=max_iter, tol=self.tol, beta=1.0)
        else:
            h_star, residuals, iters = picard_solve(f, x0, max_iter=max_iter, tol=self.tol, beta=self.beta)

        # JFB / phantom: re-enter the solved point and take grad_steps with gradient
        h = h_star.detach()
        for _ in range(self.grad_steps):
            h = self._f(h, x)

        logits = self.readout(h)
        converged = bool(residuals[-1] < self.tol) if residuals else False
        out = {
            "logits": logits,
            "answer_logits": logits[ar, rpos],
            "n_steps": float(iters),
            "solver_iters": iters,
            "residual": float(residuals[-1]) if residuals else float("nan"),
            "residual_curve": residuals,
            "converged": converged,
            "steps_per_example": torch.full((B,), float(iters), device=dev),
        }
        if targets is not None:
            out["loss"] = self.ce_loss(logits, targets, ignore_index)
            out["task_loss"] = out["loss"].detach()
        return out
