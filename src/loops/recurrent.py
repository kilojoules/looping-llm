"""Latent recurrent-depth with adaptive halting.

One weight-tied CoreBlock applied up to T_max times in latent space, the embedded input
re-injected each step (Geiping recurrent-depth style; Universal Transformer lineage).
Two halting mechanisms:

  - 'pondernet' (default, stable): per-step Bernoulli halting; loss weights every step by the
    probability of halting there; a geometric-prior KL pins expected compute and prevents the
    always-/never-halt collapse. (Banino et al. 2021)
  - 'act' (ablation, finicky): Graves' Adaptive Computation Time; mean-field halt-weighted output
    plus a ponder-cost penalty. Kept to *demonstrate* the collapse problem ACT is prone to.

Credit-assignment knob `grad_horizon`: gradients flow through at most the final `grad_horizon`
core applications (detach-based truncated BPTT). None => full BPTT. 1 => effectively no
backprop-through-loop. This is the lever for the credit-assignment question.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import math
import torch.nn.functional as F

from src.models.base_transformer import LMBase
from src.models.transformer_block import CoreBlock

EPS = 1e-8


class RecurrentDepth(LMBase):
    def __init__(self, cfg, T_max=8, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                 init="random", grad_horizon=None, halt_thresh=0.5, act_eps=0.01,
                 deep_sup_weight=0.0, halt_sup_weight=0.0,
                 deep_sup_steps="all", deep_sup_noise=0.0, deep_sup_n_symbols=None,
                 deep_sup_keep_answer_step=False, deep_sup_tail_steps=0,
                 readout_bottleneck=None, readout_bottleneck_carry=False,
                 anytime_loss=False, gate_hop_signal=True, gate_encoding="learned",
                 use_time_embed=True, init_countdown=False, countdown_dims=16):
        super().__init__(cfg)
        self.core = CoreBlock(cfg)                    # inject mode comes from cfg.inject
        # halt head: a small MLP over [latent, current-step-embedding, hop-token embedding].
        # The gate needs BOTH the current step t (time embedding) AND the target k (read from the
        # hop token in the input) to compute "have I done k steps yet?" — and k is NOT reliably in
        # the deep-supervised latent (which is optimized to encode the partial s_t, not k).
        self.halt_head = nn.Sequential(
            nn.Linear(3 * cfg.n_embed, cfg.n_embed), nn.GELU(), nn.Linear(cfg.n_embed, 1))
        nn.init.constant_(self.halt_head[-1].bias, -2.0)  # start biased toward NOT halting

        self.T_max = T_max
        self.halt = halt
        self.lambda_p = lambda_p
        self.ponder_weight = ponder_weight
        self.init = init
        self.grad_horizon = grad_horizon
        self.halt_thresh = halt_thresh
        self.act_eps = act_eps
        self.deep_sup_weight = deep_sup_weight
        # D2 dose-response knobs (default = current behaviour: every valid step, gold targets).
        # deep_sup_steps: which steps t carry a per-step target — "all" | "every2" | "every3" |
        #   "last" (only t==k, the answer-step) | "first" (only t==1) | "rand<p>" (each step w.p. p).
        # deep_sup_noise: fraction of supervised targets s_t flipped to a random symbol (weak-PRM proxy).
        self.deep_sup_steps = deep_sup_steps
        self.deep_sup_noise = deep_sup_noise
        self.deep_sup_n_symbols = deep_sup_n_symbols
        # keep the answer-step (t==k) supervised under any density, so thinning isolates the effect of
        # sparse *intermediate* scaffolding from simply dropping the endpoint the answer is read from.
        self.deep_sup_keep_answer_step = deep_sup_keep_answer_step
        # Number of post-answer trajectory steps to supervise.  The historical default is zero.
        # A positive value is required for experiments that distinguish a terminal merely present in
        # the input dynamics from a terminal whose persistence is explicitly taught to the operator.
        self.deep_sup_tail_steps = int(deep_sup_tail_steps)
        # CoT-vs-loop knob: squeeze each step's readout register through a width-b channel before the
        # answer/deep-sup readout, to find where the per-step bandwidth stops matching a discrete token.
        self.readout_bottleneck = readout_bottleneck
        # carry=False: squeeze only the decode path (what each step EXPOSES). carry=True: also write the
        # squeezed vector back into the inter-step state, so the loop CARRIES only b dims between steps.
        self.readout_bottleneck_carry = readout_bottleneck_carry
        self.use_time_embed = use_time_embed             # False => step-agnostic core (over-iteration = pure operator-reuse)
        # R1 in-state COUNTDOWN: write the required depth k into the initial state as a THERMOMETER code
        # (k ones in the first countdown_dims dims at the readout position). The code is CONSTRUCTED, not
        # learned — an unseen k is just more ones, no untrained rows — and a weight-tied operator can learn
        # to DECREMENT it (position-invariant), turning "stop at exactly k" into "chase remaining-to-zero"
        # (= until_sink in counter space). The constructive escape from the count-defined corner, if it trains.
        self.init_countdown = init_countdown
        self.countdown_dims = countdown_dims
        if readout_bottleneck is not None:
            self.rb_down = nn.Linear(cfg.n_embed, readout_bottleneck, bias=False)
            self.rb_up = nn.Linear(readout_bottleneck, cfg.n_embed, bias=False)
        self.halt_sup_weight = halt_sup_weight   # supervise the gate to halt at the known step k
        # anytime_loss: keep the PonderNet "predict-answer-at-halt" term ON even with deep-sup, to
        # test whether adaptive halting can EMERGE from the task signal (no explicit halt-sup needed)
        # once the per-step computation is learnable. gate_hop_signal: whether the gate is handed the
        # hop-token (k) embedding, or must discover difficulty on its own.
        self.anytime_loss = anytime_loss
        self.gate_hop_signal = gate_hop_signal
        # gate_encoding: 'learned' = categorical timestep + hop-token embeddings (OOD at unseen k, the
        # diagnosed cause of halting's generalization failure, D4). 'functional' = parameter-free
        # sinusoidal encodings of the step t and the difficulty k, so the gate's "have I done k steps?"
        # decision is a scalar comparison that EXTRAPOLATES to unseen k. This is the attempted fix.
        self.gate_encoding = gate_encoding
        if gate_encoding == "structural":
            # structural gate: predict a target depth d from an extrapolation-safe (sinusoidal) k
            # signal, then halt monotonically via lambda_t = sigmoid(scale*(t - d)). Generalizes by
            # construction once d ~ k. Trained by regressing d -> k (MSE), not the NLL halt-sup.
            self.depth_head = nn.Sequential(
                nn.Linear(cfg.n_embed, cfg.n_embed), nn.GELU(), nn.Linear(cfg.n_embed, 1))
            self.halt_scale = nn.Parameter(torch.tensor(1.0))
        # timestep embedding (Universal-Transformer style): the recurrence has no inherent step
        # counter, so the gate can't know which step t it is on (and thus can't halt at the known k).
        # Injecting a per-step embedding gives the core + gate an explicit step signal.
        self.time_embed = nn.Embedding(64, cfg.n_embed)
        nn.init.normal_(self.time_embed.weight, std=0.02)
        if init == "learned":
            self.h0 = nn.Parameter(torch.zeros(cfg.n_embed))

    # ---- latent init -------------------------------------------------------------
    def _init_state(self, x):
        if self.init == "zero":
            return torch.zeros_like(x)
        if self.init == "learned":
            return self.h0.view(1, 1, -1).expand_as(x).contiguous()
        return torch.randn_like(x) * 0.02            # 'random' (path independence)

    def _sinusoid(self, pos, B, dev):
        """Parameter-free sinusoidal encoding of a scalar/per-example position -> (B, n_embed).
        Extrapolation-safe (unlike a learned nn.Embedding row), so the gate generalizes to unseen k."""
        D = self.cfg.n_embed
        p = torch.as_tensor(pos, device=dev, dtype=torch.float).reshape(-1, 1)   # (N,1)
        div = torch.exp(torch.arange(0, D, 2, device=dev, dtype=torch.float) * (-math.log(10000.0) / D))
        ang = p * div                                                            # (N, D/2)
        emb = torch.zeros(p.shape[0], D, device=dev)
        emb[:, 0::2] = torch.sin(ang); emb[:, 1::2] = torch.cos(ang)
        return emb.expand(B, D) if emb.shape[0] == 1 else emb                    # (B, D)

    # ---- geometric-prior KL (PonderNet) ------------------------------------------
    def _kl_geometric(self, P):
        # P: (B, T) halting distribution (rows sum to 1). Prior: truncated Geometric(lambda_p).
        T = P.shape[1]
        t = torch.arange(1, T + 1, device=P.device, dtype=P.dtype)
        logg = torch.log(torch.tensor(self.lambda_p, device=P.device)) + (t - 1) * torch.log(
            torch.tensor(1 - self.lambda_p, device=P.device))
        g = torch.softmax(logg, dim=0)               # normalize over the T truncated steps
        return (P * (torch.log(P + EPS) - torch.log(g + EPS)[None, :])).sum(dim=1)

    # ---- deep supervision: teach loop-step t to compute the t-hop partial s_t --------
    def _sup_mask(self, B, Tn, difficulty, dev):
        """(B,Tn) bool — which (example, step t=1..Tn) carry a per-step target (density knob)."""
        t_idx = torch.arange(1, Tn + 1, device=dev)[None, :].expand(B, -1)   # values 1..Tn
        mode = self.deep_sup_steps
        if mode == "every2":
            m = t_idx % 2 == 0
        elif mode == "every3":
            m = t_idx % 3 == 0
        elif mode == "last":                                # only the answer-step t==k per example
            m = t_idx == difficulty[:, None]
        elif mode == "first":
            m = t_idx == 1
        elif mode.startswith("rand"):
            p = float(mode[4:]) if len(mode) > 4 else 0.5
            m = torch.rand(B, Tn, device=dev) < p
        else:
            m = torch.ones(B, Tn, dtype=torch.bool, device=dev)   # "all" (default)
        if self.deep_sup_keep_answer_step:                  # always supervise the endpoint t==k
            m = m | (t_idx == difficulty[:, None])
        return m

    def _deep_sup(self, SL, trajectory, difficulty, Tn):
        Kpad = trajectory.shape[1]
        B, dev = SL.shape[0], SL.device
        smask = self._sup_mask(B, Tn, difficulty, dev)
        ns = self.deep_sup_n_symbols
        total, cnt = 0.0, 0
        for t in range(1, Tn + 1):
            if t >= Kpad:
                break
            s_t = trajectory[:, t]
            valid = ((difficulty + self.deep_sup_tail_steps) >= t) & (s_t >= 0) & smask[:, t - 1]
            if not valid.any():
                continue
            if self.deep_sup_noise > 0 and ns:               # weak/noisy per-step signal (quality knob)
                flip = (torch.rand(B, device=dev) < self.deep_sup_noise) & valid
                if flip.any():
                    s_t = s_t.clone()
                    s_t[flip] = torch.randint(0, ns, (int(flip.sum().item()),), device=dev)
            total = total + F.cross_entropy(SL[valid, t - 1], s_t[valid])
            cnt += 1
        return total / cnt if cnt > 0 else SL.sum() * 0.0

    # ---- forward -----------------------------------------------------------------
    def forward(self, idx, targets=None, readout_pos=None, n_steps_override=None, ignore_index=-100,
                trajectory=None, difficulty=None, patch_fn=None, **kw):
        B, T = idx.shape
        dev = idx.device
        ar = torch.arange(B, device=dev)
        rpos = readout_pos if readout_pos is not None else torch.full((B,), T - 1, device=dev)

        x = self.embed(idx)
        h = self._init_state(x)
        if self.init_countdown and difficulty is not None:   # thermometer code of k at the readout slot
            cd = (torch.arange(self.countdown_dims, device=dev)[None, :]
                  < difficulty[:, None].clamp(max=self.countdown_dims)).float()
            h = h.clone()
            h[ar, rpos, :self.countdown_dims] = h[ar, rpos, :self.countdown_dims] + cd
        hop_sig = x[ar, (rpos - 1).clamp(min=0)].detach()   # hop-token embedding = k signal for the gate
        d_pred = None
        if self.gate_encoding == "structural" and difficulty is not None:
            d_pred = self.depth_head(self._sinusoid(difficulty.float(), B, dev)).squeeze(-1)  # (B,) target depth
        Tn = n_steps_override or self.T_max
        cut = (Tn - self.grad_horizon) if self.grad_horizon is not None else -1

        answer = targets[ar, rpos] if targets is not None else None
        step_logits, step_latents, lambdas = [], [], []
        still = torch.ones(B, device=dev)            # prob not-yet-halted (PonderNet)
        p_list, ce_list = [], []

        for t in range(1, Tn + 1):
            te = self.time_embed.weight[min(t - 1, self.time_embed.num_embeddings - 1)]
            xin = x if not self.use_time_embed else x + te.view(1, 1, -1)  # step-agnostic core => pure operator-reuse
            h = self.core(h, xin)                     # inject input (+ step embedding unless step-agnostic)
            if patch_fn is not None:                  # causal intervention hook: may overwrite h[ar,rpos] at a chosen step
                h = patch_fn(t, h, ar, rpos)
            h_read = h[ar, rpos]                      # (B, D)
            if self.readout_bottleneck is not None:   # squeeze the per-step register to width b
                h_read = self.rb_up(self.rb_down(h_read))
                if self.readout_bottleneck_carry:     # also squeeze the inter-step carry, not just decode
                    h = h.clone(); h[ar, rpos] = h_read
            logits_t = self.readout(h_read)          # (B, V)
            # halting reads [detached latent, current-step embedding, hop-token (k) embedding]:
            # trains the GATE only (detach keeps its gradient out of the core), with explicit
            # signals for both the current step t and the target k to compare.
            if self.gate_encoding == "structural":
                # monotone halt around a regressed target depth d: lambda_t = sigmoid(scale*(t - d))
                d = d_pred if d_pred is not None else torch.full((B,), Tn / 2.0, device=dev)
                lam = torch.sigmoid(F.softplus(self.halt_scale) * (t - d))   # (B,)
            elif self.gate_encoding == "functional":
                # extrapolation-safe: sinusoidal step t + sinusoidal difficulty k (the attempted fix)
                t_enc = self._sinusoid(t, B, dev)
                k_enc = (self._sinusoid(difficulty.float(), B, dev) if difficulty is not None
                         else torch.zeros(B, self.cfg.n_embed, device=dev))
                halt_in = torch.cat([h_read.detach(), t_enc, k_enc], dim=-1)
                lam = torch.sigmoid(self.halt_head(halt_in)).squeeze(-1)  # (B,)
            elif self.gate_encoding == "content_hop":
                # PREDICATE-comparator gate (dichotomy v2): reads the latent CONTENT plus the rpos-1 token
                # embedding (on reach_target that token is the TARGET tau — content, not a depth index) and
                # NO step embedding. The halt must be computed as a position-invariant comparison
                # (is the state at tau?), so if it extrapolates, predicate-detectable termination joins
                # absorbing termination on the content side of the dichotomy.
                halt_in = torch.cat([h_read.detach(), torch.zeros(B, self.cfg.n_embed, device=dev), hop_sig], dim=-1)
                lam = torch.sigmoid(self.halt_head(halt_in)).squeeze(-1)  # (B,)
            elif self.gate_encoding == "content":
                # OPERATOR-PRODUCED halt (the bridge's prescribed-but-untested fix): the gate reads ONLY
                # the latent CONTENT the re-applied core produces — NO categorical step index, NO hop
                # token — so it cannot be a learned-function-of-depth and is position-free by
                # construction. Same head capacity / same halt-sup as 'learned'; the ONLY difference is
                # the index features are denied. Informative ONLY where termination is content-detectable
                # (an absorbing state the operator's output reveals); on count-to-k tasks the content
                # carries no "how many steps remain" signal, so this should fail even in-distribution.
                halt_in = torch.cat([h_read.detach(), torch.zeros(B, 2 * self.cfg.n_embed, device=dev)], dim=-1)
                lam = torch.sigmoid(self.halt_head(halt_in)).squeeze(-1)  # (B,)
            else:
                hop_feat = hop_sig if self.gate_hop_signal else torch.zeros_like(hop_sig)
                halt_in = torch.cat([h_read.detach(), te.view(1, -1).expand(B, -1), hop_feat], dim=-1)
                lam = torch.sigmoid(self.halt_head(halt_in)).squeeze(-1)  # (B,)
            step_logits.append(logits_t)
            step_latents.append(h_read)
            lambdas.append(lam)

            if self.halt == "pondernet":
                p = lam * still if t < Tn else still.clone()
                still = still * (1 - lam)
                p_list.append(p)
                if answer is not None:
                    ce_list.append(F.cross_entropy(logits_t, answer, reduction="none"))

            if self.grad_horizon is not None and t <= cut:
                h = h.detach()

        SL = torch.stack(step_logits, dim=1)         # (B, Tn, V)
        LAM = torch.stack(lambdas, dim=1)            # (B, Tn)
        out = {"lambdas": LAM.detach(), "step_logits": SL.detach(),
               "step_latents": torch.stack(step_latents, dim=1).detach()}  # (B, Tn, D)

        if self.halt == "pondernet":
            P = torch.stack(p_list, dim=1)           # (B, Tn) halting distribution
            out["halting"] = P.detach()
            steps_axis = torch.arange(1, Tn + 1, device=dev, dtype=P.dtype)
            E_steps = (P * steps_axis[None, :]).sum(dim=1)            # (B,)
            out["steps_per_example"] = E_steps.detach()
            out["n_steps"] = E_steps.mean().item()
            # deterministic halt step = first t with cumulative halt prob >= thresh
            C = P.cumsum(dim=1)
            halt_step = (C >= self.halt_thresh).float().argmax(dim=1)  # first True; 0 if none cross early
            out["answer_logits"] = SL[ar, halt_step]
            out["halt_step"] = (halt_step + 1).detach()
            if targets is not None:
                kl = self._kl_geometric(P).mean()
                out["ponder_kl"] = kl.detach()
                if self.deep_sup_weight == 0 or self.anytime_loss:
                    # PonderNet anytime objective: every step predicts the FINAL answer, weighted by
                    # halt prob. With deep-sup also on (anytime_loss=True), this tests whether halting
                    # emerges at step k on its own (the answer only becomes predictable once t≥k).
                    CE = torch.stack(ce_list, dim=1)     # (B, Tn)
                    task = (P * CE).sum(dim=1).mean()
                    out["loss"] = task + self.ponder_weight * kl
                    out["task_loss"] = task.detach()
                else:
                    # iteration regime: the answer comes from per-step deep supervision (step t -> s_t,
                    # added below), so the anytime-answer term — which would force every step to predict
                    # the FINAL answer and thus conflicts with per-step partials — is OFF.
                    out["loss"] = self.ponder_weight * kl
                    out["task_loss"] = torch.zeros((), device=dev)
                if self.halt_sup_weight > 0 and difficulty is not None:
                    if self.gate_encoding == "structural" and d_pred is not None:
                        hl = F.mse_loss(d_pred, difficulty.float())   # regress target depth d -> k
                    else:
                        tgt = (difficulty - 1).clamp(0, Tn - 1)
                        valid = difficulty <= Tn
                        hl = ((-torch.log(P[ar, tgt] + EPS))[valid].mean()
                              if valid.any() else torch.zeros((), device=dev))
                    out["loss"] = out["loss"] + self.halt_sup_weight * hl
                    out["halt_sup"] = hl.detach()

        else:  # ACT (Graves) — batched mean-field
            halt_p = LAM                              # (B, Tn) per-step halting probs
            cum = halt_p.cumsum(dim=1)
            # N(b) = first step where cumulative >= 1 - eps (clamped to Tn)
            reached = cum >= (1 - self.act_eps)
            N = torch.where(reached.any(dim=1), reached.float().argmax(dim=1), torch.full((B,), Tn - 1, device=dev))
            idx_t = torch.arange(Tn, device=dev)[None, :]
            before = (idx_t < N[:, None]).float()                    # steps strictly before N
            atN = (idx_t == N[:, None]).float()
            R = 1.0 - (halt_p * before).sum(dim=1)                   # remainder at step N
            w = halt_p * before + R[:, None] * atN                   # mean-field weights (sum to 1)
            out["halting"] = w.detach()
            ponder = (N.float() + 1) + R                             # ponder cost rho = N + R (1-indexed)
            out["steps_per_example"] = ponder.detach()
            out["n_steps"] = ponder.mean().item()
            y = (w[:, :, None] * SL).sum(dim=1)                      # mean-field output logits (B,V)
            out["answer_logits"] = y
            out["halt_step"] = (N + 1).detach()
            if targets is not None:
                ce = F.cross_entropy(y, answer, reduction="none")
                task = ce.mean()
                out["loss"] = task + self.ponder_weight * ponder.mean()
                out["task_loss"] = task.detach()
                out["ponder_cost"] = ponder.mean().detach()

        # deep supervision (fair analogue of CoT's intermediate-token supervision):
        # teach loop-step t to compute the t-hop partial. Added on top of the halting loss.
        if (self.deep_sup_weight > 0 and "loss" in out and trajectory is not None
                and difficulty is not None):
            deep = self._deep_sup(SL, trajectory, difficulty, Tn)
            out["loss"] = out["loss"] + self.deep_sup_weight * deep
            out["deep_sup"] = deep.detach()

        return out
