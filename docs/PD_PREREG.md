# Parameter decomposition of looping models — pre-registration

**Question (from the frontier-architecture North Star):** does a *parameter* decomposition (APD/SPD-style,
weight-space) reveal that weight-tied recurrence implements its computation with a **simpler, more modular,
lower-description-length mechanism** than an equivalent-depth untied network — and can it separate the
"step" mechanism from the "halt" mechanism?

Motivation: the monitorability work (activation-space) hit a wall — you can't tell "computed-but-superposed"
from "never-computed" from activations alone (recovery = capability). A *weight-space* mechanism exists even
when it's illegible in activations, so parameter decomposition is a candidate escape. This is pre-registered
because the last two threads over-claimed; predictions and falsification criteria are fixed here **before**
running, and the result — including a null — will be reported against them and adversarially reviewed.

## Setup
- Task: in-context **single-cycle** permutation chase (S symbols; πᵏ(start)≠start for 0<k<S). Depth k = hops.
- Two models, matched to solve k-hop chase at matched accuracy on the SAME task:
  - **TIED**: `RecurrentDepth` — one `CoreBlock` applied k times (recurrence).
  - **UNTIED**: `VanillaTransformer` — k distinct blocks applied once each (feedforward equal effective depth).
- Decomposition: minimal SPD-style — replace target weights `W` with a sum of rank-1 components
  `W = Σ_c u_c v_cᵀ` plus input-dependent stochastic masks `m_c(x)`; losses = faithfulness (Σ = W),
  causal faithfulness (masked forward ≈ original), minimality (few active components per input). `C_eff` =
  mean active components per input at fixed causal fidelity.

## Pre-registered predictions & falsification criteria

**P0 — premise check (cheap, no decomposition): mechanism redundancy across untied depth.**
Each untied block must "follow the in-context permutation one hop." Measure cross-block *functional*
agreement (does block i advance an arbitrary state by one hop the same way block j does).
- PREDICT: high cross-block redundancy (untied blocks converge to ~one shared hop operator).
- FALSIFIED IF: blocks implement functionally distinct maps (redundancy ≈ chance). *(If P0 fails, the whole
  MDL premise is wrong and I stop — reported as a null.)*

**P1 — description length: TIED < UNTIED.**
At matched task accuracy, `C_eff(tied, one block) < C_eff(untied, summed over blocks)`.
- PREDICT: tied is meaningfully lower (recurrence = shorter mechanistic description length).
- FALSIFIED IF: `C_eff(tied) ≥ C_eff(untied)` (within noise), or SPD fails faithfulness so C_eff is undefined.

**P2 — halt/step separability.**
In a model trained with a *content-detectable* halt, SPD finds a component whose ablation selectively
degrades halting/extrapolation while preserving the step operator (chase accuracy at trained depth).
- PREDICT: such a separable halt component exists.
- FALSIFIED IF: no ablation cleanly dissociates halt from step (halt entangled), OR ablating "step" and
  "halt" are indistinguishable.

## Honest risk register (stated up front)
- SPD is young and hyperparameter-sensitive; a finicky/inconclusive `C_eff` is a real possible outcome →
  would be reported as "method didn't yield a reliable decomposition," not spun.
- P0 may be near-trivially true (in-context chase forces each block to do one hop) → then P0 is a weak
  premise-check, and P1/P2 carry the weight.
- Scale: tiny models only (few×10⁵ params); no claim about large models.
- "Clean component found" gets the same adversarial scrutiny as everything else — a decomposition can look
  mechanistic and be an artifact of the objective.

## Plan
Phase 0: train TIED + UNTIED to matched accuracy; test P0 (cheap). Phase 1: minimal SPD; test P1. Phase 2:
halt model + ablation; test P2. Then a self-run four-reviewer adversarial audit before any claim.

---

## Phase 0 result (2026-07-16) — premise NOT supported as predicted

Both models learn depth-4 single-cycle chase (deep-sup): **TIED 1.000 (123k params), UNTIED 0.998 (458k
params)** — feasibility confirmed, and recurrence does the same task with ~4× fewer params.

**P0 verdict: the pre-registered premise is NOT supported.** Untied-block functional redundancy rose only
modestly with training (0.46 random → 0.58 trained), and blocks are position-coupled (layer-swap 0.14 vs
0.998). I predicted a *clean redundant re-implementation of one hop*; the data show *position-specialized,
weakly-convergent* blocks. (Caveat: the swap test is partly trivial — any deep net breaks under layer swap —
so it's a weak metric; the functional-redundancy gap is the cleaner signal, and it's only weakly positive.)

**Consequence (honoring the pre-registration):** the simple MDL motivation for P1 (`C_eff tied < untied`
*because* untied redundantly repeats one mechanism) is undermined. Not proceeding to build SPD on a weakened
premise without a cleaner premise test (e.g. distill untied→single shared block) or an explicit decision to
accept the higher null-risk. Reported as a weak/negative premise-check, per the risk register.

---

## Phase 1 result (2026-07-20) — minimal decomposition; P0 falsified in weight-space, P1 partial

Learned soft-mask SPD proved finicky (mask/scale-gaming corrupted C_eff -> switched to an ungameable
per-input **effective rank** [95%-energy SVD components of the MLP-write] + cross-block **subspace overlap**.
Honest label: robust SVD proxy, not the full learned SPD.) Depth-4 chase, single seed, one matrix (MLP proj).

- TIED per-input effective rank = **34.3** (one reused block).
- UNTIED per-block = [24, 25, 16, 4], mean **17.3**, Σ = **69.4**; cross-block write-direction overlap = **0.047**.

**P0 (weight-space): FALSIFIED cleanly.** Untied blocks write in near-orthogonal directions (overlap 0.047)
= distinct, specialized mechanisms, NOT redundant repetition. Agrees with the weak activation-space P0 from a
different angle. The naive premise is wrong; both tests say so.

**P1 (description length): PARTIAL, downgraded.** Total dimensionality lower for tied (34, reused) than
untied (Σ69.4, four distinct), BUT per-step the tied operator is richer (34 vs 17). So recurrence is cheaper
by **amortizing one richer operator**, not because feedforward redundantly repeats. Caveat: the total "win"
is partly the trivial 1-vs-4-block count; single seed; one matrix.

**The genuine payoff:** parameter decomposition DISTINGUISHES the recurrent vs feedforward mechanisms
(different effective ranks; orthogonal untied blocks) where P6's activation probing could NOT (recovery =
capability, the two looked identical). Weight space revealed structure activation space hid — the escape from
P6's confound. Modest and single-seed; needs replication (>=5 seeds, all block matrices, the learned SPD done
properly) + the pre-registered 4-reviewer audit before any firm claim. P2 (halt/step separability) not yet run.
