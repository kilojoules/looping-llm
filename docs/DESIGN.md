# DESIGN — looping-llm

Synthesized implementation spec. Equation-level where it matters. Citations are to be
re-verified in the review/grounding workflow (arXiv ids reconstructed from memory).

---

## 0. Unifying contract

Everything loops one shared `CoreBlock` with signature `h_next = core(h, x_inject)`, where
`x_inject = embed(input)` is re-injected each step. The vanilla baseline is the degenerate
case: `N` *distinct* blocks applied once, no weight tying, no input re-injection.

Forward returns a dict: `{logits, loss?, n_steps, ...telemetry}`. Telemetry is variant-specific
(halting probs, ponder cost, solver residual, refine passes) and is what the harness/probes read.

---

## 1. Testbed: synthetic depth-bound tasks

All tasks share: an alphabet of `S` symbols, a per-example **difficulty knob**, and clean
**train-short / test-long** splits. Each problem instance renders to three *views* so every
variant trains on the *same underlying problem*:

- **latent view** — input tokens → single answer token at the final position (vanilla, recurrent, deq).
- **cot view** — input tokens + `[THINK]` → autoregressively emit the intermediate trajectory, then the answer (cot).
- **refine view** — input tokens + `k` answer slots → fill/revise the trajectory non-autoregressively (refine).

### Task A — `iterated_permutation` (primary; pointer-chasing / k-hop)
A random permutation `π` over `S` symbols, a start symbol `s`, a hop count `k`.
Target: `π^k(s)` (apply π, k times). Computing it requires `k` sequential lookups → genuinely
depth-`k` bound (Liu et al. 2022, "Transformers Learn Shortcuts to Automata", arXiv:2210.10749).

Token layout (latent view), all in one vocab:
```
[BOS] t_0 t_1 ... t_{S-1} [SEP] <start=s> [HOP=k] [ANS]
                                                     ^-- predict π^k(s) here; everything else ignored
```
`t_i = π(i)` (a symbol token); `[HOP=k]` is one of `K_max` hop tokens. Trajectory ground truth
`s_0=s, s_1=π(s), …, s_k=π^k(s)` is stored on the instance — it is the CoT/refine target AND the
probe label for "does loop-step t encode the t-hop partial result?".

Two difficulty regimes:
- `fixed_k`: k is given as a token (model knows how deep to go → clean halting-vs-k correlation).
- `until_sink`: chase until reaching a marked absorbing symbol; path length is **not** given
  (model must discover when to stop → harder, more honest adaptive-halting test).

### Task B — `parity` (sanity / classic ACT benchmark)
Input: `n` bits. Target: prefix parity at each position (seq-to-seq) or total parity (answer view).
Difficulty = `n`. Canonical depth/length-generalization stressor.

### Task C — `s5_composition` (rigorous; no shortcut exists)
Compose `n` permutations drawn from generators of `S_5`. `S_5` is **non-solvable** ⇒ the word
problem is NC1-complete ⇒ no constant-depth shortcut (Liu et al. 2022; Merrill & Sabharwal 2024,
arXiv:2310.07923). Difficulty = `n`. This is where looping should *most* clearly beat fixed depth.

### Splits for iteration-count generalization
Train on difficulty `d ≤ N` (default N=8), evaluate on held-out `d ∈ {N .. 2N}` (e.g. 16). The
question: does a model that learned to loop up to N gracefully use *more* loops at test for 2N?

---

## 2. Variant specs

### 2.1 Vanilla baseline (`models/base_transformer.py`) — done
`N` distinct stacked blocks. Depth-from-parameters reference. `n_steps := N`.

### 2.2 Recurrent-depth + adaptive halting (`loops/recurrent.py`)
One weight-tied `CoreBlock` (`inject='concat'`, Geiping recurrent-depth style, arXiv:2502.05171),
applied up to `T_max` steps. Latent init `h_0` random (path independence) or learned/zero.

Two halting mechanisms (selectable):

**PonderNet (default — stable; Banino et al. 2021, arXiv:2107.05407).**
At each step `t` produce a halting prob `λ_t = σ(w·h_t[readout])` and a prediction `ŷ_t = readout(h_t)`.
Halting is a Markov chain: probability of halting *exactly* at step `t` is
```
p_t = λ_t · Π_{j<t} (1 − λ_j)          (with p_{T_max} taking the remaining mass)
```
Loss (trains every step, weighted by how likely we are to stop there, + a prior that fixes compute):
```
L = Σ_t p_t · CE(ŷ_t, y*)   +   β · KL( p_·  ||  Geometric(λ_p) )
```
The geometric prior `Geometric(λ_p)` (with `λ_p` ≈ 1/E[steps]) is what **prevents collapse**: it
pulls the halting distribution toward a target mean compute instead of letting it run to 0 or T_max.
Inference: step until cumulative halt prob crosses a threshold, or take `argmax_t p_t`, or run to a
chosen budget. Reported compute = `E[t] = Σ_t t·p_t`.

**ACT (ablation — Graves 2016, arXiv:1603.08983).**
Halting unit `h^t = σ(W h_t)`; accumulate until `Σ h ≥ 1−ε`; remainder `R(N)=1−Σ_{t<N} h^t`;
ponder cost `ρ = N + R`; mean-field output = halt-weighted sum of states. Loss `L = CE + τ·ρ`.
ACT is the *known-finicky* baseline — `τ` is dataset-sensitive and it collapses easily. We keep it
precisely to **demonstrate** the collapse problem and contrast with PonderNet.

**Credit-assignment knob.** `backprop='full' | 'trunc:k' | 'noloop'`:
- `full`: BPTT through all steps.
- `trunc:k`: detach `h` except the last `k` steps (Geiping trains through the last few only).
- This is the lever for science-question 4. We compare accuracy / grad-noise / wall-clock.

Telemetry: per-step `λ_t`, `p_t`, `E[steps]`, per-step predictions `ŷ_t` (for the latent probe).

### 2.3 DEQ fixed-point (`loops/deq.py`)
`f(h,x)=core(h,x_inject)`. Solve `h* = f(h*,x)`.
- **Forward:** fixed-point / Anderson-accelerated iteration under `no_grad` until
  `‖f(h)−h‖/‖h‖ < tol` or `max_iter`. Track residual trajectory.
- **Backward (default = Jacobian-Free / phantom; Fung et al. JFB arXiv:2103.12803; Geng et al.
  arXiv:2111.05177):** `h* = solver(...).detach(); h* = f(h*, x)` — one extra step *with* grad;
  gradients flow only through it. Cheap, O(1) memory, far more stable at small scale than exact.
- **Backward (optional = exact implicit diff):** `dL/dθ` via `(I − J_f)^{-T} v` solved with a second
  fixed-point/Broyden iteration, wired through a custom `autograd.Function`. Provided as ablation.
- **Stability:** input injection (already in CoreBlock), optional weight normalization / update
  scaling `h ← (1−α)h + α f(h)`; if it diverges, add spectral norm or Jacobian regularization
  (Bai et al. 2021, arXiv:2106.14342).
- Telemetry: `n_solver_iters`, final residual, `converged` flag, residual curve.

### 2.4 Iterative refinement (`loops/refine.py`)
Loops over the **output**, not the latent. Bidirectional (`causal=False`) small trunk reused each pass.
Recipe = Mask-Predict / SUNDAE hybrid (Ghazvininejad et al. 2019 arXiv:1904.09324; Savinov et al.
2022 arXiv:2112.06749) over the `k` trajectory slots:
- **Train:** corrupt target trajectory by masking a random fraction (schedule); predict all slots;
  CE on masked slots. Optional 2-step unroll with logits self-conditioning (SUNDAE) for robustness.
- **Infer:** start all-`[MASK]`; `R` passes; each pass re-predict, keep top-confidence tokens, re-mask
  the rest (Mask-Predict). Answer = final last-slot value.
- Telemetry: per-pass changed-token count, per-pass accuracy, `R`.
- Pitfalls: model ignoring its own draft (mitigate with self-conditioning), oscillation (track changes).

### 2.5 CoT baseline + CoT×loop (`loops/cot.py`)
Autoregressive emit of the trajectory as scratchpad tokens, then the answer (Nye et al. 2021
arXiv:2112.00114). Compute = #emitted tokens (≈ k). This is the **observable** serial-compute
comparator. The theory (Feng et al. 2023 arXiv:2305.15408; Merrill & Sabharwal 2024
arXiv:2310.07923): CoT adds serial steps ≈ tokens, so ~1 CoT token buys ~1 unit of depth — directly
comparable to one latent loop.
- **Combination (Coconut-style; Hao et al. 2024 arXiv:2412.06769):** run `J` latent core loops
  between emitted tokens — latent reasoning *inside* each explicit step. Studies redundancy vs.
  complementarity and the supervision asymmetry (CE supervises emitted tokens, not silent loops).

---

## 3. Metrics & probes

**Performance:** exact-match accuracy vs. difficulty `d`; train-d vs. test-d (generalization gap).
**Compute:** `E[steps]`/solver-iters/refine-passes/CoT-tokens vs. `d`, and their **correlation with d**
(does compute adapt to difficulty?). Param-count parity check across variants. Wall-clock/sample.
**Collapse detector (Q3):** flag if halting distribution mass concentrates at step 1 (never loop) or
T_max (always loop), or if Var[E[steps]] across difficulties ≈ 0 (compute doesn't adapt). Sweep ponder
weight `β`/`τ` and plot accuracy & E[steps] — ACT should show the brittle cliff, PonderNet a plateau.
**Credit assignment (Q4):** `full` vs `trunc:k` vs `noloop` on the recurrent model — accuracy, gradient
variance, memory, wall-clock; plus DEQ JFB vs implicit.
**Latent trajectory (Q5):**
- *Logit lens:* decode each step's latent `ŷ_t = readout(h_t)`; track when the answer token first
  becomes argmax and whether it stays (does it *reason* or *smooth*?).
- *Distance-to-answer:* `‖h_t − h_final‖` and CE(ŷ_t, y*) per step → convergence curve.
- *Intermediate-state probe:* train a linear probe on `h_t[readout]` to predict the true t-hop partial
  `s_t = π^t(s)`. If step-t latent linearly encodes `s_t`, the loop is doing genuine iterated computation,
  not answer-smoothing. (We have exact `s_t` labels from the instance.)

---

## 4. Experiment matrix (ordered by value; MPS unless noted)

| # | Question | Runs | Where |
|---|----------|------|-------|
| E0 | smoke: each variant learns `iterated_permutation` (k≤8) | 5 variants ×1 seed | MPS |
| E1 | Q1 which is strongest: acc vs k, all variants, matched params | 5 × 3 seeds | MPS |
| E2 | Q1+gen: train k≤8 test k≤16 (iteration-count generalization) | 5 × 3 seeds | MPS |
| E3 | Q3 collapse: PonderNet vs ACT, sweep β/τ; E[steps] vs k | ~24 runs | MPS→GPU if slow |
| E4 | Q4 credit assignment: full vs trunc:{1,2,4} vs noloop | ~12 runs | MPS |
| E5 | Q5 latent probes on best recurrent model | analysis | MPS |
| E6 | Q2 CoT vs loop vs combined, FLOP/param-matched | ~9 runs | MPS |
| E7 | confirm trends on `s5_composition` (hardest) | best 3 variants | GPU maybe |

Budget: E0–E6 are seconds-to-minutes each on MPS ⇒ ~$0. GPU only if a sweep exceeds ~1h locally.

---

## 5. Validated design decisions (discovered during implementation)

These were forced by the data, not chosen a priori:

1. **Single-cycle permutations (not random).** Random permutations admit a trivial shortcut:
   predict answer = start symbol, which scores `P(cycle-length(s) divides k)` — e.g. 0.33 at k=6
   for S=12. Models exploited exactly this (accuracy matched the copy-baseline for k≥2 while only
   k=1 was genuinely learned). `cycle_type='single'` makes π one S-cycle, so π^k(s)≠s for 0<k<S;
   copy-baseline ≈ 0 and accuracy is an honest depth-k measure.

2. **Induction-head table encoding.** The permutation is fed as interleaved `[key, value]` pairs
   so a lookup is content-matching (match symbol → copy next) — the mechanism transformers learn
   readily — rather than value→position matching (which barely trained).

3. **Two supervision regimes (this is the spine of the comparison).**
   - **Answer-only** (vanilla, recurrent-ds0, DEQ): a single supervised answer token. Tests whether
     the architecture can *discover* multi-hop from sparse signal. Empirically a hard wall:
     fixed-depth vanilla (6 layers) learns k=1 perfectly, k=2 partially (~0.5), and **fails k≥3**
     even within the training range — SGD finds the shallow shortcut and can't reach deep composition.
   - **Intermediate supervision** (recurrent-ds1 via deep supervision, refine, cot): each step/slot/
     token is supervised with its partial. This is the *fair* setting for CoT-vs-loop, because CoT
     and refine inherently get intermediate-token supervision, so latent loops are granted the
     equivalent (deep supervision: loop-step t trained to compute the t-hop partial s_t).
   The two regimes map cleanly onto the science questions and keep the comparison honest.

4. **DEQ is mismatched to bounded-k tasks.** A fixed point is k→∞ iteration; `fixed_k` wants exactly
   k. Expect DEQ to underperform here and to be the natural fit for the `until_sink` (absorbing-state)
   variant instead — a finding, not a bug.
