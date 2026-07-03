# looping-llm

A small, controlled testbed for comparing **looping / recurrence philosophies** in language
models, built on top of a faithful re-implementation of the GPT-style decoder from
[FareedKhan-dev/train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch).

The point is **science, not SOTA**. Everything is tiny (n_embed 128–256, 1–2 core blocks) and
runs on Apple MPS or a cheap rented GPU. Total compute budget: **< $100** (see `COSTS.md`).

## The unifying idea

The reference model stacks `N_BLOCKS` *distinct* transformer blocks once. Every looping
philosophy below is, instead, a **loop around one shared `CoreBlock`**:

```
h_{t+1} = CoreBlock(h_t, x_inject)      # x_inject = embedded input, re-injected each step
```

| Variant | Loops over | Halting | Backward | Stresses |
|---|---|---|---|---|
| **vanilla** (baseline) | nothing — N stacked distinct blocks | — | standard | depth-from-params reference |
| **recurrent-depth** | latent state (weight-tied block) | learned gate (ACT / PonderNet) | BPTT / truncated | halting collapse, iteration-count generalization |
| **deq** | latent state until `h*=f(h*,x)` | implicit (solver convergence) | Jacobian-free / implicit | convergence/stability, O(1) memory |
| **refine** | the *output* sequence | fixed `R` (optional learned stop) | standard | global revision vs. autoregression |
| **cot** | generation (scratchpad tokens) | EOS token | standard | observable serial compute; vs/× latent loops |

Matched parameter budget across variants → we measure **depth-vs-params**, not params-vs-params.

## Science questions

1. **Which looping architecture is strongest** on depth-bound reasoning?
2. **CoT vs. looping** — and do they *combine* (latent loops between scratchpad tokens)?
3. **Avoiding halting collapse** (the gate degenerating to always- or never-loop).
4. **Credit assignment** through the loop (full BPTT vs. truncated vs. implicit/phantom grad).
5. **How the latent space changes across loops** (logit-lens / probing the latent trajectory).

## Testbed

Synthetic **depth-bound** tasks where required *sequential* computation scales with a per-example
difficulty knob, so a 1-pass shallow model fails but a looped one succeeds — and we can train on
difficulty ≤ N and test at 2N to measure iteration-count generalization. (Exact task suite finalized
from the grounding pass; see `docs/DESIGN.md`.)

## Layout

```
src/models/   base architecture: mlp, attention, transformer_block (the CoreBlock), base_transformer
src/loops/    the looping controllers (one per philosophy), all wrapping a shared CoreBlock
src/tasks/    synthetic depth-bound task generators
src/train/    training loop, optimizer, schedules
src/eval/     metrics + comparison harness
src/probes/   latent-trajectory interpretability probes
configs/      model + experiment configs
scripts/      entrypoints (train / sweep / compare)
experiments/  experiment definitions
results/      outputs, tables, figures
docs/         DESIGN.md (synthesized spec) + notes
```

## Status

- [x] Scaffold + base architecture (`src/models/`)
- [x] DESIGN.md (+ §5 validated design decisions)
- [x] Synthetic task suite (single-cycle k-hop permutation; induction-head encoding)
- [x] Loop controllers: recurrent-depth (ACT + PonderNet + deep/halt-sup + trunc-BPTT), DEQ, refine, CoT
- [x] Comparison harness + latent probes + plots
- [x] Full 6-way comparison → `results/main/` (Q1, Q2, Q5)
- [x] Q3 halting sweep → `results/halting/`; Q4 credit assignment → `results/credit/`
- [x] Findings written up → `docs/FINDINGS.md` (all 5 questions answered)
- [ ] Optional: larger-S clean iteration-generalization test (remove S=8 periodicity confound)
- [ ] Optional: CoT × latent-loop (Coconut) combination for Q2
- [ ] Optional: targeted GPU sweeps / multi-seed (within budget)

**Key result:** latent recurrent-depth matches CoT accuracy at ~40% params with adaptive ~k-step
silent compute; its latent provably does genuine iterated computation (probe reads s_t at step t,
acc 1.0). See `docs/FINDINGS.md` for all five questions + the hard-won "how to make it learn" recipe.
