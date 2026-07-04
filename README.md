# looping-llm — knowing when a loop is done

**A controlled study of when a neural network that computes by looping can tell that it has finished —
and why that turns out to be a monitoring problem.**

## TL;DR (no background needed)

Modern AI increasingly *thinks longer*: models loop the same step many times, write chain-of-thought, or
run agent loops that revise "until done." I built a tiny, fully-instrumented testbed of such looping
models — small enough (≈1M parameters) to read out exactly what they compute at every step — to ask one
question: **can a looping model learn to know when it's finished?**

The surprising finding: a model can learn to *run its computation deeper than it was ever trained on* —
but it consistently **cannot** learn *when to stop*, and whether it can stop *at all* hinges on one
structural property. If "done" is a **state the computation settles into** (a fixed point it reaches and
stays at), the model can sometimes detect it. If "done" is a **count** ("do exactly k steps"), it
robustly cannot — and no clever way of *telling* it the number k fixes this; the fix has to be built into
what the model is trained to *do*. (A full external code review then found a real flaw in my strongest
positive result and I downgraded it — the correction is in the repo, ⚠️ below. That's a feature, not a
bug: it shows how the work holds up.)

![Past the trained depth, the operator still computes but the learned halt collapses](results/generalize/acc_vs_k.png)

*Read in three seconds: past the depth it was trained to (dashed line), the model can still **compute** the
answer (red — read at the true step) but can no longer **decide when to stop** (green — its learned halt
falls off a cliff right at the training boundary). It knew how; it stopped wrong. This is the clean,
leakage-free version of the core result.*

## Why this is a safety project

As models spend more test-time compute — recurrent depth, chain-of-thought, agents that loop until done —
three monitoring questions sharpen, and this work gives a measured handle on each:

- **Convergence vs. drift.** Can you trust that a loop has actually *finished*, or has it quietly walked
  past the answer? I show "just read at max depth" is **unsafe** — over-iterating corrupts an already-correct
  answer — and that a model's ability to detect its own completion depends on structure it usually lacks.
- **Chain-of-thought faithfulness.** In the one setting where the answer is peekable, the model writes a
  confident reasoning trace that **doesn't reflect its actual computation** — a measured instance of
  unfaithful CoT, exactly where a monitor would be most tempted to trust the trace.
- **Probe-based monitoring.** Reading a model's intermediate "thoughts" with a linear probe is faithful in
  a clean regime but **degrades as the computation superposes** — a concrete bound on when latent-reasoning
  monitors can be relied on.

Everything is deliberately tiny (mechanism, not magnitude; ground-truth intermediates; graded honestly,
never frontier-scale claims). Local runs are free on Apple MPS; total paid compute ≈ $10 of rented GPU.

## The result, precisely — the halting law

The **robust, clean half** (not leakage-affected):

> **Count-defined stopping ("stop after exactly k steps") *robustly* fails to extrapolate to unseen depth
> — consistently across tasks, seeds, and every fix tried (extrapolation-safe input encodings, gate
> features, latent-geometry criteria) — and the failure is in the trained dynamics, not the
> representation.** (A strong empirical result across the suite, not a formal theorem.)

The **positive half — genuine but downgraded** (external review, 2026-07-04):

> A *persistent decoded terminal* is the mechanism by which a loop stops on content (shown genuine in
> distribution: the model executes and convergence-halts on the accumulated answer, not a leak). But its
> **out-of-distribution extrapolation is not cleanly established** — the strongest positive
> (`absorb_toggle`) let the answer leak from the input table, and the leakage-resistant re-test doesn't
> extrapolate at this scale. Treat "content-detectable halting *extrapolates*" as **suggestive, confounded**,
> not proven. (See `docs/WRITEUP.md` frames `absorb-toggle` ⚠️ and `leakage-payload`.)

The evidence chain (each claim tagged by strength in `docs/WRITEUP.md`, which carries per-finding caveats):

| Step | Finding | Evidence | Status |
|---|---|---|---|
| The wall | every learned halting rule fails at unseen iteration depth while the re-applied operator extrapolates | `results/definitive/`, `generalize/` | clean |
| The dichotomy | a parameter-free convergence rule is high OOD on absorbing tasks, chance on count-defined ones | `halt_dichotomy/`, `sink/` | content-side **leakage-confounded** |
| "Causal" proof | flipping whether the target absorbs flips halting 0.09→0.94 OOD | `absorb_toggle/` | **real in-dist, leakage-assisted OOD** (downgraded) |
| Leakage control | path-accumulated payload (table-scan → 1/P): mechanism genuine in-dist, OOD untestable (operator won't extrapolate on the multi-track task, 6 seeds) | `halting_payload/` (codex) | the honest re-test |
| Mechanism | count-defined = knife-edge answer; absorbing = slow-decay attractor; wall survives a crystallized *count* operator | `halt_mechanism/` | count-side clean; sink-side leakage-affected |
| Persistence, not detectability | a marked-but-transient terminal defeats *every* stop rule | `predicate/` (negative) | clean |
| Quotient, not latent | no answer state is latent-contractive (ρ>1); attractor lives in the argmax region — invisible to SIR and Jacobians | `spectral/`, `halt_geometry/` (nulls) | clean |
| Dynamics, not representation | extrapolation-safe depth codes still fail; only trajectory-taught countdown-to-absorption works | `countdown/` (negative) | clean |
| Scale inversion | 7B-with-CoT: tape-counting perfect to d=24, execution fidelity becomes the wall; visible terminals invite unfaithful shortcut CoT | `scale_tier2_cot.json`, `scale_tier2b_rho.json` | clean (no self-loop leak) |

The scale tiers (Huginn-3.5B capability floor; Qwen2.5-7B CoT inversion; specs for the untested tier)
are in `docs/SCALE_PLAN.md`. The one-line synthesis across media: **the easy stopping criterion is the
one the computational medium provides natively** — latent dynamics give attractor-detection but no
counter; a visible tape gives counting but makes content-detection contingent on execution.

## Other findings that survive review

- **The loop's win is the per-step signal, not the architecture** — answer-only loops wall like vanilla;
  one intermediate anchor + endpoint suffices and ~25% label noise is tolerated (D2 + dose-response).
- **Input re-injection, not weight-tying, is the active ingredient** (1D and 2D maze agree).
- **A latent register and a CoT token are interchangeable down to ~log₂(S) bits** (bandwidth crossover;
  carry ~1–2 dims tighter than decode).
- **The decoded partial is causally load-bearing** (interchange-patching steers to the exact
  continuation), degrading under forced superposition — a bound on probe-based monitoring.
- **Over-iteration is finite-horizon drift, not a recoverable cycle** — "read at max depth" is unsafe.

`docs/WRITEUP.md` is the source of truth (every finding: structural claim / at-scale prediction /
what-it-cannot-say, graded candidate-mechanism → suggestive → speculative). `docs/FINDINGS.md` holds the
earlier five-question study; `docs/EXPERIMENTS.md` the experiment portfolio; `docs/DESIGN.md` the
testbed design and the hard-won "make a tiny loop learn at all" recipe.

## The testbed

Every philosophy is a loop around one shared `CoreBlock` (`h_{t+1} = CoreBlock(h_t, x_inject)`), at
matched parameter budget, on synthetic depth-bound tasks with ground-truth intermediate states (so
probes read the latent trajectory against known partials):

| Variant (`src/loops/`) | Loops over | Halting |
|---|---|---|
| vanilla (baseline) | nothing — N distinct blocks | — |
| recurrent-depth | latent state (weight-tied) | PonderNet/ACT gate, deep/halt-sup, content/convergence reads |
| deq | latent state to fixed point | solver convergence |
| refine | the output sequence | fixed R passes |
| cot | scratchpad tokens | answer/EOS |

Tasks (`src/tasks/`): single-cycle k-hop permutation (+ absorbing / unary / dual-track / delayed-recall /
predicate-target variants), parity, S5 composition, until_sink, kv-recall, 2D maze.

## Layout

```
src/models|loops|tasks|train|eval|probes/   architecture, loop controllers, tasks, harness, probes
configs/  experiments/                      model + experiment configs
scripts/                                    34 experiment entrypoints (exp_*.py)
scripts/scale/                              GPU-box probes (Huginn, Qwen CoT dichotomy)
results/                                    one dir of JSONs per experiment
docs/                                       WRITEUP (source of truth), FINDINGS, EXPERIMENTS, DESIGN, SCALE_PLAN
.claude/skills/converge/                    the halting law, as an agent-loop discipline
```

## Reproduce

```bash
pip install -r requirements.txt                       # torch (MPS is fine), numpy, sklearn, matplotlib
python scripts/exp_absorb_toggle.py                   # the causal flip (0.09 -> 0.94)
python scripts/exp_halt_mechanism.py                  # knife-edge vs attractor + halt-statistic bake-off
python scripts/exp_generalize.py                      # operator/control dissociation, periodicity-free
```

Experiments are env-parameterized (see each script's docstring), resumable, and save incrementally.

## Status

- [x] Five-question study (architectures, CoT×loop, halting collapse, credit assignment, latent probes)
- [x] Halting campaign: dichotomy → causal toggle → mechanism → three sharpening negatives → the law
- [x] Scale tiers 1–2 (Huginn floor; 7B CoT inversion); Tier 3 specced, gated (`docs/SCALE_PLAN.md`)
- [ ] Scope-wideners (composition/weakest-link, halt-as-verifier, diversity, anytime profiles)
- [ ] External review pass; narrative restructure around the law ("Knowing When You're Done")

---

*This README was revised to a fixed point under its own law (see `.claude/skills/converge/`): a
declared artifact-level rubric, iterated until an evaluation pass requested zero changes.*
