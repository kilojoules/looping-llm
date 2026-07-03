# looping-llm

A small, probe-instrumented testbed for comparing **looping / recurrence philosophies** in language
models — and for asking *when a learned iterative computer can know it is done*. Everything is tiny
(n_embed 128–256, weight-tied cores, ~0.5–1.2M params), runs on Apple MPS or a briefly-rented GPU
(local runs are free on MPS; total paid compute to date ≈ $10 of GPU rental; ledger in `COSTS.md`). The point is
**mechanism, not magnitude**: controlled demonstrations with ground-truth intermediates, graded
honestly, never frontier-scale claims.

## Headline result — the halting law

> **Learned self-termination generalizes to unseen depth iff the trained operator's own dynamics park
> the *decoded* state in a *persistent* terminal.** Persistence must be taught to the state, read from
> the decode, and cannot be bought by input encodings, gate features, or latent-geometry criteria.

The evidence chain (each claim tagged by strength in `docs/WRITEUP.md`, which carries per-finding
caveats and the frontier framing):

| Step | Finding | Evidence |
|---|---|---|
| The wall | every learned halting rule fails at unseen iteration depth while the re-applied operator extrapolates (oracle ≈1.0) | multi-task, multi-seed (`results/definitive/`, `generalize/`) |
| The dichotomy | the same parameter-free convergence rule is ~0.85–0.94 OOD on absorbing tasks, chance on count-defined ones | `halt_dichotomy/`, `sink/` |
| Causal proof | flipping ONLY whether the target absorbs flips halting 0.09 → 0.94 OOD (chains identical up to the answer) | `absorb_toggle/` |
| Mechanism | count-defined leaves a knife-edge answer ([1.0, 0, 0…]); absorbing leaves a slow-decay attractor ([1.0, .96, .74…]); the wall survives a fully-crystallized operator | `halt_mechanism/` |
| Persistence, not detectability | a marked-but-transient terminal (content-detectable, non-absorbing) defeats *every* stop rule tried | `predicate/` (negative) |
| Quotient, not latent | no answer state is latent-contractive (ρ>1 everywhere); the attractor lives in the argmax decision region — invisible to SIR and Jacobians alike | `spectral/`, `halt_geometry/` (nulls) |
| Dynamics, not representation | extrapolation-safe depth codes (unary, in-state thermometer) still fail — SGD learns the in-band lookup; only trajectory-taught countdown-to-absorption works (= `until_sink` in disguise) | `countdown/` (negative) |
| Scale inversion | at 7B-with-CoT the dichotomy inverts: tape-counting is perfect to d=24, execution fidelity becomes the wall, and content-detection turns execution-bound; visible terminals invite unfaithful shortcut CoT | `scale_tier2_cot.json`, `scale_tier2b_rho.json` |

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
