# FINDINGS

Running log of results, organized by science question. Each entry: setup → result → reading.
Tasks/metrics defined in `docs/DESIGN.md`. All accuracies are exact-match on the single-cycle
`iterated_permutation` task unless noted. Tiny scale (n_embed=128, ≤2-block core), MPS, 1 seed.

## TL;DR — answers to the five questions
1. **Strongest looping architecture:** latent recurrent-depth. Matches CoT's perfect k≤6 accuracy
   with ~40% of the params, reasoning silently with adaptive ~k-step compute. DEQ fails (bounded-k
   mismatch); output-refinement fails (sequential-dependency mismatch); fixed-depth walls at k≈3.
2. **CoT vs looping:** equal accuracy on trained depths; loop is cheaper + adaptive but unobservable,
   CoT is costlier (k tokens) but observable/supervisable. The trade is real, not hypothetical.
3. **Halting collapse:** unsupervised ACT/PonderNet *always* collapse to a fixed compute level (the
   prior is a dial, not adaptivity). True `E[steps]≈k` needs learnable computation (deep-sup) **and**
   an explicit halt signal — the two are inseparable.
4. **Credit assignment:** full BPTT through the loop is required; truncating to the last 1–4 steps
   collapses accuracy and explodes gradients (0.76→~46). Local supervision does not substitute.
5. **What the latent does:** genuine iterated computation — loop-step t linearly encodes the true
   t-hop partial s_t at accuracy 1.0, and the answer emerges progressively (not pre-decided).

**Cross-cutting:** the "iteration-count generalization wall" is really a *control* wall — the learned
computation extrapolates to more loops than trained (oracle@k: 8→1.0, 10→0.95), but the learned
halting does not. And looping helps **only with intermediate supervision**: architecture alone
(recurrent answer-only) ≈ fixed-depth vanilla.

## Testbed validation (the task is honest + depth-bound)
- Random permutations leak a "copy the start" shortcut → switched to single S-cycles (copy-baseline
  ≈ 0 for k<S). Confirmed: copy_baseline_acc(k=4)=0.000.
- **Fixed-depth vanilla (6 layers, answer-only) learns k=1→1.0, k=2→0.52, k≥3→chance.** So the task
  is genuinely depth/optimization-bound: a fixed shallow model cannot reach deep composition from a
  single supervised answer token. This is the wall the looping variants must climb.

## Recurrent machinery — what makes a tiny looped model actually learn (k=1 probes, S=8, cw=2)
Getting a weight-tied recurrent core to learn even ONE hop took three non-obvious fixes. Isolated
on k=1 with oracle (read true step) vs learned-halt accuracy:
- **Capacity is NOT the bottleneck.** Plain vanilla learns k=1 at 1.0 with as few as 2 layers.
- **Input injection matters enormously.** `concat([h,x])→in_proj` with random init mangles the
  input at step 1 → oracle@1 only **0.49–0.73**. Switching to `add` injection + **zero init**
  (feed x straight through) → oracle@1 = **1.0**, perstep [1.0,1.0,1.0]. (Equivalently: init the
  concat in_proj as pass-through `[0|I]`.) This is the single biggest lever.
- **Halting gradients corrupt the computation.** Unsupervised PonderNet halting reads the wrong
  step (learned-halt ≈ chance while oracle is high). Adding halt-supervision aligns it (L→O) but
  *halving* oracle (0.73→0.49) — the gate's gradient flows into the shared core. Fix: **detach the
  halt-head input** so halting trains the gate only. (PonderNet/ACT anytime term must also be OFF
  under deep supervision — see DESIGN §5.)
- **Adaptive halting needs a step counter AND the target k as gate inputs.** The gate can only
  fire "at step k" if it can compute `t == k`. That requires (a) a per-step **timestep embedding**
  (the recurrence has no inherent counter), (b) a **2-layer MLP** gate (a linear layer can't do the
  comparison), and (c) the **hop-token (k) embedding fed to the gate** — k is NOT retained in the
  deep-supervised latent (which encodes the partial s_t, for which k is irrelevant). With a linear
  gate, or without the k-signal, `E[steps]` stays flat ~2 regardless of k (collapse). With all three:
  at curriculum k≤3, **acc=1.0 for k=1,2,3 and E[steps]={1.04, 1.98, 2.91}** — the gate spends almost
  exactly k steps. Adaptive compute is achievable; the recipe is specific.

Winning recurrent recipe: `inject=add, init=zero, cw≥2, timestep-embedding, deep-sup for computation,
detached MLP halt-head fed [latent, step-emb, hop(k)-emb] + halt-sup for stopping`.

## Q1 — Which looping architecture is strongest?
Single-cycle `iterated_permutation`, S=8 (chance 0.125), train k≤6, 2500 steps, 1 seed.
Exact-match accuracy vs hop-count k (learned-halt / inference accuracy):

| variant | params | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | regime |
|---|---|---|---|---|---|---|---|---|
| **recurrent** (latent loop + adaptive halt) | **476K** | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | intermediate |
| **cot** (scratchpad tokens) | 1212K | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | intermediate |
| vanilla (fixed depth) | 1212K | 1.0 | 1.00 | 0.68 | 0.29 | 0.23 | 0.24 | answer-only |
| recurrent_ao (latent loop, answer-only) | 476K | 1.0 | 0.91 | 0.45 | 0.26 | 0.22 | 0.22 | answer-only |
| refine (output loop, Mask-Predict) | 419K | 0.44 | 0.35 | 0.25 | 0.25 | 0.14 | 0.24 | intermediate |
| deq (fixed-point, k→∞) | 419K | 0.13 | 0.13 | 0.12 | 0.10 | 0.11 | 0.11 | answer-only |

Two clean control results: **(a) latent looping WITHOUT intermediate supervision (recurrent_ao) is
no better than fixed-depth vanilla** — both wall at k≈2–3, so the architecture alone buys nothing;
the win is from deep supervision. **(b) DEQ is at chance everywhere** — a single equilibrium state
cannot encode "exactly k hops"; fixed-point looping is mismatched to bounded-step reasoning (its
natural home is the until-convergence / `until_sink` variant).

**Headline:** latent recurrent-depth is the strongest looping architecture — it matches CoT's perfect
accuracy on every trained depth while using **~40% of the parameters** and reasoning **silently** in
latent space, spending **~k loop steps** (adaptive compute, `E[steps]={1:1.0, 4:4.0, 6:6.0}`). Fixed
depth (vanilla) hits a hard wall at k≈3; output-refinement (refine) is weak because the task is
strictly sequential (each token needs its predecessor — parallel revision can't bootstrap that).

## Q2 — CoT vs. looping (and combined)?
- **Equivalent accuracy, very different cost/observability.** On trained depths both CoT and the
  latent recurrent model are perfect. CoT spends k *emitted tokens* (observable, supervisable by RL);
  the recurrent model spends k *silent latent steps* (cheaper — no vocab projection per step, ~⅓ the
  params — but unobservable). This is exactly the visibility/efficiency trade the prompt flagged.
- Both fail extrapolation beyond train k (k=8,10) — but note the S=8 periodicity confound (answer is
  periodic in k with period 8); a clean iteration-generalization test needs larger S (see Q-E2 TODO).
- **Combined (Coconut-style latent loops between CoT tokens): TODO** (`cot latent_loops>0`).

## Q3 — Avoiding halting collapse (always/never loop)?
Recurrent model, vary the halting mechanism (S=8, train k≤6, eval with up to 16 loops):

| halting config | acc k=3 / k=6 | E[steps] for k=1,3,6 | adapts to k? |
|---|---|---|---|
| PonderNet, no prior (w=0) | 0.18 / 0.17 | 16, 16, 16 | no — **always-loop collapse** |
| PonderNet, prior w=0.01 | 0.22 / 0.20 | 4.8, 4.8, 4.8 | no — flat ~5 |
| PonderNet, prior w=0.1 | 0.25 / 0.18 | 3.4, 4.1, 3.8 | no — flat ~4 |
| ACT, τ=0.01 | 0.19 / 0.20 | 2.0, 2.0, 2.0 | no — flat ~2 |
| **deep-sup + halt-sup** | **1.00 / 1.00** | **1.1, 3.0, 5.8** | **yes — E[steps] ≈ k** |

**Two coupled findings:**
1. **Unsupervised halting never adapts to difficulty.** PonderNet/ACT collapse to a *fixed* compute
   level — runaway (16, no prior), or pinned flat by the prior/penalty (5, 4, 2). The geometric prior
   weight is a **compute dial, not an adaptivity mechanism**: it moves the mean but `E[steps]` stays
   flat across k. (The script's std-threshold "adaptive" label is a false positive on the ~5/~4 rows;
   the raw E[steps] are flat.)
2. **Adaptivity requires learnable computation + a halt signal.** Only when the per-step computation
   is learnable (deep supervision) AND the gate is told when to stop (halt-sup) does `E[steps]≈k`
   appear — *and* this is the only config that actually solves the task (others sit at chance for
   k≥3 regardless of halting). The two are inseparable: a gate can only learn "am I done?" if the
   steps produce meaningful partials to read. This is exactly why naive ACT/PonderNet halting is
   "notoriously unstable" — without a learnable target the halting signal is undefined.

## Q4 — Credit assignment through the loop?
Same recurrent model (deep-sup + halt-sup), vary backprop horizon through the loop (S=8, train k≤6):

| backprop | k=1 | k=2 | k=6 | oracle@8 | grad-norm | verdict |
|---|---|---|---|---|---|---|
| **full BPTT** | 1.0 | 1.0 | 1.0 | 0.97 | **0.76** | works |
| trunc horizon=4 | 1.0 | 0.45 | 0.18 | 0.03 | 29.6 | collapses |
| trunc horizon=2 | 1.0 | 0.41 | 0.12 | 0.15 | 45.6 | collapses |
| trunc horizon=1 | 1.0 | 0.09 | 0.14 | 0.15 | 46.6 | collapses |

**Full backprop through the loop is required.** Truncation collapses accuracy beyond k≈1–2 AND
explodes gradients (0.76 → ~46). Even though deep supervision gives each step a *local* gradient,
that only learns the first hop or two — assembling the full k-step computation needs gradients that
flow through the whole loop. So local supervision does NOT sidestep the credit-assignment problem;
it's the real wall the prompt named. (This is also why DEQ's implicit/O(1)-memory gradient is
attractive in principle — though here DEQ fails for the orthogonal bounded-k reason.)

## Q5 — How does the latent change across loops?  ★ cleanest result
Linear probes on the recurrent model's per-step latent at the readout position:
- **Intermediate-state probe — can we read the true t-hop partial s_t from h_t?**
  `s_t @ step t = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]` (steps 1–8). **Perfect.** The latent at
  loop-step t linearly encodes exactly the t-hop partial result → the loop performs **genuine
  iterated computation**, not smoothing toward a pre-decided answer.
- **Is the FINAL answer present early?** `final-answer @ step t = [0.25, 0.17, 0.20, 0.28, 0.41,
  0.52, 1.0, 1.0]`. The answer is near-undecodable at step 1 and **emerges progressively**, only
  fully present once the iteration reaches it. (Logit-lens through the LM head agrees: ~chance early,
  because early latents hold s_t, not s_k.)
- **Convergence:** per-step CE(latent→answer) falls monotonically `9.8 → 2.4` as the loop runs.

→ Direct answer to the prompt's question ("genuine intermediate reasoning, or smoothing toward an
answer it already had?"): **genuine intermediate reasoning.** The latent is a readable scratchpad.

## Iteration-count generalization (Q-E2) — depth generalizes, control does not
Train k≤6, evaluate up to k=12 running extra loops at inference (oracle = read at true step k):
- **Computation extrapolates:** oracle@k `= {8: 0.998, 10: 0.953, 12: 0.37}` — looping the learned
  per-step operation MORE times than trained still works (out to ~10; degrades by 12).
- **Learned halting does NOT extrapolate:** `mean_halt_step` for k∈{8,10,12} all ≈ 4 — the gate's
  learned step/hop embeddings don't generalize to unseen k, so it under-thinks on harder-than-trained
  inputs. (Caveat: S=8 ⇒ answer periodic in k with period 8; a larger-S rerun is queued to remove the
  confound, but the within-period extrapolation to k=8,10 is already clean.)
- **Reading:** the famous "iteration-count generalization wall" is, here, a *halting/control* wall,
  not a *computation* wall. The recurrent operation itself generalizes; the learned policy for how
  long to run it is the brittle part. This sharpens the open problem the prompt raised.

## Halting — diagnosis & planned fixes (from research-companion review)
An idea-critic + a brainstormer independently converged on the same read:
- **The control wall is mechanical.** The gate conditions on *categorical* learned embeddings
  (timestep row + hop-token k embedding); for unseen k those are out-of-distribution rows it never
  trained on. So halting can't extrapolate — not because control is hard, but because the *features*
  are categorical. Computation extrapolates because it's the same operator reapplied.
- **Fix: condition stopping on extrapolation-safe features** — the model's own answer-confidence /
  latent content / convergence statistics. Q5 makes this free: the answer is undecodable until t≈k,
  so max-softmax confidence is a near-perfect "am I done?" signal with no k-label.
- **Abandon explicit stop-step (k) supervision** (it's the generalization bottleneck) and **stop
  handing the gate k** (real tasks like `until_sink` don't provide difficulty).
- **PonderNet's fixed prior = a constant decision boundary**, which drift-diffusion theory says
  cannot produce difficulty-adaptive stopping — hence the flat E[steps]. Need a *collapsing
  boundary / urgency* or a k-free statistic (SPRT / information-gain / conformal).
- **Taxonomy:** stopping = (statistic) × (boundary) × (calibration); PonderNet/ACT are the
  degenerate worst corner.
- **Planned experiments:** (EXP-1, `exp_haltgen.py`) on the frozen working model, replace the learned
  gate with a confidence-threshold stop and test unseen k — does confidence-halting track k where the
  learned gate plateaus? (EXP-3) a content-based answer-vs-partial classifier (no step/k features).
  Caveat both flagged: promote the larger-S run to kill the S=8 periodicity confound before leaning
  on extrapolation claims. Strategic note: the field is crowded; our edge is the probe-level testbed
  that explains *why* halting fails — the nugget is diagnostic ("content features generalize,
  categorical features don't"), not a new mechanism.

### Experiment C — halt-signal matrix (S=8, k≤6, 1 seed) — corr(k, E[steps]) over trained k
| config | deep-sup | halt-sup | k handed to gate | anytime | corr | solves | adaptive |
|---|---|---|---|---|---|---|---|
| haltsup (full recipe) | ✓ | ✓ | ✓ | ✗ | 1.00 | ✓ | ✓ |
| anytime + k-signal | ✓ | ✗ | ✓ | ✓ | 0.65 | ✗ | ✗ |
| deepsup + KL only | ✓ | ✗ | ✓ | ✗ | 0.00 | ✗ | ✗ |
| halt-sup, NO k-signal | ✓ | ✓ | ✗ | ✗ | 0.56 | ✗ | ✗ |
| **emergent (anytime, NO k-signal)** | ✓ | ✗ | ✗ | ✓ | **1.00** | **✓** | **✓** |

**Surprise / candidate headline:** the *emergent* config — deep-sup + PonderNet anytime loss, **no
halt-supervision and the gate NOT handed k** — learns adaptive halting (corr=1.0, solves) just like
the fully-supervised recipe. Denying the gate the categorical k-shortcut *forces* the anytime loss
to halt on answer-content (ready exactly at step k), resolving the anytime↔deep-sup conflict that the
k-signal version suffers (corr 0.65). This is **Challenge A solved**: adaptive halting with no
stop-step supervision and no difficulty handed in — exactly as the research-companion review predicted
(content features, not categorical). CAVEATS: 1 seed; it *flips* the k-signal version's failure;
the real test is GENERALIZATION to unseen k. → `exp_emergent.py` (queued) verifies across seeds and
tests unseen-k extrapolation at S=16 (no periodicity confound), comparing the emergent gate vs the
supervised gate vs post-hoc confidence-threshold vs oracle.

## Cross-cutting
- DEQ vs bounded-k mismatch (expect underperformance on fixed_k; natural fit = until_sink). _TBD._
- Depth-vs-params: recurrent has ~1/2–1/5 of vanilla's trunk params; does looping recover the depth? _TBD._

## New experiments (2026-06-16) — frontier-bridge follow-ups
Frontier framing (structural claim / Mythos prediction / can't-say) for each is in `docs/WRITEUP.md`
§ "Frontier bridge" → "New results (2026-06-16)". Raw results below.

### Periodicity-kill — operator extrapolation out of period (`scripts/exp_generalize.py`, `results/generalize/`)
Setup: iterperm S=16 (single-cycle period 16, so test k=7..15 are genuinely out-of-period — fixes the
S=8 wraparound confound), train k≤6, 6000 steps, **3 seeds**; recurrent (deep-sup + halt-sup) read two
ways at each k — oracle@k (read at true step k) vs learned-halt gate. Vanilla/CoT single-seed controls.
Result (mean±std over 3 seeds; chance=0.062): learned-halt at every unseen k = **0.02±0.01** (collapsed);
oracle@k unseen mean 0.36 but seed-variable (k=11: 0.41±0.35). Per-seed oracle: seed0 [k6=1.0 → k11=0.89],
seed1 [k6=0.69 → k11=0.26], seed2 [k6=0.19 → k11=0.08] — extrapolation tracks in-distribution fit.
Reading: the operator/control dissociation **survives killing periodicity** — in the seed that learns the
operator in-dist (k≤6=1.0), it extrapolates to ~2× depth (oracle 0.89 at k=11) while the gate sits at 0.0.
Control-collapse is seed-robust (→ candidate-mechanism); operator-extrapolation is in-dist-fit-gated and
clean in 1/3 seeds (→ suggestive). Supersedes the within-period S=8 "computation extrapolates" reading.

### D2 dose-response — the loop's win is the per-step signal, sparse+noisy OK (`scripts/exp_d2_dose.py`, `results/d2_dose/`)
Setup: iterperm S=8, k≤6, 2 seeds; hold architecture/params/BPTT/halting fixed, edit ONLY the deep-sup loss.
Metrics: in-dist k≤6 oracle@k + s_t linear-probe decodability. Answer-only floor (rec_ao / vanilla)=0.748.
Result (in-dist oracle / s_t probe): deep_all 1.00/1.0; deep_last (endpoint only) 0.76/0.60 (=floor, operator
NOT carved); deep_first (step-1 + endpoint) **1.00/1.0**; every3+endpoint 0.99/0.98; every2+endpoint 0.95/0.92.
Quality (full density): noise 0%/10%/25% → 1.0/1.0/1.0; 50% → 0.50/0.48. Necessary: the **endpoint must be
supervised** (dropping it → below-floor collapse, e.g. raw `every2` without endpoint = 0.20) and **≥1 intermediate
anchor** (endpoint-only stays at floor). Reading: the per-step compute target carries the loop's win (operator
crystallizes, probe 0.60→1.0, only with it), but it can be **sparse (one anchor) and noisy (~25%)** — weight-tying
pins the single-step operator once instead of supervising every step. (New backward-compatible `RecurrentDepth`
knobs: `deep_sup_steps`, `deep_sup_noise`, `deep_sup_n_symbols`, `deep_sup_keep_answer_step`; defaults reproduce
the prior loss exactly, so the 48-run matrix is unaffected.)

### CoT-vs-loop bandwidth — register crossover at log₂(S) (`scripts/exp_cot_vs_loop.py`, `results/cot_vs_loop/`)
Setup: iterperm S=8 (log₂S=3), k≤6, 2 seeds; squeeze the deep-sup loop's per-step readout register to width b
(`readout_bottleneck`: h_read→ℝ^b→back) and sweep b; CoT (discrete S-way token) as anchor.
Result (in-dist oracle / s_t probe): b=1 0.13/0.13, b=2 0.18/0.18, **b=3 0.72/0.73**, b=4 1.0/1.0, b=8/16/128 1.0;
CoT anchor in-dist 1.0. Collapses for b≤2, recovers by b=4 — **crossover at b≈log₂(S)=3**. Reading: a continuous
latent register and a discrete token are interchangeable for the per-step partial down to ~log₂(S) bits; the loop's
bandwidth edge over a token appears only for per-step states needing >~log₂|V| bits. Caveat: bottleneck is on the
readout register (decoding bandwidth), not the inter-step carry; crossover-at-log₂S may be specific to a 1-symbol partial.
