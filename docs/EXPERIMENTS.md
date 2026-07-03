# Experiment portfolio — untangling the Fable question

Generated 2026-06-17 by a brainstorm workflow (6 independent ideation lenses → adversarial idea-critic per proposal → synthesis + completeness critic; 29 proposals, 26 survived vetting). Companion to the `docs/WRITEUP.md` Frontier-bridge section. Discipline: mechanism not magnitude; every entry names what it could and could NOT claim.

> **Citation caveat:** arXiv IDs below are *unverified scoop-risk pointers* surfaced by the brainstorm (some are future-dated relative to a Jan-2026 knowledge cutoff). Treat them as 'check whether this is scooped' flags, not as established references — verify before relying on any.

## Run status (2026-06-18) — 9 of 10 run; full result frames in `docs/WRITEUP.md` → "Frontier bridge → New results"

| Experiment | Status | One-line result |
|---|---|---|
| #1 causal-patch faithfulness | ✅ done | **FAITHFUL** — patching the decoded partial steers to the exact continuation; controls flat |
| #2 variable-depth vs control wall | ✅ done | control wall **robust** — random-depth training doesn't make the halt track k OOD |
| #3 anchor × position-indexed | ⚠️ partial | one-anchor **replicates for reuse**; posidx twin **wouldn't crystallize** (untestable boundary) |
| #5 storage vs manipulation | ✅ done | looping is **manipulation not storage** (loop−vanilla +0.39 multi-hop vs +0.007 recall) |
| #6 depth-vs-width (re-injection) | ✅ done | **input RE-INJECTION is the active ingredient** (tied+inject 1.0, no-inject 0.13, untied-2.5×params 0.55) |
| #7 carry vs decode bottleneck | ✅ done | bandwidth crossover is **real carried info** (~log₂S); carry ~1–2 dims tighter than decode |
| #9 Coconut above the knee | ✅ done | latent loops **substitute for emitted tokens** (sparse CoT 0.70 → 0.99 with ≥3 loops) |
| #10 overthinking dynamics | ✅ done | over-iteration is **finite-horizon drift**, not a recoverable cycle (even step-agnostic) |
| superposition-faithfulness | ✅ done | faithfulness **degrades under superposition** (constituents 0.58 vs ~1.0 clean; sum 0.94) |
| #8 external-tape re-read | ⏸ deferred | specified, not run — a clean test needs a long-horizon-revisit task (a latent *transformer* already holds the input in attention, so a naive revisit task wouldn't isolate it) |

Recurring reach-limit: the tiny instrument crystallizes **operator-reuse** tasks cleanly, but **position-indexed** (posidx) and **superposition** (dual-track) tasks only learn at the edge (smaller S, more steps) or not at all — noted in the bridge. New tasks/knobs added this round: `kv_recall`, `posidx_perm`, `dual_perm` tasks; `deep_sup_steps/noise/keep_answer_step`, `readout_bottleneck(_carry)`, `use_time_embed`, `patch_fn` hook, and `train_n_steps_fn` on the trainer — all backward-compatible.

---

This portfolio spans five orthogonal sub-questions of "what does looping contribute": **(A) depth-control** — can a loop self-regulate its iteration count (exit policy)? **(B) operator-learning economy** — how much/what-shaped intermediate signal pins the per-step map? **(C) faithfulness** — is the decodable latent causally load-bearing or epiphenomenal? **(D) bandwidth/source** — when does a silent loop beat a discrete token, and does looping substitute for physical depth? **(E) credit-assignment** — does the gradient horizon bound depth-extrapolation? Each experiment is scoped to say what looping does/when/why (a structural claim that transfers), never how much capability it delivers; every entry names what it could NOT claim. The portfolio aggressively de-duplicates the incoming proposals — nine convergence-halt variants collapse to one (because the run already exists and is negative), six position-indexed-D2 variants collapse to one density sweep, four Coconut-bandwidth variants collapse to one task-build — and promotes the two genuinely-uncovered holes the completeness critic named (causal patching; storage-vs-manipulation; external-tape re-read; variable-depth training).

### Tier 1 — do next (cheap, high-bearing, extends/falsifies a live claim)

**1. Causal-patch faithfulness of the latent scratchpad (decodable ⇒ causal?)** — ✅ **DONE 2026-06-18: FAITHFUL.** `scripts/exp_causal_patch.py`, `results/causal_patch/`. On a crystallized deep-sup model (iperm S=8, k≤6, s_t-probe=1.0), interchange-patching the step-2 readout latent with a counterfactual symbol c's class-mean steers the answer to the **exact** π^(k−2)(c) continuation at 0.57–0.73 (k=4..6), while matched-norm-random (0.12) and shuffled-label-placebo (0.10) controls stay at chance and the patch is almost never ignored (stays-true 0.05–0.07). The decoded partial is **causally load-bearing**; fidelity decays with continuation length (operator-drift). Used a new forward `patch_fn` intervention hook in `recurrent.py`. Folded into the WRITEUP bridge as the `causal-patch-faithfulness` frame. (Built fresh — no frozen S=16 checkpoint existed; ran at S=8 where crystallization is reliable, which is what the faithfulness test needs.)
**Fable question:** Does the decoded s_t actually DRIVE the answer (faithful reasoning), or is it a decodable-but-epiphenomenal byproduct (polishing)?
**Design:** On the EXISTING frozen deep-sup iterperm model (S=16, out-of-period), fit the linear probe W: h_t→s_t (intermediate_probe already yields it). At an EARLY step t<k, patch h along W to swap the decoded partial to a counterfactual symbol c, continue the SAME re-applied core, and check the final answer equals the c-consistent k-hop continuation π^(k−t)(c) — exact continuation, not merely "changed." Controls that kill the patch-direction illusion (2311.17030): (i) random orthogonal direction of equal norm, (ii) probe fit on shuffled labels (placebo), (iii) project the patch onto the readout's output-effective subspace and report faithfulness with/without it. Gate on per-seed in-dist operator fit (Mechanism 2). ~40 lines, no training.
**Predicts / would claim:** In the clean low-dim regime the loop genuinely COMPOSES the patched intermediate forward (decodability is causally load-bearing); a patch that fails to steer would overturn D3's "readable scratchpad" headline.
**Cannot say:** Whether real frontier latent reasoning is faithful enough for safety monitoring (needs scale + naturalistic tasks); nothing about nonlinear/distributed intermediates.
**Cost:** ~50 min MPS (reuse trained model; intervention is forward-only), $0.
**Tests:** Upgrades Mechanism 5/D3 from correlational decode-only to a CAUSAL claim — the project has zero intervention machinery today. Targets boundary (d).

**2. Variable-depth training as the prescribed fix for the control wall**
**Fable question:** Does training-time depth randomization (sample T per batch, Huginn-style) crack the exit-policy wall that every learned halt failed to cross — by forcing the map to be learned independent of depth?
**Design:** iterperm S=16, train k≤6, but randomize the loop count T per batch (the WRITEUP's named-but-untested H2 lever; ~one knob — sample T∈[k, T_max] each step). Compare against the fixed-depth deep-sup baseline on: (a) in-dist oracle@k, (b) operator-extrapolation oracle@k for k=7..12, and (c) the learned-halt's realized halt-step vs true k on unseen k. Gate on crystallization; 3 seeds.
**Predicts / would claim:** If variable-depth training makes the learned halt's chosen-step TRACK true k out-of-distribution (not plateau), depth-randomization — not a cleverer halt statistic — is the lever that lets a loop self-regulate depth; if it still plateaus, the control wall is robust to the one prescribed training fix.
**Cannot say:** The absolute depth reachable at scale; whether a richer learned controller we didn't try would extrapolate.
**Cost:** ~3.4 h MPS (3 seeds × ~34 min, plus baseline reuse), $0.
**Tests:** Directly attacks the strongest finding (Mechanism 1, control wall) with the one fix the WRITEUP flags as untested — orthogonal to the (already-run, negative) convergence-halt cluster.

**3. Anchor-density × position-indexed operator (does "one anchor suffices" break?)**
**Fable question:** Is D2's "sparse one-anchor signal pins the operator" a property of the LOOP, or an artifact of iterperm's POSITION-INVARIANT (same-map) operator?
**Design:** Re-run the D2 dose-response (deep_sup_steps {all, every2, every3, FIRST, last}) but make the headline falsifier deep_FIRST, not deep_last (deep_last already fails on the invariant control — conflating it sinks the claim). Tasks: iterperm S=16 (invariant control, re-run fresh — do NOT cite the cached S=8 number) + a position-INDEXED-but-matched-cardinality twin: a "scrambled-table-per-step" iterperm where step t reads a different table slice (same 16-way state, only the operator varies per step). Demote parity (binary floor) and S5 (in-dist-fragile) to confirmatory. Primary readout = the s_t probe DIAGONAL under deep_first (localized collapse at unanchored steps t>1), not aggregate oracle. Per-seed crystallization gate; 3-4 seeds.
**Predicts / would claim:** If invariant keeps deep_first≈full while the indexed twin needs dense anchors with S/vocab/floor held identical, supervision density scales with the number of distinct per-step reads — the cheap-process-signal regime is specific to operator-REUSE, not a general law of looping.
**Cannot say:** How dense supervision must be at scale, nor whether large cores amortize per-position reads; only the existence/direction of the gap at tiny scale.
**Cost:** ~25-35 min MPS (the matched twin is the load-bearing cell; reuses exp_d2_dose.py), $0.
**Tests:** Extends/falsifies D2 on untested boundary (a). Note: directly engages the live contradiction with "Thinking Deeper, Not Longer" (2603.21676), which claims intermediate supervision HURTS.

**4. Convergence-halt on until_sink — the FALSIFIER cell (collapsed from 9 proposals)**
**Fable question:** Does ANY content/convergence halt extrapolate — and is the answer task-convergence-dependent (works iff an absorbing fixed point exists)?
**Design:** The single-task run is ALREADY DONE (results/sink/sink.json) and is NEGATIVE/muddy: convergence-halt plateaus ~0.85-0.91, never beats the in-dist learned gate (0.95-1.0), the last-step "oracle" is a broken 0.24-0.45 ceiling, and the learned gate does NOT collapse to chance on unseen L. So do NOT re-run the single task. Instead run the ONE genuinely-ours cell: the convergence-toggle MINIMAL PAIR on the SAME architecture/operator/S — convergence-halt + entropy-gated convergence (KL+|Δ²| from 2604.07822) on until_sink (absorbing) vs iterperm (periodic, no fixed point). Mandatory: (i) redefine ceiling as oracle@L (read at TRUE step), not read-at-last-step; (ii) report mean chosen-step − true L (calibration), not just accuracy; (iii) decode-argmax stability for t∈[L,T_max] to separate "operator holds the fixed point" from "metric leniency"; (iv) 3 seeds, crystallization-gated; exact-match.
**Predicts / would claim:** Convergence/introspective halting extrapolates in depth ONLY when the answer is an absorbing fixed point the operator reaches; for a moving "stop at exactly k" target, halting is irreducibly a function of OOD difficulty and cannot extrapolate.
**Cannot say:** Whether a large model learns "soft convergence" for non-absorbing tasks; how close-to-absorbing a task must be; nothing about magnitude.
**Cost:** ~70 min MPS (the iterperm arm is the only genuinely-new training; until_sink reuses existing), $0.
**Tests:** Mechanism 1 + boundary (b). Honesty flag: near-scooped (AdRNN 2311.06964; 2604.07822 already reports the iterperm-side negative) — the ONLY defensible nugget is the controlled absorbing-vs-moving toggle on one frozen instrument. If that toggle isn't the framing, do not run.

### Tier 2 — high-value

**5. Storage vs manipulation split (the portfolio's biggest hole)**
**Fable question:** Does looping buy MANIPULATION (multi-hop depth) but NOT proportional knowledge STORAGE — the untested assumption the whole Mythos bridge rests on?
**Design:** Add a key→value recall task: the answer must be retrieved from an in-context table of N pairs (capacity scaling in N), ~zero manipulation depth. Sweep N and ask whether adding loop steps T helps recall the way it helps multi-hop on iterperm. Contrast the loop's max-N-recalled vs a param-matched vanilla; cross against iterperm's max-k-solved (manipulation axis). Crystallization gate; 3 seeds.
**Predicts / would claim:** If extra loop steps lift multi-hop accuracy but NOT in-context recall capacity at matched params, looping is a manipulation/depth mechanism, not a storage mechanism — sharpening exactly the Mythos claim that is currently "an untested assumption, not a measured result."
**Cannot say:** Whether the split holds for parametric (weight-stored) knowledge or at scale; our table is in-context, so this measures retrieval-from-context, not memorization into weights.
**Cost:** ~40 lines new task; ~2-3 GPU-hours, $0.
**Tests:** Fills flagged boundary (e) — NO incoming proposal touched it; the largest hole relative to the north star.

**6. Depth-vs-width substitution ratio at MATCHED supervision (isolate re-injection)**
**Fable question:** At fixed serial depth and fixed per-step signal, does a weight-tied loop recover a dense stack's depth — and is the active ingredient serial depth, parameter count, or input re-injection?
**Design:** Drop the TRM-adjudication framing (pre-answered by TRM's own regularization ablation) and the broken accuracy-match ruler (deep vanilla walls at k≈3 from optimization, not capacity). EQUALIZE supervision: give the vanilla stack per-LAYER deep-sup (decode the t-hop partial off layer-t's hidden, reusing _deep_sup indexed by block). Three-way at matched unrolled depth + matched signal: {dense-UNTIED, dense-TIED, recurrent-with-injection}. perm_composition only (no periodicity), 3-4 seeds, crystallization-gated. Report the unseen-k (k=7..12) extrapolation curve per arm (the robust currency), NOT a seed-fragile ratio quotient.
**Predicts / would claim:** At matched depth and matched supervision in a data-unlimited regime, input RE-INJECTION (not param count, not raw depth) is what lets a tied core extrapolate to unseen depth — a clean isolation TRM's at-scale, data-scarce setup literally cannot test.
**Cannot say:** The substitution ratio at scale or for natural language; "effective depth" is an accuracy-match, not a mechanistic equivalence; nothing about storage (these tasks have ~zero memorization).
**Cost:** ~1 GPU-hour trimmed (perm_composition, dense-tied control is ~15 lines), $0.
**Tests:** Boundary (f); corroborates the TRM full-BPTT result; extends the rec_ao≈vanilla control with the re-injection axis.

**7. Readout-bandwidth crossover: decode register vs inter-step carry**
**Fable question:** Where does a latent loop's continuous register beat a discrete token — at log2(S) bits, and is the bottleneck the DECODE register or the inter-step CARRY?
**Design:** The current readout_bottleneck squeezes ONLY the decode path, never the carry — so as-wired the experiment can only measure the decode register. Make the decode-vs-carry split the RESULT: run two bottleneck variants per setting — decode-only (current) AND carry+decode (also overwrite the slice of h feeding the next core step). Entropy axis from existing tasks to avoid plumbing risk: iterperm S∈{8,16,32} (H=3,4,5 bits) gives three clean points on a line. Build the 2-symbol composite only as the confirmatory run that decouples carried-bits from decode-vocab. Crystallization-gate each (setting,b) cell; 3 seeds on the crossover band.
**Predicts / would claim:** If both variants track H, the loop's per-step advantage is real carried information; if only decode tracks H while carry collapses below it, the loop's bandwidth edge lives in the decode register, not the inter-step carry — telling a Fable model which loop component to widen.
**Cannot say:** Bits/step of real reasoning; whether the readout bottleneck is the binding one at scale; no magnitude claim.
**Cost:** ~40 new runs; split across nights or 1-seed scout then confirm the band, $0.
**Tests:** Extends Mechanism 4 and resolves its own stated carry-vs-decode caveat.

### Tier 3 — stretch / needs a new task or knob

**8. CoT's external-tape / re-read advantage (the unmeasured half of the router)**
**Fable question:** Does a task requiring RE-READING an earlier emitted token — which a fixed-size latent register cannot hold but an external CoT tape can — flip the loop's advantage to CoT?
**Design:** Build a new revisit task (none exists): a long-horizon-memory structure where step t must retrieve a datum emitted/seen many steps earlier (beyond the register's capacity). Compare pure latent loop vs strided CoT (external tape) at matched serial depth. Primary readout: the horizon length at which the loop's accuracy collapses while CoT holds.
**Predicts / would claim:** A fixed-size latent register has a memory-horizon wall an external token tape does not — identifying WHEN a Fable model should verbalize (re-read) rather than think silently.
**Cannot say:** The memory horizon of real reasoning chains; magnitude.
**Cost:** New task (~1 day dev); ~1-2 GPU-hours, $0.
**Tests:** Boundary (c) — flagged THREE times in the WRITEUP as entirely unmeasured; no incoming proposal built it.

**9. Coconut latent loops rescue CoT only ABOVE the bandwidth knee (collapsed from 4 proposals)**
**Fable question:** Are silent latent loops between CoT tokens REDUNDANT when the per-step state fits a token, and COMPLEMENTARY only when it exceeds log2|V| bits?
**Design:** Building the high-bandwidth task IS the experiment (the existing Coconut overthinking null was a low-bandwidth special case). Add a P-parallel-chase task: true inter-step state is P symbols (~P·log2 S bits) while a single emitted token carries log2|V|. FIRST validate with NO Coconut: confirm stride-1 CoT FAILS as P grows while a wide latent loop solves it (reproduces the crossover; KILL before the J-sweep if the token doesn't actually bottleneck). THEN sweep latent_loops J at fixed P, depth-matched control (n_blocks+J=const so it isn't just more compute), teacher-forced metric (not autoregressive, to dodge generation noise), perm_composition confirm cell (no periodicity), ≥3 seeds, per-config fit gate. Report J-lift as a continuous function of P.
**Predicts / would claim:** Latent loops complement CoT specifically above the per-step-bits knee (recover what a token sheds) and are redundant/overthinking below it — locating the CoT×loop interaction on the bandwidth axis.
**Cannot say:** Real per-step bandwidth or whether a large vocab makes the knee irrelevant; FLOP superiority — only the accuracy asymmetry.
**Cost:** ~35-65 min MPS once the task exists, $0.
**Tests:** Boundary (g); extends Mechanism 4 from passive readout-bottleneck to active token-vs-loop substitution. Honesty: the qualitative knee is theoretically settled (2509.25239) — only the probe-measured P-curve in a token-bottleneck-biting regime is ours.

**10. Overthinking dynamics: fixed-point vs limit-cycle vs drift (periodicity signature)**
**Fable question:** Is post-convergence answer corruption a generic property of iterated cores, and is the drift a structured limit-cycle or a random walk?
**Design:** Mostly analysis. CRITICAL fix: retrain a step-agnostic core (drop time_embed) so over-iteration is pure operator-reuse — without it every drift curve past T_max is a time-embedding artifact (and sink.json already shows the operator drifts OFF the sink at t>L, falsifying the naive "absorbing ⇒ monotone" prediction). Make the PERIODICITY claim the headline (the dichotomy is scooped by Deep Thinking / Bansal-Schwarzschild): on single-cycle iterperm, autocorrelation of argmax(step_logits) over read-step out to ~3S, testing whether oracle@(k+mS) re-peaks at exactly S (inherited true rotation), at S'≠S (learned a DIFFERENT cycle — the novel finding), or aperiodic decay. Crystallization-gate; per-seed, never pooled.
**Predicts / would claim:** Overthinking is governed by the learned operator's dynamics — harmless at a stable fixed point, periodic/recoverable on a limit cycle, catastrophic otherwise — and convergence-halting is well-defined exactly in the fixed-point case.
**Cannot say:** Whether real reasoning operators have fixed points/cycles; how a high-dim state changes basin structure.
**Cost:** ~30-40 min MPS (1-2 step-agnostic retrains + numpy autocorrelation), $0.
**Tests:** Synthesizes Mechanism 1 (until_sink), Mechanism 5 (maze overthinking) under one dynamical account; the periodicity signature is the genuinely-ours sliver.

### What no tiny experiment can answer (needs scale)
- **Magnitude of any capability gain** — how MUCH accuracy/depth looping delivers at scale; every claim here is structural (does/when/why), never how-much.
- **The substitution ratio / knee location AT SCALE** — whether re-injection, the bandwidth knee, or the depth-discount transfer numerically to a 70B dense stack or to real |V|≈50k.
- **Whether real frontier latent reasoning is faithful enough for safety monitoring** — our causal patch settles the mechanism on a clean low-d intermediate, not whether naturalistic branchy reasoning stays patchable.
- **Parametric (weight-stored) knowledge storage** — our storage task is in-context retrieval; whether looping trades against memorization-into-weights needs a pretraining-scale setup.
- **Where real chains-of-thought sit relative to the bandwidth knee / memory horizon** — we locate the crossover conditions, not where natural reasoning lands on them.
- **Whether scale rescues any tiny-scale null** — a wider core may linearly separate many superposed tracks, learn soft convergence for non-absorbing tasks, or amortize per-position reads; our nulls are bounded to tiny width.

### The single highest-leverage next run
**Experiment 1 — causal-patch faithfulness on the EXISTING frozen iterperm model.** Near-zero cost (no training, the probe already yields the s_t direction, the patch is ~40 lines), it converts the project's most load-bearing yet weakest-evidenced claim (D3 "the latent is a readable scratchpad") from decode-only correlation into a causal composition test — the one thing no other proposal can do and the exact axis (faithful reasoning vs epiphenomenal polishing) that decides whether a Fable loop's latent thoughts can be trusted; either outcome is decisive and currently unobtainable.
