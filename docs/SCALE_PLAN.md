# Scale plan — testing the halting dichotomy beyond the toy

The bridge's "if it holds at scale" predictions become testable. Three tiers, increasing cost; Tier 1 is
being executed now, Tiers 2–3 are specced for later.

## Tier 1 (ACTIVE): Huginn-0125 — the dichotomy on a real looped LLM

**Why Huginn:** [tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) (3.5B,
public) *is* our architecture at scale: weight-tied recurrent core, input re-injection, variable test-time
depth (`num_steps`), and — crucially — its zero-shot adaptive exit (`generate_with_adaptive_compute`,
`criterion="kl"`) is exactly a **content/convergence stop**. Our dichotomy makes sharp, falsifiable
predictions about a model we didn't train.

**The design: the absorb-toggle, in text.** Same underlying random letter-chains, same single-letter
answers, only the *stop rule in the instruction* differs:
  - COUNT-defined: "apply the mapping exactly k times" (answer = k-th image; nothing marks arrival).
  - CONTENT-detectable: "follow the mapping until you reach the letter that maps to itself" (same chain
    with the k-th element made a self-loop; arrival is in the computation's content).

**Predictions (registered in advance):**
  P1 (stability): sweeping `num_steps` past the accuracy peak *corrupts* count answers (knife-edge /
      finite-horizon drift) more than content answers (attractor) — accuracy-vs-depth curves by task type.
  P2 (adaptive exit): the KL-exit's realized compute tracks difficulty (chain length) on content tasks and
      *fails to track k* on count tasks; accuracy under adaptive exit (vs fixed depth at matched mean
      compute) drops specifically on count tasks.
  P3 (the scale question the toy cannot answer): pretraining coverage may *dissolve* the count wall (an
      LLM's number system may act as an internalized countdown — the R1 escape learned from data). If
      count-task stopping *does* extrapolate in k, that is the optimistic scaling story and bounds the
      dichotomy to from-scratch loops. Either outcome is informative.

**Runbook:** `scripts/scale/huginn_dichotomy.py` (self-contained; `--smoke` first). Provisioning: 1×
A100-80GB or H100 (bf16; memory scales ~`num_steps × 1.5B` activations at depth 64 — batch small), ~40GB
disk, `pip install torch transformers accelerate`. Est. 4–10 GPU-hours ≈ **$20–60**.

## Tier 2 (SPECCED): Llama-CoT behavioral dichotomy

Llama is not a loop, but its CoT is an iterative computer (state = context, operator = next-step
generation, halt = deciding to answer). The toy's T1 showed the count wall is modality-invariant for a
*from-scratch* CoT; the Llama version asks whether **pretraining coverage dissolves it**: give
count-defined vs content-detectable chase problems (same text format as Tier 1, CoT allowed), sweep k past
the few-shot range, and measure (a) stopping accuracy (emits the right number of steps?), (b) where it
walls, (c) probe "remaining-steps" decodability across CoT positions (is the number system a decrementing
countdown — content — or a categorical lookup?). Runs on any hosted-inference API or the same GPU box.
Est. **$50–100**. Upgrade path for R1: if Llama's counting *does* extrapolate, look for the countdown
representation the toy's thermometer arm predicts.

## Tier 3 (SPECCED, GATED on Tiers 1–2): Llama-as-loop

Tie Llama blocks into a weight-tied core (prelude/core/coda split), LoRA-finetune with deep supervision on
the toy tasks, rerun the dichotomy + absorb-toggle with a ~1000× bigger operator. The most controlled test
of operator-scale; only worth it if Tier 1 validates the dichotomy (then this isolates *why*) or breaks it
(then this isolates *where*). Est. few hundred GPU-hours (~**$500–2k**). Not scheduled.

## What the tiers do to the claims
Tier 1 validation upgrades `halting-dichotomy` from candidate-mechanism (toy) to *observed on a 3.5B
pretrained looped LM*; a Tier 1 break is equally reportable (pretraining rescues count-defined control —
the optimistic scaling story). Tier 2 answers P3 from the CoT side. Every current "cannot say: scale"
caveat in WRITEUP.md gets replaced by a measurement.
