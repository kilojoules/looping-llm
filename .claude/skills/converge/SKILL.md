---
name: converge
description: Run an iterate-until-done loop (revising docs/code, polishing, retrying) with a halting rule that actually generalizes — a persistent, artifact-level termination criterion declared before looping. Use whenever asked to "keep doing X until it's done/good/clean."
---

# converge — halting discipline for agentic iteration loops

Empirical basis: the looping-llm halting study (docs/WRITEUP.md in kilojoules/looping-llm). In learned
iterative systems, stopping generalizes **iff the loop's own dynamics park the *decoded* state in a
*persistent* terminal**. Every other stop rule tried — step counts, confidence feelings, latent-geometry
criteria, transient "done" events — failed out-of-distribution. Agent loops obey the same law.

## Protocol

**1. Declare the terminal BEFORE iterating** (absorb-toggle: flipping only whether a terminal exists
flipped halting from 0.09 to 0.94). Write down, before the first pass, a checkable predicate on the
ARTIFACT — e.g. "tests green + linter clean", "every rubric item passes", "a full review pass requests
zero changes". If you cannot state the predicate, do not enter the loop; ask or redefine the task.

**2. The terminal must be PERSISTENT, not a transient event** (predicate-termination: a detectable-but-
non-absorbing terminal defeated every stop rule). "It passed once mid-loop" does not count — the
predicate must hold *at rest*: re-checking after a no-op must still pass. The gold-standard persistent
terminal is the **fixed point**: a full pass that produces an empty diff. Once a genuine pass changes
nothing, another pass would also change nothing — that is an absorbing state.

**3. Read the stop from the DECODED artifact, not from your latent feeling** (spectral-null: the
attractor is invisible in the latent; only decoded-state persistence is real). "This feels done" and
"I'm confident" are the confidence-halt — measured dead in every regime tested. Evaluate the actual
file/tests/output against the declared predicate each pass.

**4. Do not stop by counting** (the control wall + countdown-null: step-count stopping fails OOD and
cannot be fixed by cleverer step encodings). "I'll do three polish passes" is a schedule, not a halt —
fine as a BUDGET, never as the stop reason.

**5. Cap the loop with a finite-horizon backstop, and report non-convergence honestly** (overthink-
dynamics: iterating past the useful horizon drifts/corrupts; style-churn is a limit cycle, not progress).
Pick a max-passes N up front. If the cap hits before the fixed point, STOP and say "did not converge:
here is what is still churning and why" — never ship the drift as if it converged.

**6. Halt at FIRST convergence** (over-iteration corrupts an already-good artifact). When a pass
requests zero changes, you are parked: stop. Resist one more "polish" — that is how converged work
gets worse.

## Loop skeleton

```
declare predicate P (artifact-level, persistent) and budget N
repeat up to N times:
    revise artifact toward P
    re-evaluate artifact against P from scratch
    if pass requested zero changes and P holds: HALT (converged)
if budget exhausted: HALT (report non-convergence + what still churns)
```

Report at the end: passes used, what changed per pass (shrinking diffs = contraction; non-shrinking =
warn), and which halt fired (converged vs budget).
