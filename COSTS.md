# Compute cost ledger

Hard cap: **$100 total**, across all science questions. Development + the full synthetic suite
run on Apple MPS (free). GPU rental is reserved for multi-seed × hyperparameter sweeps where
parallelism buys statistical confidence. Nothing is spent without flagging first.

| Date | Item | Hardware | Hours | $ | Running total |
|------|------|----------|-------|---|---------------|
| 2026-06-13 | scaffold + dev | MPS (local) | — | 0.00 | 0.00 |
| 2026-06-13..07-02 | full synthetic suite (all exp_*.py) | MPS (local) | — | 0.00 | 0.00 |
| 2026-07-01 | Vast A100 #1 (SSH-key dud, destroyed) | A100-80GB @ $0.87/hr | ~0.4 | ~0.35 | ~0.35 |
| 2026-07-01..02 | Vast A100 #2: Huginn Tier-1 probes + Qwen Tier-2 CoT dichotomy + ρ-variant | A100-80GB @ $0.87/hr | ~11 | ~9.7 | ~10.05 |

**Remaining: ≈ $89.95** (Vast account credit: $23.71 of a $33.78 deposit)

## Spend policy
- Estimate before launching any paid run; record here immediately after.
- Prefer the smallest model/seed-count that answers the question.
- A "sweep" only goes to GPU if it's >~20 runs or needs >~1h wall-clock locally.
