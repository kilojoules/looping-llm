"""Q3 — avoiding halting collapse (always/never loop) + adaptive compute.

Compares halting mechanisms on the same task and measures whether compute ADAPTS to difficulty
(E[steps] should track k) or COLLAPSES (flat compute at 1 or T_max).

Configs:
  pondernet_w{0,.01,.1} : pure PonderNet (answer-only), sweep the geometric-prior weight.
  act_t.01              : Graves ACT (answer-only), ponder penalty tau.
  halt_sup              : deep-supervised iteration + supervised halting (the working adaptive model).

For each: final accuracy + E[steps] per k + a collapse flag (std of E[steps] across k ~ 0, or
mean pinned at 1 / T_max).

Env: STEPS=1500 S=12 TMAX=8 CW=2 KTARGET=6
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.loops.recurrent import RecurrentDepth
from src.train.trainer import train, evaluate

CONFIGS = {
    "pondernet_w0":   dict(halt="pondernet", ponder_weight=0.0,  deep_sup_weight=0.0, halt_sup_weight=0.0),
    "pondernet_w.01": dict(halt="pondernet", ponder_weight=0.01, deep_sup_weight=0.0, halt_sup_weight=0.0),
    "pondernet_w.1":  dict(halt="pondernet", ponder_weight=0.1,  deep_sup_weight=0.0, halt_sup_weight=0.0),
    "act_t.01":       dict(halt="act",       ponder_weight=0.01, deep_sup_weight=0.0, halt_sup_weight=0.0),
    "halt_sup":       dict(halt="pondernet", ponder_weight=0.01, deep_sup_weight=1.0, halt_sup_weight=0.5),
}


def main():
    steps = int(os.environ.get("STEPS", 1500))
    S = int(os.environ.get("S", 8)); T_max = int(os.environ.get("TMAX", 8))
    cw = int(os.environ.get("CW", 2)); k_target = int(os.environ.get("KTARGET", 6))
    dev = get_device()
    eval_ks = (1, 2, 3, 4, 5, 6, 8)
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8,
                      inject="add", core_width=cw)

    results = {}
    for name, kw in CONFIGS.items():
        set_seed(0)
        model = RecurrentDepth(cfg, T_max=T_max, lambda_p=0.2, init="zero", **kw)
        print(f"\n== {name}  {kw} ==", flush=True)
        train(model, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=k_target,
              curriculum_frac=0.5, eval_every=steps, eval_ks=(1, 6), device=dev, seed=0,
              log=lambda s: None)
        final = evaluate(model, task, dev, eval_ks, view="latent", n=1024, n_steps_override=16)
        acc = {k: final[k]["acc"] for k in eval_ks}
        steps_k = {k: final[k]["steps"] for k in eval_ks}
        sv = np.array(list(steps_k.values()))
        collapse = ("none-loop" if sv.mean() < 1.5 else
                    "always-loop" if sv.mean() > T_max - 0.5 else
                    "flat(no-adapt)" if sv.std() < 0.4 else "adaptive")
        results[name] = {"acc": acc, "steps_per_k": steps_k,
                         "steps_std": round(float(sv.std()), 2), "verdict": collapse}
        print(f"   acc={acc}\n   E[steps]/k={steps_k}  std={results[name]['steps_std']}  -> {collapse}", flush=True)

    os.makedirs("results/halting", exist_ok=True)
    with open("results/halting/halting.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved results/halting/halting.json")


if __name__ == "__main__":
    main()
