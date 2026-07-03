"""Deep dive: learnable computation x halt signal.

Q3 showed adaptive halting needs BOTH learnable per-step computation (deep-sup) AND a halt signal.
This disentangles WHICH halt signal is needed, holding computation learnable (deep_sup=1) throughout:

  haltsup (baseline)   : explicit halt-supervision (gate told to fire at k), hop-signal given.
  anytime+deepsup      : NO halt-sup; PonderNet "predict-answer-at-halt" term ON. Does adaptive
                         halting EMERGE from the task signal alone? (answer only predictable once t>=k)
  deepsup_only (KLonly): NO halt-sup, NO anytime term — gate sees only the geometric prior. (control)
  haltsup_NOhop        : explicit halt-sup but the gate is NOT handed k — must discover difficulty.
  anytime_NOhop        : emergent halting AND must discover k.

Metric: accuracy vs k, E[steps] vs k, and corr(k, E[steps]) over the trained range (≈1 = adaptive).

Env: STEPS=2200 S=8 TMAX=8 CW=2 KTARGET=6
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
    "haltsup (baseline)":  dict(deep_sup_weight=1.0, halt_sup_weight=0.5, anytime_loss=False, gate_hop_signal=True),
    "anytime+deepsup":     dict(deep_sup_weight=1.0, halt_sup_weight=0.0, anytime_loss=True,  gate_hop_signal=True),
    "deepsup_only(KLonly)":dict(deep_sup_weight=1.0, halt_sup_weight=0.0, anytime_loss=False, gate_hop_signal=True),
    "haltsup_NOhop":       dict(deep_sup_weight=1.0, halt_sup_weight=0.5, anytime_loss=False, gate_hop_signal=False),
    "anytime_NOhop":       dict(deep_sup_weight=1.0, halt_sup_weight=0.0, anytime_loss=True,  gate_hop_signal=False),
}


def main():
    steps = int(os.environ.get("STEPS", 2200))
    S = int(os.environ.get("S", 8)); T_max = int(os.environ.get("TMAX", 8))
    cw = int(os.environ.get("CW", 2)); k_target = int(os.environ.get("KTARGET", 6))
    dev = get_device()
    eval_ks = (1, 2, 3, 4, 5, 6, 8)
    trained = [1, 2, 3, 4, 5, 6]
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8,
                      inject="add", core_width=cw)

    results = {}
    for name, kw in CONFIGS.items():
        set_seed(0)
        model = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                               init="zero", **kw)
        print(f"\n== {name}  {kw} ==", flush=True)
        train(model, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=k_target,
              curriculum_frac=0.5, eval_every=steps, eval_ks=(1, 6), device=dev, seed=0, log=lambda s: None)
        ev = evaluate(model, task, dev, eval_ks, view="latent", n=1024, n_steps_override=16)
        acc = {k: ev[k]["acc"] for k in eval_ks}
        steps_k = {k: ev[k]["steps"] for k in eval_ks}
        kk = np.array(trained, float); sv = np.array([steps_k[k] for k in trained], float)
        corr = float(np.corrcoef(kk, sv)[0, 1]) if sv.std() > 1e-6 else 0.0
        slope = float(np.polyfit(kk, sv, 1)[0])
        results[name] = {"acc": acc, "steps_per_k": steps_k,
                         "corr_k_steps": round(corr, 3), "slope": round(slope, 3),
                         "solves": acc[6] > 0.8, "adaptive": corr > 0.9 and slope > 0.5}
        print(f"   acc(k1,k3,k6)={acc[1]:.2f},{acc[3]:.2f},{acc[6]:.2f}  "
              f"E[steps]/k={ {k: steps_k[k] for k in trained} }\n"
              f"   corr(k,steps)={corr:.2f} slope={slope:.2f} solves={results[name]['solves']} "
              f"adaptive={results[name]['adaptive']}", flush=True)

    os.makedirs("results/haltsignal", exist_ok=True)
    with open("results/haltsignal/haltsignal.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved results/haltsignal/haltsignal.json")
    print("\n=== reading ===")
    for n, r in results.items():
        print(f"  {n:24s} solves={r['solves']!s:5s} adaptive={r['adaptive']!s:5s} corr={r['corr_k_steps']}")


if __name__ == "__main__":
    main()
