"""D6 isolation: does the PonderNet anytime objective CORRUPT the per-step computation?

Hold the computation substrate fixed (deep-supervised recurrent core, halt-sup OFF so halting can't
confound), toggle ONLY the anytime loss. Report ORACLE@k (read at the true step k) = pure computation
accuracy. Prediction: anytime OFF -> oracle high (clean iteration); anytime ON -> oracle degrades for
k>=3 (the partial s_t vs final s_k objective conflict damages the shared core/readout).

Env: STEPS=2000 S=8 KTARGET=6 TMAX=8 CW=2 SEEDS=0,1
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.loops.recurrent import RecurrentDepth
from src.train.trainer import train
from src.probes import latent_probe

CONFIGS = {
    "anytime_OFF": dict(deep_sup_weight=1.0, halt_sup_weight=0.0, anytime_loss=False, gate_hop_signal=True),
    "anytime_ON":  dict(deep_sup_weight=1.0, halt_sup_weight=0.0, anytime_loss=True,  gate_hop_signal=True),
}


def main():
    steps = int(os.environ.get("STEPS", 2000)); S = int(os.environ.get("S", 8))
    k_target = int(os.environ.get("KTARGET", 6)); T_max = int(os.environ.get("TMAX", 8))
    cw = int(os.environ.get("CW", 2)); seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    dev = get_device(); eval_ks = (1, 2, 3, 4, 5, 6)
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8, inject="add", core_width=cw)

    results = {}
    for name, kw in CONFIGS.items():
        oracle_seeds = []
        for seed in seeds:
            set_seed(seed)
            m = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero", **kw)
            train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=k_target, curriculum_frac=0.5,
                  eval_every=steps, eval_ks=(1, 6), device=dev, seed=seed, log=lambda s: None)
            ps = latent_probe.perstep_accuracy(m, task, dev, eval_ks, n_steps_override=12)
            oracle_seeds.append({k: ps[k]["oracle_k_acc"] for k in eval_ks})
        oracle = {k: round(float(np.mean([o[k] for o in oracle_seeds])), 3) for k in eval_ks}
        results[name] = {"oracle_at_k": oracle}
        print(f"  {name:12s} oracle@k (computation) = {oracle}", flush=True)

    os.makedirs("results/d6", exist_ok=True)
    outp = f"results/d6/d6_S{S}.json"
    json.dump(results, open(outp, "w"), indent=2)
    off, on = results["anytime_OFF"]["oracle_at_k"], results["anytime_ON"]["oracle_at_k"]
    print(f"\n=== D6 verdict (S={S}): anytime corrupts computation? ===")
    print(f"  k={k_target} oracle: OFF={off[k_target]} vs ON={on[k_target]}  (ON << OFF => anytime objective damages the per-step computation)")
    print(f"saved {outp}")


if __name__ == "__main__":
    main()
