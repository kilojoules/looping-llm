"""Second testbed (robustness): S_5 permutation composition / state tracking.

Non-solvable group => no constant-depth shortcut, and (unlike single-cycle iterated_permutation) NO
periodicity in k, so generalization tests are confound-free. Difficulty = sequence length n; there is
NO difficulty token (the gate must infer difficulty from the sequence), so the recurrent uses
gate_hop_signal=False throughout.

Checks our key findings transfer off iterated_permutation:
  D2 depth-vs-params (vanilla wall vs recurrent), D3 probe reads true partial, D4 oracle vs learned,
  D7 supervised vs emergent (anytime, no halt-sup) adaptive halting + generalization to unseen n.

Env: STEPS=3500 NELEM=5 KTARGET=6 TMAX=10 CW=2
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.models.base_transformer import VanillaTransformer
from src.loops.recurrent import RecurrentDepth
from src.train.trainer import train, evaluate
from src.probes import latent_probe


def main():
    steps = int(os.environ.get("STEPS", 4000)); NELEM = int(os.environ.get("NELEM", 5))
    k_target = int(os.environ.get("KTARGET", 8)); T_max = int(os.environ.get("TMAX", 10))
    cw = int(os.environ.get("CW", 2)); maxk = int(os.environ.get("MAXK", 16))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    dev = get_device(); eval_ks = list(range(1, maxk + 1)); infer = maxk + 4
    task = get_task("perm_composition", n_elem=NELEM, k_vocab=max(32, maxk + 2))
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=64, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=cw)
    print(f"S{NELEM} composition: vocab={task.vocab_size} gens={task.G} (chance={1/NELEM:.3f})", flush=True)

    rec_kw = dict(T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
                  gate_hop_signal=False)   # no difficulty token in this task
    builders = {
        "vanilla":   lambda: VanillaTransformer(cfg),
        "recurrent": lambda: RecurrentDepth(cfg, deep_sup_weight=1.0, halt_sup_weight=0.5, **rec_kw),
        "emergent":  lambda: RecurrentDepth(cfg, deep_sup_weight=1.0, halt_sup_weight=0.0,
                                            anytime_loss=True, **rec_kw),
    }

    results = {}
    for name, build in builders.items():
        set_seed(0)
        m = build()
        is_rec = name != "vanilla"
        ov = infer if is_rec else None
        print(f"\n== {name} params={count_params(m)/1e3:.0f}K ==", flush=True)
        train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=k_target, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, k_target), device=dev, seed=0, log=lambda s: None)
        ev = evaluate(m, task, dev, eval_ks, view="latent", n=1024, n_steps_override=ov)
        rec = {"params": count_params(m), "acc": {k: ev[k]["acc"] for k in eval_ks},
               "steps": {k: ev[k]["steps"] for k in eval_ks}}
        if is_rec:
            ps = latent_probe.perstep_accuracy(m, task, dev, eval_ks, n_steps_override=infer)
            rec["oracle"] = {k: ps[k]["oracle_k_acc"] for k in eval_ks}
            pr = latent_probe.run_probes(m, task, dev, (1, 2, 3, 4, 5, 6), n=512, n_steps_override=infer)
            rec["probe_partial_s_t"] = pr["intermediate_probe"]["partial_s_t_at_step_t"]
        results[name] = rec
        print(f"   acc={rec['acc']}", flush=True)
        if is_rec:
            print(f"   oracle@k={rec['oracle']}\n   steps/k={rec['steps']}\n   probe s_t@t={rec['probe_partial_s_t']}", flush=True)

    os.makedirs("results/s5", exist_ok=True)
    json.dump(results, open("results/s5/s5.json", "w"), indent=2)
    print("\n=== S5 robustness summary (trained k<=%d, test up to %d) ===" % (k_target, maxk))
    for n, r in results.items():
        tr = round(float(np.mean([r["acc"][k] for k in range(1, k_target + 1)])), 3)
        un = round(float(np.mean([r["acc"][k] for k in range(k_target + 1, maxk + 1)])), 3)
        print(f"  {n:10s} trained-k acc={tr}  unseen-k acc={un}")
    print("saved results/s5/s5.json")


if __name__ == "__main__":
    main()
