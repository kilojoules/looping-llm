"""Main comparison harness: train all variants on the clean depth-bound task, then evaluate
accuracy + compute vs hop-count k (including generalization to k > train range), and emit a
results JSON + figures + markdown table.

Two regimes (set by deep_sup_weight / which view supervises intermediates):
  A 'answer-only'  : vanilla, recurrent(ds=0), deq         -> can the architecture DISCOVER multi-hop?
  B 'intermediate' : recurrent(ds=1), refine, cot          -> which substrate EXECUTES taught iteration best?

Env: VARIANTS=vanilla,recurrent,deq,refine,cot  STEPS=2500  KTARGET=6  S=12  TMAX=8  TAG=main
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.models.factory import build_model, view_for
from src.train.trainer import train, evaluate
from src.eval import plots
from src.probes import latent_probe

VARIANT_KW = {
    "vanilla": {},
    "recurrent": dict(T_max=8, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                      deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero"),
    "recurrent_ao": dict(T_max=8, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                         deep_sup_weight=0.0, halt_sup_weight=0.0, init="zero"),
    "deq": dict(solver="anderson", max_iter=16, tol=1e-3, grad_steps=1),
    "refine": dict(refine_layers=2, R=8),
    "cot": dict(),
}
EVAL_OVERRIDE = {"recurrent": 16, "recurrent_ao": 16, "deq": 16, "refine": 12, "vanilla": None, "cot": None}
BASE_NAME = {"recurrent_ao": "recurrent"}     # map alias -> factory name


def main():
    variants = os.environ.get("VARIANTS", "vanilla,recurrent,deq,refine,cot").split(",")
    steps = int(os.environ.get("STEPS", 2500))
    k_target = int(os.environ.get("KTARGET", 6))
    S = int(os.environ.get("S", 8))
    T_max = int(os.environ.get("TMAX", 8))
    tag = os.environ.get("TAG", "main")
    seeds = [int(s) for s in os.environ.get("SEEDS", "0").split(",")]
    dev = get_device()
    gen_ks = (1, 2, 3, 4, 5, 6, 8, 10, 12)
    outdir = f"results/{tag}"
    os.makedirs(outdir, exist_ok=True)

    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)

    results = {}
    for name in variants:
        fac = BASE_NAME.get(name, name)
        kw = dict(VARIANT_KW[name])
        if fac == "recurrent":
            kw["T_max"] = T_max
        view = view_for(fac)
        accs_over_seeds = []
        last_model = None
        for seed in seeds:
            set_seed(seed)
            model = build_model(fac, cfg, task=task, **kw)
            p = count_params(model)
            print(f"\n===== {name} (seed {seed}) params={p/1e3:.0f}K view={view} =====", flush=True)
            t0 = time.time()
            train(model, task, view=view, steps=steps, bs=256, lr=1e-3, k_target=k_target,
                  curriculum_frac=0.5, eval_every=max(500, steps // 4), eval_ks=(1, 4, 6),
                  device=dev, seed=seed,
                  log=lambda s: print("   " + s, flush=True))
            final = evaluate(model, task, dev, gen_ks, view=view, n=1024,
                             n_steps_override=EVAL_OVERRIDE[name])
            accs_over_seeds.append({k: final[k]["acc"] for k in gen_ks})
            last_model = model
            print(f"   [{name} seed{seed}] {round(time.time()-t0)}s acc={ {k: final[k]['acc'] for k in gen_ks} }")
        # average accuracy over seeds
        mean_acc = {str(k): round(sum(a[k] for a in accs_over_seeds) / len(accs_over_seeds), 3) for k in gen_ks}
        final_steps = {str(k): evaluate(last_model, task, dev, [k], view=view, n=512,
                                        n_steps_override=EVAL_OVERRIDE[name])[k]["steps"] for k in gen_ks}
        rec = {"params": count_params(last_model), "final_acc": mean_acc, "final_steps": final_steps,
               "regime": "intermediate" if name in ("recurrent", "refine", "cot") else "answer-only",
               "view": view, "seeds": seeds}
        if fac == "recurrent":
            rec["perstep"] = latent_probe.perstep_accuracy(last_model, task, dev, gen_ks, n_steps_override=16)
            rec["oracle_acc"] = {str(k): rec["perstep"][k]["oracle_k_acc"] for k in gen_ks}
            rec["probes"] = latent_probe.run_probes(last_model, task, dev, (1, 2, 3, 4, 6, 8), n=512,
                                                    n_steps_override=16)
            # separate curve: computation ability with oracle (read-at-true-k) halting, so the Q1
            # architecture comparison isn't confounded by the (hard) adaptive-halting problem.
            results[name + "_oracle"] = {"params": rec["params"], "final_acc": rec["oracle_acc"],
                                         "final_steps": {str(k): float(k) for k in gen_ks},
                                         "regime": "intermediate(oracle-halt)", "view": view}
        results[name] = rec
        print(f"   FINAL {name}: {mean_acc}")

    with open(f"{outdir}/compare.json", "w") as f:
        json.dump(results, f, indent=2)
    plots.plot_acc_vs_k(results, f"{outdir}/acc_vs_k.png", k_train=k_target)
    plots.plot_compute_vs_k(results, f"{outdir}/compute_vs_k.png")
    for name, rec in results.items():
        if "perstep" in rec:
            plots.plot_perstep_heatmap(rec["perstep"], f"{outdir}/{name}_perstep.png")
    print("\n" + plots.markdown_table(results, gen_ks))
    print(f"\nsaved {outdir}/compare.json + figures")


if __name__ == "__main__":
    main()
