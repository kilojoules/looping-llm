"""Clean iteration-count generalization (no periodicity confound).

S=16 single-cycle (answer period = 16 > max test k = 15), train k<=8, test k=1..15.
Does the learned per-step operation extrapolate to MORE loops than trained?
  - recurrent: learned-halt acc AND oracle@k (read at true k, running up to 24 loops at inference)
  - cot: autoregressive generation
  - vanilla: fixed depth (control)

Env: STEPS=3000 S=16 KTARGET=8 TMAX=8 CW=2
"""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.models.factory import build_model, view_for
from src.train.trainer import train, evaluate
from src.probes import latent_probe
from src.eval import plots


def main():
    # Periodicity-kill: train k<=KTARGET, test k=1..15 at S (period = S > max test k) so unseen depth
    # is genuinely OUT of period. Recurrent over multiple SEEDS (the operator-extrapolation claim needs
    # >=3 seeds to leave 'speculative'); vanilla/cot are single-seed controls.
    steps = int(os.environ.get("STEPS", 3000))
    S = int(os.environ.get("S", 16)); k_target = int(os.environ.get("KTARGET", 8))
    T_max = int(os.environ.get("TMAX", 8)); cw = int(os.environ.get("CW", 2))
    bs = int(os.environ.get("BS", 256))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
    dev = get_device(os.environ.get("DEVICE"))
    eval_ks = tuple(range(1, 16))                       # 1..15 ; train boundary at k_target
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=cw)
    assert S > max(eval_ks), f"need S>{max(eval_ks)} to kill periodicity (got S={S})"

    def run(name, fac, kw, override, seed):
        set_seed(seed)
        m = build_model(fac, cfg, task=task, **kw)
        view = view_for(fac)
        print(f"\n== {name} (seed {seed}) params={count_params(m)/1e3:.0f}K ==", flush=True)
        train(m, task, view=view, steps=steps, bs=bs, lr=1e-3, k_target=k_target,
              curriculum_frac=0.5, eval_every=steps, eval_ks=(1, 4, 8), device=dev, seed=seed, log=lambda s: None)
        ev = evaluate(m, task, dev, eval_ks, view=view, n=512, n_steps_override=override)
        learned = {str(k): ev[k]["acc"] for k in eval_ks}
        oracle = None
        if fac == "recurrent":
            ps = latent_probe.perstep_accuracy(m, task, dev, eval_ks, n_steps_override=override)
            oracle = {str(k): ps[k]["oracle_k_acc"] for k in eval_ks}
        print(f"   learned acc={ {k: round(learned[str(k)],3) for k in eval_ks} }", flush=True)
        if oracle is not None:
            print(f"   oracle@k ={ {k: round(oracle[str(k)],3) for k in eval_ks} }", flush=True)
        return {"params": count_params(m), "learned": learned, "oracle": oracle}

    results = {"meta": {"S": S, "k_target": k_target, "seeds": seeds, "steps": steps,
                        "chance": round(1.0 / S, 4)}}
    # single-seed controls
    results["vanilla"] = run("vanilla", "vanilla", {}, None, seeds[0])
    results["cot"] = run("cot", "cot", {}, None, seeds[0])
    # multi-seed recurrent (the operator-extrapolation claim)
    rec_kw = dict(T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                  deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero")
    rec_per_seed = [run("recurrent", "recurrent", rec_kw, 24, s) for s in seeds]
    results["recurrent_per_seed"] = rec_per_seed

    def agg(key):  # mean/std across seeds for learned or oracle dict
        out = {}
        for k in eval_ks:
            vals = [r[key][str(k)] for r in rec_per_seed]
            out[str(k)] = {"mean": round(statistics.mean(vals), 3),
                           "std": round(statistics.pstdev(vals), 3)}
        return out
    results["recurrent_learned_agg"] = agg("learned")
    results["recurrent_oracle_agg"] = agg("oracle")

    os.makedirs("results/generalize", exist_ok=True)
    with open("results/generalize/generalize.json", "w") as f:
        json.dump(results, f, indent=2)

    # plot-compatible view (mean over seeds for the two recurrent read modes)
    p = results["recurrent_per_seed"][0]["params"]
    plot = {"vanilla": {"params": results["vanilla"]["params"],
                        "final_acc": results["vanilla"]["learned"],
                        "final_steps": {str(k): float(k) for k in eval_ks}},
            "cot": {"params": results["cot"]["params"],
                    "final_acc": results["cot"]["learned"],
                    "final_steps": {str(k): float(k) for k in eval_ks}},
            "recurrent (learned-halt)": {"params": p,
                "final_acc": {k: v["mean"] for k, v in results["recurrent_learned_agg"].items()},
                "final_steps": {str(k): float(k) for k in eval_ks}},
            "recurrent (oracle@k)": {"params": p,
                "final_acc": {k: v["mean"] for k, v in results["recurrent_oracle_agg"].items()},
                "final_steps": {str(k): float(k) for k in eval_ks}}}
    try:
        plots.plot_acc_vs_k(plot, "results/generalize/acc_vs_k.png", k_train=k_target,
                            title=f"Iteration-count generalization (S={S}, train k<={k_target}, {len(seeds)} seeds)")
    except Exception as e:
        print(f"  (plot skipped: {e})", flush=True)

    # verdict: across seeds, does oracle extrapolate past trained k while learned-halt collapses?
    chance = 1.0 / S
    unseen = [k for k in eval_ks if k > k_target]
    o = results["recurrent_oracle_agg"]; l = results["recurrent_learned_agg"]
    o_un = round(statistics.mean(o[str(k)]["mean"] for k in unseen), 3)
    l_un = round(statistics.mean(l[str(k)]["mean"] for k in unseen), 3)
    print(f"\n=== UNSEEN k>{k_target} (S={S}, no periodicity), mean over {len(seeds)} seeds ===")
    print(f"  recurrent oracle@k = {o_un}   recurrent learned-halt = {l_un}   (chance={chance:.3f})")
    for k in unseen:
        print(f"   k={k:2d}: oracle={o[str(k)]['mean']:.2f}±{o[str(k)]['std']:.2f}  "
              f"learned={l[str(k)]['mean']:.2f}±{l[str(k)]['std']:.2f}")
    verdict = ("operator EXTRAPOLATES out of period while learned-halt collapses"
               if (o_un - chance > 0.3 and o_un - l_un > 0.3) else
               "no clean operator-extrapolation once periodicity removed")
    print(f"  VERDICT: {verdict}")
    print("\nsaved results/generalize/")


if __name__ == "__main__":
    main()
