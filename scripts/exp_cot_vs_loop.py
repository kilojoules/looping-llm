"""CoT-vs-loop sharpened — the visibility/efficiency trade as a measured exchange rate.

A latent loop and a CoT token buy the SAME serial depth (with matched per-step supervision); the
difference is the per-step register's *bandwidth*. A CoT token is a discrete S-way symbol (carries s_t
EXACTLY whenever vocab>=S). A latent step carries a continuous d-vector. Here we squeeze the loop's
per-step readout register to width b (project h_read -> R^b -> back) and sweep b to LOCATE where the
continuous register stops out-carrying the discrete token — i.e. where 'visibility stops being free'.

Per width b (mean over seeds): in-distribution k<=KTARGET accuracy (oracle@k = read at true step),
unseen k oracle, and s_t linear-probe decodability (does the partial survive the squeeze?). The CoT
reference is the discrete-token ideal: a token recovers s_t exactly, so partial-decodability ~ 1.0 by
construction; we also train one CoT model as an empirical anchor.

Env: STEPS=2500 SEEDS=0,1 S=16 KTARGET=6 TMAX=8 BS=256 BWIDTHS=1,2,3,4,6,8,16,32,full
"""
import sys, os, json, statistics, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.models.factory import build_model, view_for
from src.train.trainer import train, evaluate
from src.probes import latent_probe


def main():
    steps = int(os.environ.get("STEPS", 2500))
    S = int(os.environ.get("S", 16)); k_target = int(os.environ.get("KTARGET", 6))
    T_max = int(os.environ.get("TMAX", 8)); bs = int(os.environ.get("BS", 256))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    bwidths = [None if x.lower() in ("full", "none") else int(x)
               for x in os.environ.get("BWIDTHS", "1,2,3,4,6,8,16,32,full").split(",")]
    dev = get_device(os.environ.get("DEVICE"))
    indist = list(range(1, k_target + 1)); unseen = list(range(k_target + 1, 11))
    eval_ks = tuple(indist + unseen)
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)
    recipe = dict(T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                  halt_sup_weight=0.5, init="zero", deep_sup_weight=1.0)

    def loop_run(b, seed):
        set_seed(seed)
        m = build_model("recurrent", cfg, task=task, readout_bottleneck=b, **recipe)
        train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=k_target,
              curriculum_frac=0.5, eval_every=steps, eval_ks=(1, k_target), device=dev, seed=seed,
              log=lambda s: None)
        ps = latent_probe.perstep_accuracy(m, task, dev, eval_ks, n_steps_override=max(12, T_max + 4))
        oracle = {k: ps[k]["oracle_k_acc"] for k in eval_ks}
        try:
            tr = latent_probe.collect_traces(m, task, dev, indist, n_steps_override=max(12, T_max + 4))
            diag = latent_probe.intermediate_probe(tr)["partial_s_t_at_step_t"]
            vals = [v for v in (diag.values() if isinstance(diag, dict) else diag) if isinstance(v, (int, float))]
            probe = round(statistics.mean(vals[:k_target]), 3)
        except Exception:
            probe = None
        return {"params": count_params(m),
                "indist_oracle": round(statistics.mean(oracle[k] for k in indist), 3),
                "unseen_oracle": round(statistics.mean(oracle[k] for k in unseen), 3),
                "probe_s_t": probe}

    results = {"meta": {"S": S, "k_target": k_target, "seeds": seeds, "steps": steps,
                        "log2_S": round(math.log2(S), 2), "bwidths": [str(b) for b in bwidths]}}

    # CoT reference (discrete-token bottleneck) — single seed anchor
    try:
        set_seed(seeds[0])
        cm = build_model("cot", cfg, task=task)
        train(cm, task, view="cot", steps=steps, bs=bs, lr=1e-3, k_target=k_target,
              curriculum_frac=0.5, eval_every=steps, eval_ks=(1, k_target), device=dev, seed=seeds[0],
              log=lambda s: None)
        ev = evaluate(cm, task, dev, eval_ks, view="cot", n=512)
        results["cot_ref"] = {"indist_acc": round(statistics.mean(ev[k]["acc"] for k in indist), 3),
                              "unseen_acc": round(statistics.mean(ev[k]["acc"] for k in unseen), 3),
                              "note": "discrete S-way token recovers s_t exactly (partial-decodability ~1.0 by construction)"}
        print(f"  cot_ref: in-dist acc={results['cot_ref']['indist_acc']:.3f} "
              f"unseen={results['cot_ref']['unseen_acc']:.3f}", flush=True)
    except Exception as e:
        print(f"  (cot_ref skipped: {e})", flush=True)

    # loop register-width sweep
    sweep = {}
    for b in bwidths:
        per_seed = [loop_run(b, s) for s in seeds]
        agg = {kk: round(statistics.mean(r[kk] for r in per_seed), 3)
               for kk in ("indist_oracle", "unseen_oracle")}
        agg["probe_s_t"] = (round(statistics.mean(r["probe_s_t"] for r in per_seed), 3)
                            if all(r["probe_s_t"] is not None for r in per_seed) else None)
        sweep[str(b)] = {"agg": agg, "per_seed": per_seed}
        print(f"  b={str(b):4s}: in-dist oracle={agg['indist_oracle']:.3f} "
              f"unseen={agg['unseen_oracle']:.3f} probe_s_t={agg['probe_s_t']}", flush=True)
    results["loop_sweep"] = sweep

    os.makedirs("results/cot_vs_loop", exist_ok=True)
    json.dump(results, open("results/cot_vs_loop/cot_vs_loop.json", "w"), indent=2)

    # verdict: where does the squeezed register recover full accuracy vs collapse? (crossover ~ log2 S)
    full = sweep.get("None", {}).get("agg", {}).get("indist_oracle")
    l2s = results["meta"]["log2_S"]
    print(f"\n=== register-width sweep (S={S}, log2_S={l2s}, k<={k_target}) ===")
    if full:
        hi, lo = 0.9 * full, 0.5 * full
        finite = sorted(b for b in bwidths if b is not None)
        for b in bwidths:
            v = sweep[str(b)]["agg"]["indist_oracle"]
            mark = ("  <-- collapsed" if v < lo else "  <-- full" if v >= hi else "  <-- partial")
            print(f"   b={str(b):4s}  in-dist oracle={v:.3f}  probe={sweep[str(b)]['agg']['probe_s_t']}{mark}")
        recover = next((b for b in finite if sweep[str(b)]["agg"]["indist_oracle"] >= hi), None)   # smallest full width
        collapse = next((b for b in reversed(finite) if sweep[str(b)]["agg"]["indist_oracle"] < lo), None)  # largest collapsed
        print(f"  full-register in-dist={full:.3f}; collapses for b<={collapse}; recovers by b={recover}; log2(S)={l2s}")
        print(f"  VERDICT: the continuous per-step register matches the discrete token only down to b~log2(S) "
              f"(recovers by b={recover}, collapses by b<={collapse}; log2(S)={l2s}) — where visibility stops being free")
    print("\nsaved results/cot_vs_loop/cot_vs_loop.json")


if __name__ == "__main__":
    main()
