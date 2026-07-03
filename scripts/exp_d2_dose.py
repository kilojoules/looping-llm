"""D2 sharpened — per-step supervision DOSE-RESPONSE: is the loop's win carried by the per-step
signal, not the recurrent bias? Architecture/params/BPTT/halting held FIXED; only the deep-supervision
loss is varied on iterated_permutation (S=16, clean / no periodicity).

Floors: vanilla (no loop) and rec_ao (loop, deep_sup_weight=0 — answer-only). Then the same deep-sup
loop with supervision (A) DENSITY swept (all / every2 / every3 / first / last) and (B) QUALITY swept
(gold / 10% / 25% / 50% label noise on s_t). The rec_ao vs deep_all pair differs ONLY in the per-step
compute target. Readouts per config (mean over seeds): in-distribution k<=6 accuracy (oracle@k = read
at true step, isolating computation from halting; and learned-halt), unseen k=7..10 oracle, and s_t
linear-probe decodability (does a clean reusable operator crystallize?). Primary question: the minimum
density / maximum noise at which the loop SEPARATES from the rec_ao floor, and whether it's a threshold
or a smooth dose-response.

Env: STEPS=2500 SEEDS=0,1 S=16 KTARGET=6 TMAX=8 BS=256  [CONFIGS=comma,subset to restrict]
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


def main():
    steps = int(os.environ.get("STEPS", 2500))
    S = int(os.environ.get("S", 16)); k_target = int(os.environ.get("KTARGET", 6))
    T_max = int(os.environ.get("TMAX", 8)); bs = int(os.environ.get("BS", 256))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    dev = get_device(os.environ.get("DEVICE"))
    indist = list(range(1, k_target + 1)); unseen = list(range(k_target + 1, 11))
    eval_ks = tuple(indist + unseen)
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)

    # shared recurrent halting recipe; the only thing that moves is deep-sup density/noise
    base = dict(T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                halt_sup_weight=0.5, init="zero")
    def rec(**over):
        d = dict(base); d.update(over); return ("recurrent", d)

    CONFIGS = {
        "vanilla":        ("vanilla", {}),                                   # no-loop floor
        "rec_ao":         rec(deep_sup_weight=0.0),                          # loop, no per-step signal
        # (A) intermediate-scaffolding density sweep, gold targets, answer-step ALWAYS supervised
        # (so thinning isolates sparse intermediate scaffolding, not dropping the endpoint).
        "deep_all":       rec(deep_sup_weight=1.0, deep_sup_steps="all"),
        "deep_every2":    rec(deep_sup_weight=1.0, deep_sup_steps="every2", deep_sup_keep_answer_step=True),
        "deep_every3":    rec(deep_sup_weight=1.0, deep_sup_steps="every3", deep_sup_keep_answer_step=True),
        "deep_first":     rec(deep_sup_weight=1.0, deep_sup_steps="first", deep_sup_keep_answer_step=True),
        "deep_last":      rec(deep_sup_weight=1.0, deep_sup_steps="last"),   # endpoint only = scaffolding floor
        # (B) quality sweep, full density
        "deep_noise.10":  rec(deep_sup_weight=1.0, deep_sup_steps="all", deep_sup_noise=0.10, deep_sup_n_symbols=S),
        "deep_noise.25":  rec(deep_sup_weight=1.0, deep_sup_steps="all", deep_sup_noise=0.25, deep_sup_n_symbols=S),
        "deep_noise.50":  rec(deep_sup_weight=1.0, deep_sup_steps="all", deep_sup_noise=0.50, deep_sup_n_symbols=S),
    }
    only = os.environ.get("CONFIGS")
    if only:
        CONFIGS = {k: v for k, v in CONFIGS.items() if k in only.split(",")}

    def run_one(name, fac, kw, seed):
        set_seed(seed)
        m = build_model(fac, cfg, task=task, **kw)
        view = view_for(fac)
        train(m, task, view=view, steps=steps, bs=bs, lr=1e-3, k_target=k_target,
              curriculum_frac=0.5, eval_every=steps, eval_ks=(1, k_target), device=dev, seed=seed,
              log=lambda s: None)
        if fac == "recurrent":
            ps = latent_probe.perstep_accuracy(m, task, dev, eval_ks, n_steps_override=max(12, T_max + 4))
            oracle = {k: ps[k]["oracle_k_acc"] for k in eval_ks}
            learned = {k: ps[k]["learned_halt_acc"] for k in eval_ks}
            try:
                tr = latent_probe.collect_traces(m, task, dev, indist, n_steps_override=max(12, T_max + 4))
                diag = latent_probe.intermediate_probe(tr)["partial_s_t_at_step_t"]
                probe = round(statistics.mean([v for v in (diag.values() if isinstance(diag, dict) else diag)
                                               if isinstance(v, (int, float))][:k_target]), 3)
            except Exception as e:
                probe = None
        else:
            ev = evaluate(m, task, dev, eval_ks, view=view, n=512)
            oracle = {k: ev[k]["acc"] for k in eval_ks}    # no loop -> oracle == fixed-depth acc
            learned = dict(oracle); probe = None
        return {"params": count_params(m),
                "indist_oracle": round(statistics.mean(oracle[k] for k in indist), 3),
                "indist_learned": round(statistics.mean(learned[k] for k in indist), 3),
                "unseen_oracle": round(statistics.mean(oracle[k] for k in unseen), 3),
                "probe_s_t": probe,
                "oracle_by_k": {str(k): round(oracle[k], 3) for k in eval_ks}}

    results = {"meta": {"S": S, "k_target": k_target, "seeds": seeds, "steps": steps,
                        "chance": round(1.0 / S, 4)}}
    for name, (fac, kw) in CONFIGS.items():
        per_seed = []
        for seed in seeds:
            r = run_one(name, fac, kw, seed)
            per_seed.append(r)
            print(f"  {name:14s} seed{seed}: in-dist oracle={r['indist_oracle']:.3f} "
                  f"learned={r['indist_learned']:.3f}  unseen={r['unseen_oracle']:.3f} "
                  f"probe_s_t={r['probe_s_t']}", flush=True)
        agg = {kk: round(statistics.mean(r[kk] for r in per_seed), 3)
               for kk in ("indist_oracle", "indist_learned", "unseen_oracle")}
        agg["probe_s_t"] = (round(statistics.mean(r["probe_s_t"] for r in per_seed), 3)
                            if all(r["probe_s_t"] is not None for r in per_seed) else None)
        agg["params"] = per_seed[0]["params"]
        results[name] = {"agg": agg, "per_seed": per_seed}
        print(f"  >> {name:14s} MEAN in-dist oracle={agg['indist_oracle']:.3f} "
              f"learned={agg['indist_learned']:.3f} unseen={agg['unseen_oracle']:.3f} "
              f"probe={agg['probe_s_t']}\n", flush=True)

    os.makedirs("results/d2_dose", exist_ok=True)
    path = "results/d2_dose/d2_dose.json"
    merged = json.load(open(path)) if os.path.exists(path) else {}
    merged.update(results)                      # update only the configs we re-ran; keep the rest
    json.dump(merged, open(path, "w"), indent=2)

    # verdict over the MERGED set (so a partial re-run still reports against the full floor/ceiling)
    if "rec_ao" in merged and "vanilla" in merged:
        floor = max(merged["rec_ao"]["agg"]["indist_oracle"], merged["vanilla"]["agg"]["indist_oracle"])
        hi, lo = floor + 0.10, floor - 0.10
        print(f"=== DOSE-RESPONSE (S={S}, k<={k_target}); answer-only floor (max rec_ao/vanilla)={floor:.3f} ===")
        for c in ("deep_all", "deep_every2", "deep_every3", "deep_first", "deep_last",
                  "deep_noise.10", "deep_noise.25", "deep_noise.50"):
            if c not in merged:
                continue
            v = merged[c]["agg"]["indist_oracle"]
            tag = ("ABOVE floor (scaffolding helps)" if v > hi else
                   "BELOW floor (sparse targets HURT)" if v < lo else "~at floor")
            print(f"   {c:14s} in-dist oracle={v:.3f}  ({v - floor:+.3f} vs floor)  {tag}  probe={merged[c]['agg']['probe_s_t']}")
        print("  Read: per-step targets above the floor => the signal (not the loop) carries the win; "
              "below the floor => sparse/contradictory targets are worse than none.")
    print("\nsaved results/d2_dose/d2_dose.json")


if __name__ == "__main__":
    main()
