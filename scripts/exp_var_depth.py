"""Variable-depth training — does Huginn-style random-T training crack the exit-policy (control) wall?

Our strongest finding: every learned halt FAILS to extrapolate to unseen depth (its chosen step plateaus
at the max trained k). The WRITEUP's named-but-untested fix (H2) is variable-depth training: randomize the
loop count T per batch so the operator is learned independent of depth and the gate must read "am I done"
from content rather than a fixed schedule. Here: fixed-T baseline vs variable-T, both deep-sup + halt-sup,
iterperm S=16 (out of period), train k<=6. Readouts per k (in-dist 1..6, unseen 7..12): oracle@k (operator),
learned-halt accuracy, and the gate's MEAN CHOSEN STEP vs true k (does it track k OOD, or plateau?).

Env: STEPS=4000 SEEDS=0,1 S=16 KTARGET=6 TMAX=10 BS=256
"""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.models.factory import build_model
from src.train.trainer import train
from src.probes import latent_probe


def main():
    steps = int(os.environ.get("STEPS", 4000)); S = int(os.environ.get("S", 16))
    kt = int(os.environ.get("KTARGET", 6)); Tmax = int(os.environ.get("TMAX", 10))
    bs = int(os.environ.get("BS", 256)); seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    dev = get_device(os.environ.get("DEVICE"))
    indist = list(range(1, kt + 1)); unseen = list(range(kt + 1, 13))
    eval_ks = tuple(indist + unseen)
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)
    rec = dict(T_max=Tmax, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
               deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero")

    def run(mode, seed):
        set_seed(seed)
        m = build_model("recurrent", cfg, task=task, **rec)
        fn = None
        if mode == "variable":
            g = torch.Generator().manual_seed(1000 + seed)
            fn = lambda step, kcur: int(torch.randint(max(kcur, 2), Tmax + 1, (1,), generator=g).item())
        train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=kt, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None,
              train_n_steps_fn=fn)
        m.eval()
        ps = latent_probe.perstep_accuracy(m, task, dev, eval_ks, n_steps_override=15)
        oracle = {k: ps[k]["oracle_k_acc"] for k in eval_ks}
        halt = {k: ps[k]["mean_halt_step"] for k in eval_ks}
        indist_oracle = round(statistics.mean(oracle[k] for k in indist), 3)
        # does the gate's chosen step TRACK k out of distribution? slope over unseen k.
        xs = unseen; ys = [halt[k] for k in unseen]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        slope = round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom, 3) if denom else 0.0
        return dict(indist_oracle=indist_oracle,
                    unseen_oracle=round(statistics.mean(oracle[k] for k in unseen), 3),
                    halt_at6=round(halt[kt], 2), halt_at10=round(halt[10], 2), halt_at12=round(halt[12], 2),
                    halt_slope_unseen=slope,
                    oracle_by_k={str(k): round(oracle[k], 3) for k in eval_ks},
                    halt_by_k={str(k): round(halt[k], 2) for k in eval_ks})

    results = {"meta": {"S": S, "k_target": kt, "Tmax": Tmax, "seeds": seeds, "steps": steps}}
    for mode in ("fixed", "variable"):
        per_seed = [run(mode, s) for s in seeds]
        for s, r in zip(seeds, per_seed):
            print(f"  {mode:8s} seed{s}: in-dist oracle={r['indist_oracle']:.3f} unseen={r['unseen_oracle']:.3f} | "
                  f"halt@k=6/10/12 = {r['halt_at6']}/{r['halt_at10']}/{r['halt_at12']}  "
                  f"halt-slope(unseen)={r['halt_slope_unseen']}", flush=True)
        # crystallization-gated aggregate (only seeds that learned the operator in-dist)
        cryst = [r for r in per_seed if r["indist_oracle"] >= 0.8]
        agg = {"n_crystallized": len(cryst)}
        if cryst:
            for kk in ("indist_oracle", "unseen_oracle", "halt_at6", "halt_at10", "halt_at12", "halt_slope_unseen"):
                agg[kk] = round(statistics.mean(r[kk] for r in cryst), 3)
        results[mode] = {"per_seed": per_seed, "agg": agg}
        print(f"  >> {mode:8s} crystallized={agg['n_crystallized']}/{len(seeds)}  "
              f"{'halt@6/10/12=%.1f/%.1f/%.1f slope=%.2f' % (agg.get('halt_at6',0),agg.get('halt_at10',0),agg.get('halt_at12',0),agg.get('halt_slope_unseen',0)) if cryst else '(none crystallized)'}\n", flush=True)

    os.makedirs("results/var_depth", exist_ok=True)
    json.dump(results, open("results/var_depth/var_depth.json", "w"), indent=2)
    f, v = results["fixed"]["agg"], results["variable"]["agg"]
    print(f"=== control wall vs variable-depth (crystallized seeds; halt chosen-step should TRACK k if fixed) ===")
    if f.get("n_crystallized") and v.get("n_crystallized"):
        print(f"  fixed:    halt@6/10/12 = {f['halt_at6']}/{f['halt_at10']}/{f['halt_at12']}  slope(unseen)={f['halt_slope_unseen']}")
        print(f"  variable: halt@6/10/12 = {v['halt_at6']}/{v['halt_at10']}/{v['halt_at12']}  slope(unseen)={v['halt_slope_unseen']}")
        crack = v["halt_slope_unseen"] > 0.3 and v["halt_slope_unseen"] - f["halt_slope_unseen"] > 0.2
        print(f"  VERDICT: {'variable-depth makes the halt TRACK k OOD — cracks the control wall' if crack else 'control wall ROBUST to variable-depth (halt still plateaus OOD)'}")
    else:
        print("  (insufficient crystallized seeds to judge — consider more steps/seeds)")
    print("saved results/var_depth/var_depth.json")


if __name__ == "__main__":
    main()
