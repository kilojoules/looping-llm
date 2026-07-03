"""WIDTH-SCALE stress test: is the operator/control dissociation actually width-invariant?

The bridge asserts its findings are 'scale-robust' but NEVER varies scale. This sweeps the model width
(n_embed in {64,128,256}) on the single most-replicated leg — the iteration-count dissociation: does the
re-applied operator extrapolate (oracle@k past trained k) while the learned halt collapses, at EVERY
width? If the dissociation holds across widths, 'scale-robust' earns a (small) empirical footing; if it
moves, the bridge must say where. iterperm S=16 (period 16 > max test k=12 => OOD genuinely out of period),
train k<=6, recurrent only, 2 seeds/width.

Env: STEPS=3500 WIDTHS=64,128,256 SEEDS=0,1 S=16 KTARGET=6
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
    steps = int(os.environ.get("STEPS", 3500)); S = int(os.environ.get("S", 16))
    k_target = int(os.environ.get("KTARGET", 6)); T_max = int(os.environ.get("TMAX", 8))
    cw = int(os.environ.get("CW", 2)); bs = int(os.environ.get("BS", 256)); override = 14
    widths = [int(w) for w in os.environ.get("WIDTHS", "64,128,256").split(",")]
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    dev = get_device(os.environ.get("DEVICE"))
    eval_ks = tuple(range(1, 13))                        # 1..12 ; train boundary at k_target=6
    unseen = [k for k in eval_ks if k > k_target]
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    assert S > max(eval_ks)

    path = "results/width_scale/width_scale.json"
    os.makedirs("results/width_scale", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {"meta": {"S": S, "k_target": k_target,
                                                                           "chance": round(1.0 / S, 4)}}

    rec_kw = dict(T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                  deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero")

    for w in widths:
        wk = f"n_embed{w}"
        results.setdefault(wk, {})
        cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=w, n_head=8,
                          n_blocks=6, inject="add", core_width=cw)
        for seed in seeds:
            sk = str(seed)
            if sk in results[wk]:
                print(f"  skip {wk} seed{seed} (cached)", flush=True); continue
            set_seed(seed)
            m = build_model("recurrent", cfg, task=task, **rec_kw)
            print(f"\n== {wk} seed{seed} params={count_params(m)/1e3:.0f}K ==", flush=True)
            train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=k_target,
                  curriculum_frac=0.5, eval_every=steps, eval_ks=(1, 4, 6), device=dev, seed=seed, log=lambda s: None)
            ev = evaluate(m, task, dev, eval_ks, view="latent", n=512, n_steps_override=override)
            ps = latent_probe.perstep_accuracy(m, task, dev, eval_ks, n_steps_override=override)
            learned = {str(k): round(ev[k]["acc"], 3) for k in eval_ks}
            oracle = {str(k): round(ps[k]["oracle_k_acc"], 3) for k in eval_ks}
            results[wk][sk] = {"params": count_params(m), "learned": learned, "oracle": oracle}
            json.dump(results, open(path, "w"), indent=2)
            o_un = round(statistics.mean(oracle[str(k)] for k in unseen), 3)
            l_un = round(statistics.mean(learned[str(k)] for k in unseen), 3)
            print(f"   in-dist oracle@6={oracle['6']:.2f} | UNSEEN(k>{k_target}) oracle={o_un:.2f} learned={l_un:.2f}", flush=True)

    print("\n=== WIDTH-SCALE: operator/control dissociation vs n_embed (mean over seeds) ===")
    chance = 1.0 / S
    print(f"  {'width':10s} {'params':>8s} {'in-dist o@6':>11s} {'OOD oracle':>11s} {'OOD learned':>12s}   verdict")
    for w in widths:
        wk = f"n_embed{w}"
        if not results.get(wk):
            continue
        seedrows = list(results[wk].values())
        def m_(key, split):
            ks = unseen if split == "ood" else [k_target]
            return round(statistics.mean(r[key][str(k)] for r in seedrows for k in ks), 3)
        params = seedrows[0]["params"]
        o_un, l_un, o_in = m_("oracle", "ood"), m_("learned", "ood"), m_("oracle", "in")
        v = "DISSOCIATES" if (o_un - chance > 0.25 and o_un - l_un > 0.25) else "no clean dissociation"
        print(f"  {wk:10s} {params/1e3:7.0f}K {o_in:11.2f} {o_un:11.2f} {l_un:12.2f}   {v}  ({len(seedrows)} seeds)")
    print(f"  (chance={chance:.3f})\nsaved {path}")


if __name__ == "__main__":
    main()
