"""Depth-vs-width / re-injection — is INPUT RE-INJECTION (not params, not tying) the active ingredient
that lets a tied recurrent core learn-and-extrapolate the iterated operator?

Matched architecture / params / deep-sup, vary only input re-injection on the weight-tied core:
  inject=add  : the original embedding is re-added every step (our standard recurrent)
  inject=none : the tied core iterates with NO re-injection (state must carry everything)
plus a vanilla untied dense stack (more params, no tying, no per-step signal) as the param control.
Readout: in-dist oracle@k (does it learn the reusable operator?) and unseen-k oracle (extrapolation;
S=8 so unseen is periodicity-confounded — reported as context, the in-dist learning gap is the clean part).

Env: STEPS=3000 SEED=0 S=8 KTARGET=6 BS=256
"""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.models.factory import build_model
from src.train.trainer import train, evaluate
from src.probes import latent_probe


def main():
    steps = int(os.environ.get("STEPS", 3000)); seed = int(os.environ.get("SEED", 0))
    S = int(os.environ.get("S", 8)); kt = int(os.environ.get("KTARGET", 6)); bs = int(os.environ.get("BS", 256))
    dev = get_device(os.environ.get("DEVICE"))
    indist = list(range(1, kt + 1)); unseen = list(range(kt + 1, 11))
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")

    def mkcfg(inject):
        return ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                           n_blocks=6, inject=inject, core_width=2)

    arms = {
        "tied+inject(add)":  ("recurrent", "add"),
        "tied,no-inject":    ("recurrent", "none"),
        "vanilla(untied)":   ("vanilla", "add"),
    }
    results = {"meta": {"S": S, "k_target": kt, "seed": seed, "chance": round(1 / S, 3)}}
    for name, (fac, inject) in arms.items():
        set_seed(seed)
        cfg = mkcfg(inject)
        if fac == "recurrent":
            m = build_model("recurrent", cfg, task=task, T_max=8, halt="pondernet", lambda_p=0.2,
                            ponder_weight=0.01, deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero")
        else:
            m = build_model("vanilla", cfg, task=task)
        train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=kt, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
        m.eval()
        if fac == "recurrent":
            ps = latent_probe.perstep_accuracy(m, task, dev, tuple(indist + unseen), n_steps_override=12)
            ind = round(statistics.mean(ps[k]["oracle_k_acc"] for k in indist), 3)
            uns = round(statistics.mean(ps[k]["oracle_k_acc"] for k in unseen), 3)
        else:
            ev = evaluate(m, task, dev, tuple(indist + unseen), view="latent", n=512)
            ind = round(statistics.mean(ev[k]["acc"] for k in indist), 3)
            uns = round(statistics.mean(ev[k]["acc"] for k in unseen), 3)
        results[name] = {"params": count_params(m), "indist_oracle": ind, "unseen_oracle": uns}
        print(f"  {name:18s} params={count_params(m)/1e3:.0f}K  in-dist oracle={ind:.3f}  unseen={uns:.3f}", flush=True)

    os.makedirs("results/depth_width", exist_ok=True)
    json.dump(results, open("results/depth_width/depth_width.json", "w"), indent=2)
    add = results["tied+inject(add)"]["indist_oracle"]; non = results["tied,no-inject"]["indist_oracle"]
    van = results["vanilla(untied)"]["indist_oracle"]
    print(f"\n=== in-dist oracle: tied+inject={add}  tied-no-inject={non}  vanilla-untied={van} (chance={round(1/S,3)}) ===")
    verdict = ("RE-INJECTION is the active ingredient — the tied core learns the reusable operator ONLY with re-injection"
               if add - non > 0.3 and add - van > 0.3 else
               "no clean re-injection effect (tied-no-inject also learns / add doesn't beat vanilla)")
    print(f"VERDICT: {verdict}")
    print("saved results/depth_width/depth_width.json")


if __name__ == "__main__":
    main()
