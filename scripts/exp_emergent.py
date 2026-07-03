"""Verify + stress-test the surprising EMERGENT adaptive-halting result.

exp_haltsignal found (1 seed, S=8): a recurrent model with deep-sup + PonderNet anytime loss, NO
halt-supervision, and NO hop-token handed to the gate, learns adaptive halting (corr(k,E[steps])=1.0)
— while the SAME setup WITH the k-signal fails. I.e. denying the gate the categorical k-shortcut
forces content-based halting that works (Challenge A: halting with no stop-step supervision).

This script (a) verifies across seeds, and (b) tests the real prize — GENERALIZATION to unseen k at
S=16 (period 16 > max test k=15, no periodicity confound). Compares, on each trained model:
  oracle@k  | learned-gate (its own halting) | confidence@τ (post-hoc, k-free)
across k=1..15, train k<=8.

Configs:
  haltsup        : deep-sup + halt-sup + k-signal (the supervised recipe; expect NO generalization)
  emergent       : deep-sup + anytime loss, NO halt-sup, NO k-signal (expect generalization?)

Env: STEPS=3000 S=16 KTARGET=8 SEEDS=0,1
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

CONFIGS = {
    "haltsup":  dict(deep_sup_weight=1.0, halt_sup_weight=0.5, anytime_loss=False, gate_hop_signal=True),
    "emergent": dict(deep_sup_weight=1.0, halt_sup_weight=0.0, anytime_loss=True,  gate_hop_signal=False),
}


@torch.no_grad()
def confidence_halt(step_logits, tau):
    conf = step_logits.softmax(-1).max(-1).values
    crossed = conf >= tau
    has = crossed.any(1)
    first = torch.where(has, crossed.float().argmax(1),
                        torch.full_like(has, conf.shape[1] - 1, dtype=torch.long))
    ar = torch.arange(step_logits.shape[0], device=step_logits.device)
    return step_logits[ar, first].argmax(-1), (first + 1)


def main():
    steps = int(os.environ.get("STEPS", 3000))
    S = int(os.environ.get("S", 12)); k_target = int(os.environ.get("KTARGET", 6))
    T_max = int(os.environ.get("TMAX", 8)); cw = int(os.environ.get("CW", 2))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    infer = S + 6                                       # enough loops for oracle@(S-1)
    dev = get_device()
    eval_ks = list(range(1, S)); trained = list(range(1, k_target + 1))   # k<S avoids period wraparound
    unseen = [k for k in eval_ks if k > k_target]
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=96, n_embed=128, n_head=8,
                      inject="add", core_width=cw)

    @torch.no_grad()
    def collect(model, k, n=512):
        b = task.sample(n, ks=torch.full((n,), k), view="latent", seed=4321 + k).to(dev)
        return b, model(b.input_ids, readout_pos=b.readout_pos, n_steps_override=infer)

    results = {}
    for name, kw in CONFIGS.items():
        per_seed = []
        for seed in seeds:
            set_seed(seed)
            model = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                                   init="zero", **kw)
            print(f"\n== {name} seed{seed} ==", flush=True)
            train(model, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=k_target,
                  curriculum_frac=0.5, eval_every=steps, eval_ks=(1, k_target), device=dev, seed=seed, log=lambda s: None)
            model.eval()
            # tune confidence tau on trained k
            best_tau, best = 0.9, -1
            for tau in (0.5, 0.7, 0.9, 0.95, 0.99):
                a = []
                for k in trained:
                    b, out = collect(model, k)
                    p, _ = confidence_halt(out["step_logits"], tau)
                    a.append((p == b.answer).float().mean().item())
                if np.mean(a) > best:
                    best, best_tau = np.mean(a), tau
            rows = {}
            for k in eval_ks:
                b, out = collect(model, k, n=1024)
                SL = out["step_logits"]
                oc = (SL[:, min(k, infer) - 1].argmax(-1) == b.answer).float().mean().item()
                lr_acc = (out["answer_logits"].argmax(-1) == b.answer).float().mean().item()
                lr_step = float(out["halt_step"].float().mean())
                cp, cs = confidence_halt(SL, best_tau)
                rows[k] = dict(oracle=round(oc, 3), learned=round(lr_acc, 3),
                               learned_step=round(lr_step, 2), conf=round((cp == b.answer).float().mean().item(), 3),
                               conf_step=round(float(cs.float().mean()), 2))
            per_seed.append({"tau": best_tau, "rows": rows})
            ug = lambda key: round(float(np.mean([rows[k][key] for k in unseen])), 3)
            print(f"   tau={best_tau} | unseen-k: oracle={ug('oracle')} learned={ug('learned')} conf={ug('conf')}", flush=True)
        # average over seeds
        avg = {k: {m: round(float(np.mean([ps["rows"][k][m] for ps in per_seed])), 3)
                   for m in ("oracle", "learned", "learned_step", "conf", "conf_step")} for k in eval_ks}
        results[name] = {"per_seed_tau": [ps["tau"] for ps in per_seed], "avg": avg,
                         "unseen_mean": {m: round(float(np.mean([avg[k][m] for k in unseen])), 3)
                                         for m in ("oracle", "learned", "conf")}}
        print(f"  >>> {name} unseen-k means: {results[name]['unseen_mean']}", flush=True)

    os.makedirs("results/emergent", exist_ok=True)
    json.dump(results, open("results/emergent/emergent.json", "w"), indent=2)
    print("\n=== verdict (unseen k>8 mean acc) ===")
    for n, r in results.items():
        u = r["unseen_mean"]
        print(f"  {n:10s} oracle={u['oracle']}  learned-gate={u['learned']}  confidence={u['conf']}")
    print("saved results/emergent/emergent.json")


if __name__ == "__main__":
    main()
