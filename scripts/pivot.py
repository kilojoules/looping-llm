"""Pivotal comparison: do looping variants climb the multi-hop wall that fixed-depth vanilla hit?

Trains the requested variants on iterated_permutation (fixed_k) with a k-curriculum and reports
per-k exact-match accuracy + compute used. For the recurrent model it additionally decodes the
answer at EVERY loop step, separating iteration ability (best/oracle step) from halting ability
(learned halt step).

Env: VARIANTS=vanilla,recurrent  STEPS=1800  KTARGET=6  S=12  TMAX=8
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params, human
from src.tasks.synthetic import get_task
from src.models.factory import build_model, view_for
from src.train.trainer import train, evaluate


def recurrent_perstep(model, task, dev, ks, n=512):
    """For recurrent: accuracy reading the answer at each loop step + the learned halt step."""
    model.eval()
    rows = {}
    with torch.no_grad():
        for k in ks:
            b = task.sample(n, ks=torch.full((n,), k), view="latent", seed=999 + k).to(dev)
            out = model(b.input_ids, readout_pos=b.readout_pos)
            SL = out["step_logits"]                       # (B, T, V)
            ar = torch.arange(n, device=dev)
            perstep = [(SL[:, s].argmax(-1) == b.answer).float().mean().item() for s in range(SL.shape[1])]
            learned = (out["answer_logits"].argmax(-1) == b.answer).float().mean().item()
            best_step = int(torch.tensor(perstep).argmax()) + 1
            oracle = perstep[min(k, SL.shape[1]) - 1] if k <= SL.shape[1] else perstep[-1]
            rows[k] = {"perstep": [round(p, 2) for p in perstep], "learned_halt_acc": round(learned, 3),
                       "best_step": best_step, "oracle_k_acc": round(oracle, 3),
                       "mean_halt_step": round(float(out["halt_step"].float().mean()), 2)}
    return rows


def main():
    variants = os.environ.get("VARIANTS", "vanilla,recurrent").split(",")
    steps = int(os.environ.get("STEPS", 1800))
    k_target = int(os.environ.get("KTARGET", 6))
    S = int(os.environ.get("S", 12))
    T_max = int(os.environ.get("TMAX", 8))
    dev = get_device()
    eval_ks = (1, 2, 3, 4, 5, 6, 8)

    cw = int(os.environ.get("CW", 2))
    inject = os.environ.get("INJECT", "add")
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8,
                      n_blocks=6, inject=inject, core_width=cw)

    deepsup = float(os.environ.get("DEEPSUP", "0.0"))
    haltsup = float(os.environ.get("HALTSUP", "0.0"))
    kw = {"recurrent": dict(T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                            deep_sup_weight=deepsup, halt_sup_weight=haltsup, init="zero"),
          "deq": dict(solver="anderson", max_iter=20, tol=1e-3, grad_steps=1),
          "vanilla": dict(), "refine": dict(R=T_max)}
    results = {}
    for name in variants:
        set_seed(0)
        model = build_model(name, cfg, task=task, **kw.get(name, {}))
        p = count_params(model)
        print(f"\n===== {name}  params={human(p)} ({p}) view={view_for(name)} =====", flush=True)
        t0 = time.time()
        hist, model = train(model, task, view=view_for(name), steps=steps, bs=256, lr=1e-3,
                            k_target=k_target, curriculum_frac=0.5, eval_every=max(300, steps // 5),
                            eval_ks=eval_ks, device=dev, seed=0)
        final = evaluate(model, task, dev, eval_ks, view=view_for(name))
        rec = {"params": p, "final_acc": {k: final[k]["acc"] for k in eval_ks},
               "final_steps": {k: final[k]["steps"] for k in eval_ks},
               "train_time_s": round(time.time() - t0)}
        if name == "recurrent":
            rec["perstep"] = recurrent_perstep(model, task, dev, eval_ks)
        results[name] = rec
        print(f"  FINAL {name}: acc={rec['final_acc']}")
        if name == "recurrent":
            for k in eval_ks:
                ps = rec["perstep"][k]
                print(f"    k={k}: learned={ps['learned_halt_acc']} oracle@k={ps['oracle_k_acc']} "
                      f"best_step={ps['best_step']} mean_halt={ps['mean_halt_step']} perstep={ps['perstep']}")

    os.makedirs("results", exist_ok=True)
    with open("results/pivot.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved results/pivot.json")


if __name__ == "__main__":
    main()
