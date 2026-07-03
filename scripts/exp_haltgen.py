"""Halt-signal generalization test (the experiment the idea-critic and brainstormer both flagged).

Hypothesis: the recurrent model's halting fails to generalize to unseen k NOT because control is
hard, but because the learned gate conditions on CATEGORICAL features (timestep + hop-token
embeddings) that are out-of-distribution at unseen k. A stop rule conditioned on EXTRAPOLATION-SAFE
features — the model's own answer-confidence — should generalize, because Q5 showed the answer is
undecodable until t≈k (so max-softmax confidence is a free "am I done?" signal).

Train ONE recurrent model (deep-sup + halt-sup) at S=16 (period 16 > max test k=15, no periodicity
confound), train k≤8. Then compare three INFERENCE stop rules on the same frozen model, k=1..15:
  - oracle@k         : read at the true step k (computation ceiling)
  - learned gate     : the trained halt gate (categorical features)
  - confidence@τ     : halt at first step where max-softmax >= τ (τ tuned on trained k; k-free)

Env: STEPS=3000 S=16 KTARGET=8 TMAX=8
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


@torch.no_grad()
def confidence_halt(step_logits, tau):
    """First step whose max-softmax >= tau (else last). Returns (pred_token, halt_step[1-indexed])."""
    conf = step_logits.softmax(-1).max(-1).values            # (B, T)
    crossed = conf >= tau
    has = crossed.any(1)
    first = torch.where(has, crossed.float().argmax(1), torch.full_like(has, conf.shape[1] - 1, dtype=torch.long))
    B = step_logits.shape[0]
    ar = torch.arange(B, device=step_logits.device)
    pred = step_logits[ar, first].argmax(-1)
    return pred, (first + 1)


def main():
    steps = int(os.environ.get("STEPS", 3000))
    S = int(os.environ.get("S", 16)); k_target = int(os.environ.get("KTARGET", 8))
    T_max = int(os.environ.get("TMAX", 8)); cw = int(os.environ.get("CW", 2))
    infer_loops = 20
    dev = get_device()
    eval_ks = list(range(1, 16)); trained = list(range(1, k_target + 1))
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=96, n_embed=128, n_head=8,
                      inject="add", core_width=cw)

    set_seed(0)
    model = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                           deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero")
    print(f"training recurrent S={S} k<= {k_target} ({steps} steps)...", flush=True)
    train(model, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=k_target,
          curriculum_frac=0.5, eval_every=steps, eval_ks=(1, k_target), device=dev, seed=0, log=lambda s: None)

    # tune confidence threshold on trained k
    model.eval()
    taus = [0.5, 0.7, 0.9, 0.95, 0.99]

    @torch.no_grad()
    def collect(k, n=512):
        b = task.sample(n, ks=torch.full((n,), k), view="latent", seed=4321 + k).to(dev)
        out = model(b.input_ids, readout_pos=b.readout_pos, n_steps_override=infer_loops)
        return b, out

    # pick tau maximizing mean trained-k accuracy
    best_tau, best_acc = taus[0], -1
    for tau in taus:
        accs = []
        for k in trained:
            b, out = collect(k)
            pred, _ = confidence_halt(out["step_logits"], tau)
            accs.append((pred == b.answer).float().mean().item())
        m = float(np.mean(accs))
        if m > best_acc:
            best_acc, best_tau = m, tau
    print(f"chosen confidence tau={best_tau} (trained-k acc {best_acc:.3f})", flush=True)

    rows = {}
    for k in eval_ks:
        b, out = collect(k, n=1024)
        SL = out["step_logits"]; ar = torch.arange(len(b), device=dev)
        oracle = (SL[:, min(k, infer_loops) - 1].argmax(-1) == b.answer).float().mean().item()
        learned = (out["answer_logits"].argmax(-1) == b.answer).float().mean().item()
        learned_step = float(out["halt_step"].float().mean())
        cpred, cstep = confidence_halt(SL, best_tau)
        conf = (cpred == b.answer).float().mean().item()
        rows[k] = {"oracle": round(oracle, 3), "learned": round(learned, 3),
                   "learned_step": round(learned_step, 2), "conf": round(conf, 3),
                   "conf_step": round(float(cstep.float().mean()), 2)}
        tag = "train" if k <= k_target else "TEST"
        print(f"  k={k:2d} [{tag}] oracle={rows[k]['oracle']:.2f}  learned={rows[k]['learned']:.2f}"
              f"(step{rows[k]['learned_step']:.1f})  conf={rows[k]['conf']:.2f}(step{rows[k]['conf_step']:.1f})", flush=True)

    os.makedirs("results/haltgen", exist_ok=True)
    json.dump({"tau": best_tau, "rows": rows}, open("results/haltgen/haltgen.json", "w"), indent=2)
    # generalization summary: mean acc on unseen k
    unseen = [k for k in eval_ks if k > k_target]
    for key in ("oracle", "learned", "conf"):
        m = float(np.mean([rows[k][key] for k in unseen]))
        print(f"  unseen-k mean {key}: {m:.3f}")
    print("saved results/haltgen/haltgen.json")


if __name__ == "__main__":
    main()
