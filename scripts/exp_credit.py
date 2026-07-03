"""Q4 — credit assignment through the loop.

Same recurrent model (deep-sup + halt-sup), vary the backprop horizon through the loop:
full BPTT vs truncated (gradients only through the last `grad_horizon` core applications).
Reports per-k accuracy, mean gradient norm, and wall-clock — does short-horizon credit
assignment still learn the deep computation, and how much cheaper is it?

Env: STEPS=1600 S=12 TMAX=8 CW=2 KTARGET=6
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.loops.recurrent import RecurrentDepth
from src.train.trainer import k_curriculum, cosine_warmup, evaluate
from src.probes import latent_probe


def train_measure(model, task, dev, steps, k_target, bs=256, lr=1e-3, seed=0):
    set_seed(seed); model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_warmup(s, steps, 100))
    gnorms = []
    t0 = time.time()
    for step in range(steps + 1):
        kcur = k_curriculum(step, steps, k_target, 0.5)
        b = task.sample(bs, k_min=1, k_max=kcur, view="latent").to(dev)
        out = model(b.input_ids, targets=b.targets, readout_pos=b.readout_pos,
                    trajectory=b.trajectory, difficulty=b.difficulty)
        opt.zero_grad(); out["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step > steps * 0.3:
            gnorms.append(float(gn))
    return time.time() - t0, sum(gnorms) / max(len(gnorms), 1)


def main():
    steps = int(os.environ.get("STEPS", 1600))
    S = int(os.environ.get("S", 8)); T_max = int(os.environ.get("TMAX", 8))
    cw = int(os.environ.get("CW", 2)); k_target = int(os.environ.get("KTARGET", 6))
    dev = get_device()
    gen_ks = (1, 2, 3, 4, 5, 6, 8, 10)
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8,
                      inject="add", core_width=cw)

    results = {}
    for gh in [None, 4, 2, 1]:
        name = f"horizon={gh}"
        model = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                               deep_sup_weight=1.0, halt_sup_weight=0.5, grad_horizon=gh, init="zero")
        print(f"\n== {name}  params={count_params(model)/1e3:.0f}K ==", flush=True)
        wall, gnorm = train_measure(model, task, dev, steps, k_target)
        final = evaluate(model, task, dev, gen_ks, view="latent", n=1024, n_steps_override=16)
        ps = latent_probe.perstep_accuracy(model, task, dev, gen_ks, n_steps_override=16)
        results[name] = {"acc": {k: final[k]["acc"] for k in gen_ks},
                         "oracle_k": {k: ps[k]["oracle_k_acc"] for k in gen_ks},
                         "wall_s": round(wall), "grad_norm": round(gnorm, 3)}
        print(f"   acc={results[name]['acc']} oracle={results[name]['oracle_k']} "
              f"wall={results[name]['wall_s']}s gnorm={results[name]['grad_norm']}", flush=True)

    os.makedirs("results/credit", exist_ok=True)
    with open("results/credit/credit.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved results/credit/credit.json")


if __name__ == "__main__":
    main()
