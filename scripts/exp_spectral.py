"""Q1: SPECTRAL RADIUS of the learned operator AT THE ANSWER STATE — the dichotomy as a measured
dynamical quantity.

The halt-mechanism frame showed count-defined leaves a knife-edge answer ([1.0, 0, 0, ...]) and
content-detectable a slow-decay attractor ([1.0, .96, .74, ...]). The dynamical-systems formalization:
linearize one application of the learned core at the answer latent h* (readout position, other positions
held at their trajectory values) and compute the spectral radius rho = max |eig(J)|.
  PREDICTION: content-detectable (until_sink, absorb_True) -> rho < 1 at the answer (local attractor);
              count-defined (iperm, absorb_False) -> rho >= ~1 (pass-through / knife-edge).
  CONTROL: rho at a MID-CHASE state should be non-contractive for BOTH (the state must keep moving),
           so the dichotomy shows up specifically AT the answer.
If rho separates the task types and tracks the known convergence-halt OOD accuracies, the dichotomy
becomes a measured law — and rho a training-time diagnostic for "is this loop self-terminable?".

Env: SEEDS=0 STEPS_SINK=3000 STEPS_ITER=4000 STEPS_ABS=4000 NEX=12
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

# task zoo: (task ctor kwargs, ctx, k_target, steps-env, default steps, gate hop, kind, known conv-halt OOD)
ZOO = {
    "sink":         dict(task="until_sink", kw=dict(n_symbols=12, k_vocab=32), ctx=32, kt=5,
                         env="STEPS_SINK", steps=3000, hop=False, kind="content", conv_ood=0.848),
    "absorb_True":  dict(task="iterperm_absorb", kw=dict(n_symbols=12, k_vocab=32, absorbing=True), ctx=32,
                         kt=6, env="STEPS_ABS", steps=4000, hop=True, kind="content", conv_ood=0.944),
    "absorb_False": dict(task="iterperm_absorb", kw=dict(n_symbols=12, k_vocab=32, absorbing=False), ctx=32,
                         kt=6, env="STEPS_ABS", steps=4000, hop=True, kind="count", conv_ood=0.086),
    "iperm":        dict(task="iterated_permutation", kw=dict(n_symbols=12, k_vocab=32, cycle_type="single"),
                         ctx=80, kt=6, env="STEPS_ITER", steps=4000, hop=True, kind="count", conv_ood=0.075),
}
T_MAX = 8


def collect_states(m, b, n_steps):
    """Replicate the RecurrentDepth loop, returning per-step latents and injected inputs."""
    x = m.embed(b.input_ids)
    h = m._init_state(x)
    hs, xins = [], []
    for t in range(1, n_steps + 1):
        te = m.time_embed.weight[min(t - 1, m.time_embed.num_embeddings - 1)]
        xin = x + te.view(1, 1, -1) if m.use_time_embed else x
        h = m.core(h, xin)
        hs.append(h.detach()); xins.append(xin.detach())
    return hs, xins


def local_rho(m, hs, xins, step, rp, i):
    """Spectral radius of d h_{step+1}[rp] / d h_step[rp] for example i (1-indexed step)."""
    h_k = hs[step - 1][i:i + 1].clone()
    xin_next = xins[step][i:i + 1].clone()          # injected input for the NEXT application

    def f(v):
        hh = h_k.clone()
        hh[0, rp] = v
        return m.core(hh, xin_next)[0, rp]

    J = torch.autograd.functional.jacobian(f, h_k[0, rp].clone(), vectorize=True)   # (D, D)
    return float(torch.linalg.eigvals(J).abs().max())


def main():
    seeds = [int(s) for s in os.environ.get("SEEDS", "0").split(",")]
    nex = int(os.environ.get("NEX", 12))
    dev = get_device(os.environ.get("DEVICE"))
    path = "results/spectral/spectral.json"
    os.makedirs("results/spectral", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {}

    for name, tc in ZOO.items():
        for seed in seeds:
            key = f"{name}_s{seed}"
            if key in results:
                print(f"  skip {key} (cached)", flush=True); continue
            set_seed(seed)
            task = get_task(tc["task"], **tc["kw"])
            cfg = ModelConfig(vocab_size=task.vocab_size, context_length=tc["ctx"], n_embed=128, n_head=8,
                              inject="add", core_width=2)
            m = RecurrentDepth(cfg, T_max=T_MAX, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                               init="zero", deep_sup_weight=1.0, halt_sup_weight=0.5, gate_hop_signal=tc["hop"])
            steps = int(os.environ.get(tc["env"], tc["steps"]))
            print(f"\n== {name} ({tc['kind']}) seed{seed}: train {steps} steps ==", flush=True)
            train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=tc["kt"], curriculum_frac=0.5,
                  eval_every=steps, eval_ks=(1, tc["kt"]), device=dev, seed=seed, log=lambda s: None)
            m.eval(); m = m.cpu()                                     # Jacobians on CPU
            k = tc["kt"]                                              # measure at the deepest trained depth
            b = task.sample(nex, ks=torch.full((nex,), k), view="latent", seed=4242)
            with torch.no_grad():
                hs, xins = collect_states(m, b, k + 2)
                # sanity: operator crystallized? decoded answer at step k
                logits_k = m.readout(hs[k - 1][torch.arange(nex), b.readout_pos])
                acc_k = float((logits_k.argmax(-1) == b.answer).float().mean())
            rho_ans, rho_mid = [], []
            for i in range(nex):
                rp = int(b.readout_pos[i])
                rho_ans.append(local_rho(m, hs, xins, k, rp, i))          # AT the answer state
                rho_mid.append(local_rho(m, hs, xins, max(1, k // 2), rp, i))   # mid-chase control
            rec = dict(kind=tc["kind"], conv_ood=tc["conv_ood"], acc_at_k=round(acc_k, 3),
                       rho_answer_mean=round(float(np.mean(rho_ans)), 3),
                       rho_answer_med=round(float(np.median(rho_ans)), 3),
                       rho_mid_mean=round(float(np.mean(rho_mid)), 3))
            results[key] = rec
            json.dump(results, open(path, "w"), indent=2)
            print(f"  acc@k={rec['acc_at_k']}  rho(answer)={rec['rho_answer_mean']} (med {rec['rho_answer_med']})"
                  f"  rho(mid-chase)={rec['rho_mid_mean']}  [known conv-halt OOD={rec['conv_ood']}]", flush=True)

    print("\n=== SPECTRAL LAW: rho at the answer state vs convergence-halt OOD accuracy ===")
    print(f"  {'model':16s} {'kind':8s} {'rho(ans)':>9s} {'rho(mid)':>9s} {'conv OOD':>9s} {'acc@k':>6s}")
    for key, r in results.items():
        print(f"  {key:16s} {r['kind']:8s} {r['rho_answer_mean']:9.3f} {r['rho_mid_mean']:9.3f} "
              f"{r['conv_ood']:9.3f} {r['acc_at_k']:6.2f}")
    print("  prediction: content rho(ans) < 1 <= count rho(ans); rho(mid) non-contractive for both")
    print("saved", path)


if __name__ == "__main__":
    main()
