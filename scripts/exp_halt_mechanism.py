"""HALT-MECHANISM PROBE (T5 + T6 + T7): one trained model per task -> many clues about WHY content-halt
extrapolates and count-halt doesn't.

For iperm (count-defined) and until_sink (content-detectable), train once (deep-sup + halt-sup) then, from
ONE extended forward pass, extract:
  T6  fixed-point stability: oracle@(true_k + m) for m=0..M -- does the answer state STAY put past the
      trained horizon (a true fixed point, content-detectable) or DRIFT to chance (finite-horizon
      approximation, count-defined)? This is the unification of overthink-dynamics with the dichotomy.
  T5  halt-statistic bake-off: as HALT RULES, compare convergence (decoded repeat) / latent residual
      ||h_t-h_{t-1}|| / logit-KL(t,t-1) / max-confidence / entropy -- which one, used to pick the stop
      step, gives accuracy that EXTRAPOLATES to unseen depth on the content task? Does confidence (dead
      under deep-sup per D11) revive on content-detectable termination?
  T7  is the answer AT the convergence point: accuracy read at the convergence step vs at true-k oracle.

Env: STEPS_ITER=4000 STEPS_SINK=3000 S=12 SEED=0
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.loops.recurrent import RecurrentDepth
from src.train.trainer import train


def halt_steps(SL, latents):
    """Return dict rule -> (B,) halt-step index (0-based) under each content statistic."""
    B, T, V = SL.shape
    dec = SL.argmax(-1)                                              # (B,T)
    P = F.softmax(SL, dim=-1)
    conf = P.max(-1).values                                         # (B,T)
    ent = -(P * (P + 1e-9).log()).sum(-1)                           # (B,T)
    resid = (latents[:, 1:] - latents[:, :-1]).norm(dim=-1)         # (B,T-1)  step t vs t-1
    kld = (P[:, 1:] * ((P[:, 1:] + 1e-9).log() - (P[:, :-1] + 1e-9).log())).sum(-1)  # (B,T-1)
    dev = SL.device

    def first_true(mask, default_last=True):                       # (B,Tx) -> (B,) first True col
        Tx = mask.shape[1]
        has = mask.any(1)
        idx = torch.where(has, mask.float().argmax(1),
                          torch.full((mask.shape[0],), Tx - 1, device=dev, dtype=torch.long))
        return idx

    same = dec[:, 1:] == dec[:, :-1]                               # convergence: decoded repeats
    conv = first_true(same) + 1                                   # +1: index into full T (the repeat step)
    r1 = resid[:, :1].clamp(min=1e-6)
    res_halt = first_true(resid < 0.1 * r1) + 1                   # residual dropped to 10% of first step
    kl_halt = first_true(kld < 0.02) + 1                          # logits stabilized
    conf_halt = first_true(conf > 0.9)                            # confidence threshold
    ent_halt = first_true(ent < 0.2)                             # entropy threshold
    return {"convergence": conv, "residual": res_halt, "logitKL": kl_halt,
            "confidence": conf_halt, "entropy": ent_halt}


def main():
    S = int(os.environ.get("S", 12)); seed = int(os.environ.get("SEED", 0))
    dev = get_device(os.environ.get("DEVICE"))
    M = 10                                                        # extra steps past true k for stability
    TASKS = {
        "iperm_count":  dict(task="iterated_permutation", kw=dict(n_symbols=S, k_vocab=32, cycle_type="single"),
                             ctx=80, kt=6, steps=int(os.environ.get("STEPS_ITER", 4000)), hop=True,
                             test=list(range(1, 11)), kind="count-defined"),
        "sink_content": dict(task="until_sink", kw=dict(n_symbols=S, k_vocab=32),
                             ctx=2 * S + 8, kt=5, steps=int(os.environ.get("STEPS_SINK", 3000)), hop=False,
                             test=list(range(1, S)), kind="content-detectable"),
    }
    T_max = 8; INFER = 22
    out_all = {}
    for name, tc in TASKS.items():
        set_seed(seed)
        task = get_task(tc["task"], **tc["kw"])
        cfg = ModelConfig(vocab_size=task.vocab_size, context_length=tc["ctx"], n_embed=128, n_head=8,
                          inject="add", core_width=2)
        m = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
                           deep_sup_weight=1.0, halt_sup_weight=0.5, gate_hop_signal=tc["hop"])
        print(f"\n== {name} ({tc['kind']}) train<= {tc['kt']} ==", flush=True)
        train(m, task, view="latent", steps=tc["steps"], bs=256, lr=1e-3, k_target=tc["kt"], curriculum_frac=0.5,
              eval_every=tc["steps"], eval_ks=(1, tc["kt"]), device=dev, seed=seed, log=lambda s: None)
        m.eval()
        rule_acc = {r: {"in": [], "ood": []} for r in ("convergence", "residual", "logitKL", "confidence", "entropy")}
        oracle_acc = {"in": [], "ood": []}
        stability = {}                                            # T6: oracle@(k+m)
        with torch.no_grad():
            for k in tc["test"]:
                b = task.sample(384, ks=torch.full((384,), k), view="latent", seed=500 + k).to(dev)
                o = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=INFER)
                SL = o["step_logits"]; lat = o["step_latents"]; ar = torch.arange(len(b), device=dev)
                split = "in" if k <= tc["kt"] else "ood"
                # T6 stability: accuracy reading at step (k-1+m), m=0..M  (drift vs stable fixed point)
                stab = []
                for mm in range(0, M + 1):
                    st = min(k - 1 + mm, INFER - 1)
                    stab.append(round((SL[ar, st].argmax(-1) == b.answer).float().mean().item(), 3))
                stability[k] = stab
                oracle_acc[split].append((SL[ar, min(k - 1, INFER - 1)].argmax(-1) == b.answer).float().mean().item())
                # T5/T7: each halt rule's accuracy (read at the rule's chosen step)
                hs = halt_steps(SL, lat)
                for r, step in hs.items():
                    pred = SL[ar, step.clamp(max=INFER - 1)].argmax(-1)
                    rule_acc[r][split].append((pred == b.answer).float().mean().item())
        summ = {"kind": tc["kind"], "kt": tc["kt"],
                "oracle": {s: round(float(np.mean(v)), 3) for s, v in oracle_acc.items() if v},
                "rules": {r: {s: round(float(np.mean(v)), 3) for s, v in d.items() if v} for r, d in rule_acc.items()},
                "stability_at_k": {str(k): stability[k] for k in stability}}
        out_all[name] = summ
        print(f"  oracle@truek  in={summ['oracle'].get('in')} ood={summ['oracle'].get('ood')}", flush=True)
        for r in rule_acc:
            print(f"  halt[{r:11s}] in={summ['rules'][r].get('in')} ood={summ['rules'][r].get('ood')}", flush=True)
        # T6: stability of the answer state past trained horizon, at the deepest in-band k and an unseen k
        kin = tc["kt"]; kood = min(tc["kt"] + 3, tc["test"][-1])
        print(f"  T6 stability oracle@(k+m) m=0..{M}: in-band k={kin}: {stability.get(kin)}", flush=True)
        print(f"                                       unseen k={kood}: {stability.get(kood)}", flush=True)

    os.makedirs("results/halt_mechanism", exist_ok=True)
    json.dump(out_all, open("results/halt_mechanism/halt_mechanism.json", "w"), indent=2)
    print("\n=== T5 verdict: which halt statistic EXTRAPOLATES (ood) by task type ===")
    for name, s in out_all.items():
        best = max(s["rules"], key=lambda r: s["rules"][r].get("ood", 0))
        print(f"  {name:14s} ({s['kind']}): best-ood-rule={best} ({s['rules'][best].get('ood')})  "
              f"all-ood={ {r: s['rules'][r].get('ood') for r in s['rules']} }")
    print("saved results/halt_mechanism/halt_mechanism.json")


if __name__ == "__main__":
    main()
