"""T3 CAUSAL TEST: toggle ONLY whether the target absorbs, on one task family — does the halt flip?

iterperm_absorb with absorbing in {False, True}: same k-hop chase, same answer, same hop-token k given,
same deep-sup chain; the ONLY difference is whether the target self-loops (content-detectable) or the
state keeps moving (count-defined). The decisive signal is the PARAMETER-FREE convergence rule applied to
BOTH conditions (same rule, toggle absorption):
  PREDICTION  absorbing=True  -> convergence (and a content-only gate) EXTRAPOLATE to unseen k (the
              answer state is an absorbing fixed point the operator's own output reveals).
              absorbing=False -> convergence is at chance, content gate fails (no terminal state); the
              categorical learned gate collapses OOD in BOTH (k-token OOD at unseen k).
If the SAME rule flips with the absorption toggle alone, the dichotomy is content-detectability PER SE,
not the task or the halt's parameterization.

Env: SEEDS=0,1 STEPS=4000 S=12 KTARGET=6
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
from scripts.exp_halt_dichotomy import convergence_halt   # reuse the param-free content rule


def train_model(absorbing, gate_encoding, S, kt, steps, T_max, seed, dev):
    set_seed(seed)
    task = get_task("iterperm_absorb", n_symbols=S, k_vocab=32, absorbing=absorbing)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=2 * S + 8, n_embed=128, n_head=8,
                      inject="add", core_width=2)
    hop = True if gate_encoding == "learned" else False        # k is given in BOTH conditions
    m = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
                       deep_sup_weight=1.0, halt_sup_weight=0.5, gate_encoding=gate_encoding, gate_hop_signal=hop)
    train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=kt, curriculum_frac=0.5,
          eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
    m.eval()
    return m, task


@torch.no_grad()
def eval_rule(m, task, k, dev, INFER):
    b = task.sample(384, ks=torch.full((384,), k), view="latent", seed=600 + k).to(dev)
    o = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=INFER)
    SL = o["step_logits"]; ar = torch.arange(len(b), device=dev)
    gate = (o["answer_logits"].argmax(-1) == b.answer).float().mean().item()
    cp, _ = convergence_halt(SL); conv = (cp == b.answer).float().mean().item()
    return round(gate, 3), round(conv, 3)


def main():
    S = int(os.environ.get("S", 12)); kt = int(os.environ.get("KTARGET", 6))
    steps = int(os.environ.get("STEPS", 4000)); T_max = 8; INFER = 16
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    test = list(range(1, 12)); dev = get_device(os.environ.get("DEVICE"))
    path = "results/absorb_toggle/absorb_toggle.json"
    os.makedirs("results/absorb_toggle", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {}

    for absorbing in (False, True):
        cond = "absorb_True" if absorbing else "absorb_False"
        results.setdefault(cond, {})
        for seed in seeds:
            sk = str(seed)
            if sk in results[cond]:
                print(f"  skip {cond} seed{seed} (cached)", flush=True); continue
            kind = "content-detectable" if absorbing else "count-defined"
            print(f"\n== {cond} ({kind}) seed{seed} train<= {kt} ==", flush=True)
            m_l, task = train_model(absorbing, "learned", S, kt, steps, T_max, seed, dev)
            m_c, _ = train_model(absorbing, "content", S, kt, steps, T_max, seed, dev)
            rows = {}
            for k in test:
                gl, conv = eval_rule(m_l, task, k, dev, INFER)     # learned gate + convergence (shared core)
                gc, _ = eval_rule(m_c, task, k, dev, INFER)        # content gate
                rows[str(k)] = dict(learned=gl, content=gc, convergence=conv)
                tag = "train " if k <= kt else "UNSEEN"
                print(f"  k={k:2d} [{tag}] learned={gl:.2f} content={gc:.2f} convergence={conv:.2f}", flush=True)
            results[cond][sk] = rows
            json.dump(results, open(path, "w"), indent=2)

    print("\n=== T3 ABSORB-TOGGLE: in-dist vs OOD mean (the SAME rules, only absorption toggled) ===")
    print(f"  {'condition':22s} {'split':7s} {'learned':>8s} {'content':>8s} {'converg':>8s}")
    for cond in ("absorb_False", "absorb_True"):
        if not results.get(cond):
            continue
        ps = results[cond]
        def mean(rule, split):
            vals = [r[rule] for s in ps for kk, r in ps[s].items() if (int(kk) <= kt) == (split == "in")]
            return round(float(np.mean(vals)), 3) if vals else 0.0
        kind = "content-detect" if cond == "absorb_True" else "count-defined"
        for split, lab in (("in", "in-dist"), ("ood", "UNSEEN")):
            print(f"  {cond+' ('+kind+')':22s} {lab:7s} {mean('learned',split):8.3f} "
                  f"{mean('content',split):8.3f} {mean('convergence',split):8.3f}  ({len(ps)} seeds)")
    print("saved", path)


if __name__ == "__main__":
    main()
