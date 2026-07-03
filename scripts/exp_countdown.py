"""R1: DEPTH-REPRESENTATION ablation — does the count-defined halting wall dissolve when depth is
represented in an extrapolation-safe code the operator can consume?

Same computation (iterperm k-hop, S=12), same halt-sup, content-side gates; ONLY the representation of k
varies:
  token_learned    : categorical hop-token + [step,k]-reading gate  — the KNOWN wall (collapses OOD).
  token_content    : categorical hop-token, gate reads latent only  — known to fail even in-dist
                     (k never enters the content).
  unary_content    : k given as k repeated MARK tokens (input length = the count; no untrained rows at
                     unseen k — a pre-written CoT tape), gate reads latent only.
  countdown_content: k written into h_0 as a THERMOMETER code (constructed, not learned); the weight-tied
                     operator can learn to DECREMENT it (position-invariant) => "stop at k" becomes
                     "chase remaining-to-zero" = until_sink in counter space; gate reads latent only.
PREDICTION: countdown (and possibly unary) extrapolate — the wall is not "count-defined tasks can't halt"
but "depth read through a learned categorical embedding can't halt"; internalize the counter and the
count corner collapses into the content side.

Env: S=12 KTARGET=6 STEPS=4000 SEEDS=0,1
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

ARMS = {
    "token_learned":     dict(task="iterated_permutation", gate="learned", hop=True,  countdown=False, ctx=80),
    "token_content":     dict(task="iterated_permutation", gate="content", hop=False, countdown=False, ctx=80),
    "unary_content":     dict(task="iterperm_unary",       gate="content", hop=False, countdown=False, ctx=72),
    "countdown_content": dict(task="iterated_permutation", gate="content", hop=False, countdown=True,  ctx=80),
}


def main():
    S = int(os.environ.get("S", 12)); kt = int(os.environ.get("KTARGET", 6))
    steps = int(os.environ.get("STEPS", 4000)); T_max = 8; INFER = 14
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    test = list(range(1, 12)); dev = get_device(os.environ.get("DEVICE"))
    path = "results/countdown/countdown.json"
    os.makedirs("results/countdown", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {}

    for arm, a in ARMS.items():
        results.setdefault(arm, {})
        task = get_task(a["task"], n_symbols=S, k_vocab=32, cycle_type="single")
        cfg = ModelConfig(vocab_size=task.vocab_size, context_length=a["ctx"], n_embed=128, n_head=8,
                          inject="add", core_width=2)
        for seed in seeds:
            sk = str(seed)
            if sk in results[arm]:
                print(f"  skip {arm} seed{seed} (cached)", flush=True); continue
            set_seed(seed)
            m = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                               init="zero", deep_sup_weight=1.0, halt_sup_weight=0.5,
                               gate_encoding=a["gate"], gate_hop_signal=a["hop"],
                               init_countdown=a["countdown"])
            print(f"\n== {arm} seed{seed} (S={S}, train k<= {kt}) ==", flush=True)
            train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=kt, curriculum_frac=0.5,
                  eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
            m.eval()
            rows = {}
            with torch.no_grad():
                for k in test:
                    b = task.sample(384, ks=torch.full((384,), k), view="latent", seed=1100 + k).to(dev)
                    o = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=INFER)
                    ar = torch.arange(len(b), device=dev)
                    gate = (o["answer_logits"].argmax(-1) == b.answer).float().mean().item()
                    oracle = (o["step_logits"][ar, k - 1].argmax(-1) == b.answer).float().mean().item()
                    hs = float(o["halt_step"].float().mean())
                    rows[str(k)] = dict(gate=round(gate, 3), oracle=round(oracle, 3), halt_step=round(hs, 2))
                    tag = "train " if k <= kt else "UNSEEN"
                    print(f"  k={k:2d} [{tag}] gate={gate:.2f} oracle@k={oracle:.2f} halt_step={hs:4.1f}", flush=True)
            results[arm][sk] = rows
            json.dump(results, open(path, "w"), indent=2)

    print("\n=== R1 verdict: gate accuracy by depth-representation (chance = %.3f) ===" % (1.0 / S))
    def mean(arm, rule, split):
        vals = [r[rule] for s in results.get(arm, {}) for kk, r in results[arm][s].items()
                if (int(kk) <= kt) == (split == "in")]
        return round(float(np.mean(vals)), 3) if vals else None
    print(f"  {'arm':18s} {'split':7s} {'gate':>6s} {'oracle@k':>9s}")
    for arm in ARMS:
        for split, lab in (("in", "in-dist"), ("ood", "UNSEEN")):
            g, o = mean(arm, "gate", split), mean(arm, "oracle", split)
            if g is not None:
                print(f"  {arm:18s} {lab:7s} {g:6.3f} {o:9.3f}")
    print("  countdown/unary gate extrapolating while token gates fail => the wall is the REPRESENTATION")
    print("saved", path)


if __name__ == "__main__":
    main()
