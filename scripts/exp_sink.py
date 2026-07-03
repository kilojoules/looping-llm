"""until_sink: does an OPERATOR-PRODUCED convergence-halt generalize where a learned gate fails?

The fix our diagnosis pointed to: stop when the decoded state stops changing (consecutive-step
agreement) — a content/convergence rule that's extrapolation-safe by construction, NOT a learned
function of difficulty. until_sink is its natural home: chase a chain to its absorbing sink; the path
length (difficulty) is NOT given, and the right stop is "you've arrived = the state converged."

Train recurrent (deep-sup + halt-sup) on path length L<=Ltrain. Test L=1..S-1 with three halt rules:
  learned      : the trained gate (no difficulty signal) — should fail on unseen L
  convergence  : halt at first step where argmax(s_t)==argmax(s_{t-1}) — should GENERALIZE
  oracle       : read at the last (converged) step — ceiling

Env: STEPS=3000 S=12 KTARGET=5 TMAX=8 SEEDS=0,1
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
def convergence_halt(step_logits):
    """Halt at the first step t>=2 whose decoded state equals the previous step's (state converged)."""
    dec = step_logits.argmax(-1)                                  # (B, T)
    B, T = dec.shape
    same = dec[:, 1:] == dec[:, :-1]                              # (B, T-1): step t (>=2) vs t-1
    has = same.any(1)
    first = torch.where(has, same.float().argmax(1) + 1, torch.full((B,), T - 1, device=dec.device, dtype=torch.long))
    ar = torch.arange(B, device=dec.device)
    return dec[ar, first], (first + 1)                            # (pred at convergence, halt_step)


def main():
    steps = int(os.environ.get("STEPS", 3000)); S = int(os.environ.get("S", 12))
    kt = int(os.environ.get("KTARGET", 5)); T_max = int(os.environ.get("TMAX", 8))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    infer = S + 2
    dev = get_device(); eval_ks = list(range(1, S)); unseen = [k for k in eval_ks if k > kt]
    task = get_task("until_sink", n_symbols=S, k_vocab=32)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=2 * S + 8, n_embed=128, n_head=8,
                      inject="add", core_width=2)

    per_seed = []
    for seed in seeds:
        set_seed(seed)
        m = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01,
                           init="zero", deep_sup_weight=1.0, halt_sup_weight=0.5, gate_hop_signal=False)
        print(f"\n== until_sink seed{seed} (train L<={kt}) ==", flush=True)
        train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=kt, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
        m.eval()
        rows = {}
        with torch.no_grad():
            for L in eval_ks:
                b = task.sample(512, ks=torch.full((512,), L), view="latent", seed=700 + L).to(dev)
                out = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=infer)
                SL = out["step_logits"]; ar = torch.arange(len(b), device=dev)
                learned = (out["answer_logits"].argmax(-1) == b.answer).float().mean().item()
                cp, cs = convergence_halt(SL)
                conv = (cp == b.answer).float().mean().item()
                oracle = (SL[:, -1].argmax(-1) == b.answer).float().mean().item()
                rows[L] = dict(learned=round(learned, 3), convergence=round(conv, 3), oracle=round(oracle, 3),
                               conv_step=round(float(cs.float().mean()), 2))
                tag = "train" if L <= kt else "UNSEEN"
                print(f"  L={L:2d} [{tag}] learned={rows[L]['learned']:.2f} convergence={rows[L]['convergence']:.2f}"
                      f" oracle={rows[L]['oracle']:.2f} (conv_step={rows[L]['conv_step']:.1f})", flush=True)
        per_seed.append(rows)

    avg = {L: {m_: round(float(np.mean([ps[L][m_] for ps in per_seed])), 3)
               for m_ in ("learned", "convergence", "oracle")} for L in eval_ks}
    os.makedirs("results/sink", exist_ok=True)
    json.dump({"avg": avg, "per_seed": per_seed}, open("results/sink/sink.json", "w"), indent=2)
    um = lambda r: round(float(np.mean([avg[L][r] for L in unseen])), 3)
    print(f"\n=== UNSEEN-L (L>{kt}) mean accuracy ===")
    print(f"  learned-gate={um('learned')}  convergence-halt={um('convergence')}  oracle={um('oracle')}")
    print(f"  VERDICT: {'convergence-halt GENERALIZES where learned gate fails' if um('convergence') - um('learned') > 0.3 else 'no clear advantage'}")
    print("saved results/sink/sink.json")


if __name__ == "__main__":
    main()
