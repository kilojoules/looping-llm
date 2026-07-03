"""R2 / DICHOTOMY v2: does PREDICATE-detectable termination (marked target, NOTHING absorbs) extrapolate?

reach_target: track A chases a marked target tau (content token); answer = track B's payload at arrival;
the state passes THROUGH arrival and keeps moving (single cycle, no fixed point). So:
  convergence rule : should FAIL (nothing converges — the absorbing crutch is removed).
  content_hop gate : reads [latent, tau] with NO step index — a position-invariant content comparison
                     ("is the chase at tau?"). If THIS extrapolates to unseen L, "content-detectable"
                     generalizes from absorbing to predicate-detectable, and the halting law fuses with
                     the computation law: anything position-invariant-in-content extrapolates; anything
                     that is a learned function of a depth index does not.
  learned gate     : free to use the step embedding; measures what the gate PREFERS when both are on offer.
  oracle@L         : reads SL at the true arrival step — the operator ceiling (pair-chase is operator-reuse,
                     so this should extrapolate if the operator crystallizes).

Env: S=10 KTARGET=5 STEPS=5000 SEEDS=0,1 TMAX=10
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
from scripts.exp_halt_dichotomy import convergence_halt


def main():
    S = int(os.environ.get("S", 10)); kt = int(os.environ.get("KTARGET", 5))
    steps = int(os.environ.get("STEPS", 5000)); T_max = int(os.environ.get("TMAX", 10))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    INFER = 14; test = list(range(1, S))
    dev = get_device(os.environ.get("DEVICE"))
    task = get_task("reach_target", n_symbols=S, k_vocab=32)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=2 * S + 8, n_embed=128, n_head=8,
                      inject="add", core_width=2)
    path = "results/predicate/predicate.json"
    os.makedirs("results/predicate", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {}

    def train_gate(gate_encoding, seed, time_embed=True):
        set_seed(seed)
        m = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
                           deep_sup_weight=1.0, halt_sup_weight=0.5,
                           gate_encoding=gate_encoding, gate_hop_signal=True,   # hop_sig = tau (CONTENT)
                           use_time_embed=time_embed)
        train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=kt, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
        m.eval(); return m

    @torch.no_grad()
    def decoded_predicate(SL, S):
        """Parameter-free DECODED predicate rule: halt at the first step whose decoded token enters the
        base-symbol region (the trajectory format-switches pairs -> bare answer at arrival). Reads DECODED
        tokens, so it is invariant to any step-indexed components in the raw latent."""
        dec = SL.argmax(-1)                                    # (B, T)
        base = dec < S                                         # in the answer region?
        has = base.any(1)
        first = torch.where(has, base.float().argmax(1),
                            torch.full((dec.shape[0],), dec.shape[1] - 1, device=dec.device, dtype=torch.long))
        ar = torch.arange(dec.shape[0], device=dec.device)
        return dec[ar, first]

    for seed in seeds:
        sk = str(seed)
        if sk in results:
            print(f"  skip seed{seed} (cached)", flush=True); continue
        print(f"\n== reach_target (predicate, non-absorbing) S={S} train L<= {kt} seed{seed} ==", flush=True)
        m_learn = train_gate("learned", seed)
        m_cont = train_gate("content_hop", seed)
        rows = {}
        with torch.no_grad():
            for L in test:
                b = task.sample(384, ks=torch.full((384,), L), view="latent", seed=900 + L).to(dev)
                ol = m_learn(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=INFER)
                oc = m_cont(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=INFER)
                ar = torch.arange(len(b), device=dev)
                SL = ol["step_logits"]
                learned = (ol["answer_logits"].argmax(-1) == b.answer).float().mean().item()
                content = (oc["answer_logits"].argmax(-1) == b.answer).float().mean().item()
                cp, _ = convergence_halt(SL)
                conv = (cp == b.answer).float().mean().item()
                oracle = (SL[ar, L - 1].argmax(-1) == b.answer).float().mean().item()
                rows[str(L)] = dict(learned=round(learned, 3), content_hop=round(content, 3),
                                    convergence=round(conv, 3), oracle=round(oracle, 3))
                tag = "train " if L <= kt else "UNSEEN"
                print(f"  L={L:2d} [{tag}] learned={learned:.2f} content_hop={content:.2f} "
                      f"conv={conv:.2f} oracle@L={oracle:.2f}", flush=True)
        results[sk] = rows
        json.dump(results, open(path, "w"), indent=2)

    print("\n=== PREDICATE verdict: in-dist vs UNSEEN mean (chance = %.2f) ===" % (1.0 / S))
    def mean(rule, split):
        vals = [r[rule] for s in results for kk, r in results[s].items() if (int(kk) <= kt) == (split == "in")]
        return round(float(np.mean(vals)), 3) if vals else None
    print(f"  {'split':7s} {'learned':>8s} {'content_hop':>12s} {'converg':>8s} {'oracle@L':>9s}")
    for split, lab in (("in", "in-dist"), ("ood", "UNSEEN")):
        print(f"  {lab:7s} {mean('learned',split) or 0:8.3f} {mean('content_hop',split) or 0:12.3f} "
              f"{mean('convergence',split) or 0:8.3f} {mean('oracle',split) or 0:9.3f}")
    print("  content_hop extrapolates + convergence at chance => predicate-detectable JOINS the content side")
    print("saved", path)


if __name__ == "__main__":
    main()
