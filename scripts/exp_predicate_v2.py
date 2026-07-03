"""R2-v2 DIAGNOSIS: why did the predicate-comparator gate fail OOD? Two hypotheses, one run.

H-time-embed: the gate's input (raw latent) carries step-indexed components (the injected time embedding),
  so a semantically in-distribution match is OOD *through its input* at unseen steps. Fix under test:
  step-agnostic core (use_time_embed=False) -> the latent carries ONLY content.
H-decode-strips: convergence-style rules work because they read DECODED tokens (argmax strips latent
  step-drift). reach_target's trajectory format-switches (pairs -> bare answer) at arrival, so a
  parameter-free DECODED-predicate rule exists: halt when the decoded token enters the base region.

Arms (per seed, ONE model): content_hop gate on a step-agnostic core; eval = gate acc, decoded-predicate
rule, convergence rule, oracle@L. If gate extrapolates now -> time-embed contamination confirmed; if the
decoded rule extrapolates regardless -> the predicate side of the dichotomy is confirmed via the decode
path, sharpening the law: the stop must be a position-invariant function of DEPTH-CLEAN content.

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


def decoded_predicate(SL, S):
    dec = SL.argmax(-1)
    base = dec < S
    has = base.any(1)
    first = torch.where(has, base.float().argmax(1),
                        torch.full((dec.shape[0],), dec.shape[1] - 1, device=dec.device, dtype=torch.long))
    ar = torch.arange(dec.shape[0], device=dec.device)
    return dec[ar, first]


def main():
    S = int(os.environ.get("S", 10)); kt = int(os.environ.get("KTARGET", 5))
    steps = int(os.environ.get("STEPS", 5000)); T_max = int(os.environ.get("TMAX", 10))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    te = os.environ.get("TIME_EMBED", "0") == "1"      # 1 => healthy te-core (decoded-rule test)
    INFER = 14; test = list(range(1, S))
    dev = get_device(os.environ.get("DEVICE"))
    task = get_task("reach_target", n_symbols=S, k_vocab=32)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=2 * S + 8, n_embed=128, n_head=8,
                      inject="add", core_width=2)
    path = f"results/predicate/predicate_v2_te{int(te)}.json"
    os.makedirs("results/predicate", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {}

    for seed in seeds:
        sk = str(seed)
        if sk in results:
            print(f"  skip seed{seed} (cached)", flush=True); continue
        set_seed(seed)
        m = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
                           deep_sup_weight=1.0, halt_sup_weight=0.5,
                           gate_encoding="content_hop", gate_hop_signal=True,
                           use_time_embed=te)                        # te=False: step-agnostic; te=True: healthy core
        print(f"\n== reach_target v2 (step-agnostic) S={S} train L<= {kt} seed{seed} ==", flush=True)
        train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=kt, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
        m.eval()
        rows = {}
        with torch.no_grad():
            for L in test:
                b = task.sample(384, ks=torch.full((384,), L), view="latent", seed=900 + L).to(dev)
                o = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=INFER)
                ar = torch.arange(len(b), device=dev); SL = o["step_logits"]
                gate = (o["answer_logits"].argmax(-1) == b.answer).float().mean().item()
                dp = (decoded_predicate(SL, S) == b.answer).float().mean().item()
                cp, _ = convergence_halt(SL)
                conv = (cp == b.answer).float().mean().item()
                oracle = (SL[ar, L - 1].argmax(-1) == b.answer).float().mean().item()
                rows[str(L)] = dict(gate_agnostic=round(gate, 3), decoded_pred=round(dp, 3),
                                    convergence=round(conv, 3), oracle=round(oracle, 3))
                tag = "train " if L <= kt else "UNSEEN"
                print(f"  L={L:2d} [{tag}] gate(agnostic)={gate:.2f} decoded_pred={dp:.2f} "
                      f"conv={conv:.2f} oracle@L={oracle:.2f}", flush=True)
        results[sk] = rows
        json.dump(results, open(path, "w"), indent=2)

    print("\n=== v2 verdict (chance = %.2f) ===" % (1.0 / S))
    def mean(rule, split):
        vals = [r[rule] for s in results for kk, r in results[s].items() if (int(kk) <= kt) == (split == "in")]
        return round(float(np.mean(vals)), 3) if vals else 0.0
    print(f"  {'split':7s} {'gate(agn)':>10s} {'decoded':>8s} {'converg':>8s} {'oracle':>7s}")
    for split, lab in (("in", "in-dist"), ("ood", "UNSEEN")):
        print(f"  {lab:7s} {mean('gate_agnostic',split):10.3f} {mean('decoded_pred',split):8.3f} "
              f"{mean('convergence',split):8.3f} {mean('oracle',split):7.3f}")
    print("saved", path)


if __name__ == "__main__":
    main()
