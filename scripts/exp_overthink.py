"""Overthinking dynamics — is post-convergence drift a stable fixed point, a learned limit cycle, or drift?

Maze/sink showed reading past convergence corrupts the answer. For iterated_permutation the TRUE operator
pi is a single S-cycle (period S), so a faithful operator should keep ROTATING forever (a clean limit
cycle), making over-iteration recoverable (read at t == k mod S) rather than catastrophic. We test this
with a STEP-AGNOSTIC core (drop the time embedding) so over-iteration is pure operator-reuse, not a
time-embedding artifact, and ask: does the learned operator's iterate stay ON pi (acc_vs_step flat at 1),
re-peak at the TRUE period S (oracle@(k+mS)==s_k), a DIFFERENT period S', or drift to noise?

Env: STEPS=3000 S=8 KTARGET=6 SEED=0 KPROBE=4 BS=256
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.models.factory import build_model
from src.train.trainer import train


def main():
    steps = int(os.environ.get("STEPS", 3000)); S = int(os.environ.get("S", 8))
    kt = int(os.environ.get("KTARGET", 6)); seed = int(os.environ.get("SEED", 0))
    kp = int(os.environ.get("KPROBE", 4)); bs = int(os.environ.get("BS", 256))
    dev = get_device(os.environ.get("DEVICE"))
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)

    def decode_pi(inp):
        return inp[:, 2:2 + 2 * S:2]

    def apply_pi(pi, c, m):
        cur = c.clone()
        for _ in range(int(m)):
            cur = pi.gather(1, cur[:, None]).squeeze(1)
        return cur

    results = {"meta": {"S": S, "k_target": kt, "k_probe": kp, "seed": seed}}
    for tag, use_te in (("standard(time-embed)", True), ("step-agnostic", False)):
        set_seed(seed)
        m = build_model("recurrent", cfg, task=task, T_max=8, halt="pondernet", lambda_p=0.2,
                        ponder_weight=0.01, deep_sup_weight=1.0, halt_sup_weight=0.0,
                        init="zero", use_time_embed=use_te)
        train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=kt, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
        m.eval()
        T = 3 * S + kp                                  # iterate well past one period
        n = 1024
        b = task.sample(n, ks=torch.full((n,), kp), view="latent", seed=4242).to(dev)
        pi = decode_pi(b.input_ids); start = b.trajectory[:, 0]
        with torch.no_grad():
            SL = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=T)["step_logits"]
        am = SL.argmax(-1)                               # (n, T) per-step predicted symbol
        s_k = b.answer
        # acc_vs_step: does the model's iterate stay ON pi (argmax_t == pi^t(start))?
        acc_vs_step = []
        for t in range(1, T + 1):
            tgt = apply_pi(pi, start, t)
            acc_vs_step.append(round((am[:, t - 1] == tgt).float().mean().item(), 3))
        # recover@(k+mS): reading m full periods late should re-peak at s_k if the operator learned period S
        recover = {}
        for mm in range(0, 3):
            tt = kp + mm * S
            if tt <= T:
                recover[f"k+{mm}S(t={tt})"] = round((am[:, tt - 1] == s_k).float().mean().item(), 3)
        # measured dominant period: lag>=1 maximizing P(argmax_t == argmax_{t+lag}) over the tail
        tail = am[:, kp:]                                # from the answer step onward
        Lt = tail.shape[1]
        best_lag, best_corr = 0, -1.0
        for lag in range(1, min(2 * S + 1, Lt)):
            corr = (tail[:, :Lt - lag] == tail[:, lag:]).float().mean().item()
            if corr > best_corr:
                best_corr, best_lag = corr, lag
        results[tag] = {"acc_vs_step": acc_vs_step, "recover_k_plus_mS": recover,
                        "measured_period": best_lag, "period_match_corr": round(best_corr, 3)}
        # classify the dynamics
        late = sum(acc_vs_step[kp:]) / max(1, len(acc_vs_step[kp:]))
        rec_vals = list(recover.values())
        cyclic = len(rec_vals) >= 2 and min(rec_vals) > 0.6 and best_lag == S
        dyn = ("ON-pi limit cycle (period S, over-iteration recoverable)" if late > 0.7 else
               f"learned cycle period={best_lag} (S={S})" if best_corr > 0.6 and best_lag != S else
               "drift / off-pi (over-iteration corrupts)")
        print(f"\n== {tag} ==", flush=True)
        print(f"  acc_vs_step (t=1..{T}): {acc_vs_step}", flush=True)
        print(f"  oracle@(k+mS): {recover}", flush=True)
        print(f"  measured period={best_lag} (true S={S}, corr={best_corr:.2f}); mean acc past k={late:.2f}", flush=True)
        print(f"  DYNAMICS: {dyn}{'  [cyclic-recoverable]' if cyclic else ''}", flush=True)

    os.makedirs("results/overthink", exist_ok=True)
    json.dump(results, open("results/overthink/overthink.json", "w"), indent=2)
    print("\nsaved results/overthink/overthink.json")


if __name__ == "__main__":
    main()
