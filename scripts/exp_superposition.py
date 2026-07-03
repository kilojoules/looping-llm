"""Superposition-faithfulness — does #1's causal-faithful decodability survive when the intermediate
must hold TWO partials at once?

#1 showed the step-t latent linearly decodes (and causally drives) the single-symbol partial. But that is
the clean low-dimensional regime — the open frontier-faithfulness question is whether latent reasoning stays
readable under SUPERPOSITION. dual_perm forces it: answer = (pi^k(a0)+pi^k(b0)) mod S, and the running sum
can't propagate itself, so the model must internally carry BOTH chains. We deep-supervise the SUM, then probe
whether the INDIVIDUAL partials s^A_t, s^B_t are still LINEARLY decodable from h_t (pi, a0, b0 read off the
input). High individual-decodability => superposition is linearly accessible (faithfulness extends); ~chance
=> the partials are held non-linearly and the clean-regime probe/patch would fail on branchy reasoning.

Env: STEPS=3000 S=8 KTARGET=6 SEED=0 KPROBE=6 BS=256
"""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.models.factory import build_model
from src.train.trainer import train
from src.probes.latent_probe import _probe_acc


def main():
    steps = int(os.environ.get("STEPS", 3000)); S = int(os.environ.get("S", 8))
    kt = int(os.environ.get("KTARGET", 6)); seed = int(os.environ.get("SEED", 0))
    kp = int(os.environ.get("KPROBE", 6)); bs = int(os.environ.get("BS", 256))
    dev = get_device(os.environ.get("DEVICE"))
    task = get_task("dual_perm", n_symbols=S, k_vocab=32)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)
    set_seed(seed)
    m = build_model("recurrent", cfg, task=task, T_max=8, halt="pondernet", lambda_p=0.2,
                    ponder_weight=0.01, deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero")
    print(f"training deep-sup on dual_perm (sum of two chains, S={S}, k<={kt}) ...", flush=True)
    train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=kt, curriculum_frac=0.5,
          eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
    m.eval()

    # in-dist accuracy on the sum task (did it learn the superposed computation at all?)
    @torch.no_grad()
    def sum_acc(k):
        b = task.sample(1024, ks=torch.full((1024,), k), view="latent", seed=500 + k).to(dev)
        SL = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=10)["step_logits"]
        return round((SL[:, k - 1].argmax(-1) == b.answer).float().mean().item(), 3)
    accs = {k: sum_acc(k) for k in range(1, kt + 1)}
    print(f"  sum-task oracle@k: {accs}  (chance={round(1/S,3)})", flush=True)

    # collect per-step readout latents on a probe batch at k=kp
    n = 3072
    b = task.sample(n, ks=torch.full((n,), kp), view="latent", seed=9090).to(dev)
    rec = {}
    def recfn(t, h, ar, rpos):
        rec[t] = h[ar, rpos].detach().cpu()
        return h
    with torch.no_grad():
        m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=kp, patch_fn=recfn)
    pi = b.input_ids[:, 2:2 + 2 * S:2].cpu()                    # (n,S)
    a0 = b.input_ids[:, 2 + 2 * S].cpu(); b0 = b.input_ids[:, 3 + 2 * S].cpu()

    def applyk(c, k):
        cur = c.clone()
        for _ in range(k):
            cur = pi.gather(1, cur[:, None]).squeeze(1)
        return cur

    # linear-probe each step: sum_t (the supervised readout) vs the individual partials A_t, B_t
    probe = {"sum": [], "A": [], "B": []}
    for t in range(1, kp + 1):
        X = rec[t].numpy()
        A_t, B_t = applyk(a0, t), applyk(b0, t)
        sum_t = (A_t + B_t) % S
        probe["sum"].append(_probe_acc(X, sum_t.numpy()))
        probe["A"].append(_probe_acc(X, A_t.numpy()))
        probe["B"].append(_probe_acc(X, B_t.numpy()))
    mean = {k: round(statistics.mean(v), 3) for k, v in probe.items()}
    indiv = round((mean["A"] + mean["B"]) / 2, 3)
    results = {"meta": {"S": S, "k_target": kt, "k_probe": kp, "seed": seed, "chance": round(1 / S, 3)},
               "sum_acc": accs, "probe_by_step": probe, "probe_mean": mean, "individual_mean": indiv}
    os.makedirs("results/superposition", exist_ok=True)
    json.dump(results, open("results/superposition/superposition.json", "w"), indent=2)
    print(f"\n=== linear decodability from h_t (chance={round(1/S,3)}) ===")
    print(f"  supervised SUM s_t:        mean {mean['sum']}  per-step {probe['sum']}")
    print(f"  individual partial A_t:    mean {mean['A']}  per-step {probe['A']}")
    print(f"  individual partial B_t:    mean {mean['B']}  per-step {probe['B']}")
    ch = 1 / S
    sum_task = round(statistics.mean(accs.values()), 3)
    if sum_task < 0.7:                                   # crystallization gate: probe is meaningless if unlearned
        verdict = f"INCONCLUSIVE — the sum task did not crystallize (sum-acc {sum_task} vs chance {round(ch,3)}); cannot test superposition faithfulness on a model that didn't learn"
    elif indiv > 0.6:
        verdict = "LINEAR superposition — both individual partials stay decodable; faithfulness EXTENDS to this superposed case"
    elif indiv < 2 * ch:
        verdict = "NON-LINEAR superposition — the model solves the task but holds the partials un-probeably; clean-regime faithfulness does NOT extend"
    else:
        verdict = "PARTIAL — individual partials only weakly decodable under superposition"
    results["sum_task_mean"] = sum_task
    print(f"  sum-task acc={sum_task}; individual-partial decodability={indiv} (sum-decode={mean['sum']}); VERDICT: {verdict}")
    print("saved results/superposition/superposition.json")


if __name__ == "__main__":
    main()
