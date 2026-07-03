"""Causal-patch faithfulness — is the decoded partial s_t causally load-bearing, or epiphenomenal?

Tier-1 experiment from docs/EXPERIMENTS.md. D3 showed h_t linearly DECODES s_t; that is correlational.
Here we INTERVENE: train a deep-sup recurrent on iterated_permutation until the operator crystallizes
(s_t decode ~1.0), then at an early step t0<k overwrite the readout-position latent with the class-
conditional MEAN latent for a counterfactual symbol c, let the SAME re-applied core continue, and check
the final answer equals the EXACT c-consistent continuation pi^(k-t0)(c) (pi decoded from the example's
own input table). Faithful  <=>  the core treats the patched latent as the current state and keeps
composing pi.  Controls that kill the patch-direction illusion: (i) random direction of matched norm,
(ii) placebo means from shuffled labels. Reuses the frozen model; the intervention is forward-only.

Env: STEPS=3000 S=8 KTARGET=6 SEED=0 T0=2 BS=256
"""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.models.factory import build_model
from src.train.trainer import train
from src.probes import latent_probe


def main():
    S = int(os.environ.get("S", 8)); kt = int(os.environ.get("KTARGET", 6))
    steps = int(os.environ.get("STEPS", 3000)); seed = int(os.environ.get("SEED", 0))
    t0 = int(os.environ.get("T0", 2)); bs = int(os.environ.get("BS", 256))
    dev = get_device(os.environ.get("DEVICE"))
    set_seed(seed)
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)
    m = build_model("recurrent", cfg, task=task, T_max=8, halt="pondernet", lambda_p=0.2,
                    ponder_weight=0.01, deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero")
    print(f"training deep-sup recurrent (S={S}, k<={kt}, seed={seed}) ...", flush=True)
    train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=kt, curriculum_frac=0.5,
          eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
    m.eval()
    Tn = 8

    # --- crystallization gate: the faithfulness test only makes sense if the operator was learned ---
    diag = latent_probe.intermediate_probe(
        latent_probe.collect_traces(m, task, dev, tuple(range(1, kt + 1)), n_steps_override=Tn))["partial_s_t_at_step_t"]
    pvals = [v for v in (diag.values() if isinstance(diag, dict) else diag) if isinstance(v, (int, float))]
    probe = round(statistics.mean(pvals[:kt]), 3)
    print(f"crystallization: s_t-probe mean(k<={kt}) = {probe}  ({'OK' if probe >= 0.8 else 'LOW — patch result may be moot'})", flush=True)

    def decode_pi(inp):                              # (B,S): pi[i][j] = pi_i(j), read off the input table
        return inp[:, 2:2 + 2 * S:2]

    def apply_pi(pi, c, m_steps):                    # pi:(B,S), c:(B,) -> pi^m_steps(c)
        cur = c.clone()
        for _ in range(int(m_steps)):
            cur = pi.gather(1, cur[:, None]).squeeze(1)
        return cur

    # sanity: decoded pi reproduces the trajectory (pi(s_t)=s_{t+1})
    chk = task.sample(64, k_min=kt, k_max=kt, view="latent", seed=1).to(dev)
    pic = decode_pi(chk.input_ids)
    ok = (apply_pi(pic, chk.trajectory[:, 1], 1) == chk.trajectory[:, 2]).float().mean().item()
    print(f"decode-pi self-check (pi(s_1)==s_2): {ok:.2f} (should be 1.0)", flush=True)

    # --- calibration: class-conditional mean readout-latent at step t0 (+ placebo from shuffled labels) ---
    ncal = 4096
    cal = task.sample(ncal, k_min=t0 + 1, k_max=kt, view="latent", seed=12345).to(dev)
    rec = {}
    def recfn(t, h, ar, rpos):
        if t == t0:
            rec["h"] = h[ar, rpos].detach()
        return h
    with torch.no_grad():
        m(cal.input_ids, readout_pos=cal.readout_pos, difficulty=cal.difficulty, n_steps_override=Tn, patch_fn=recfn)
    Hcal = rec["h"]; D = Hcal.shape[1]
    lab = cal.trajectory[:, t0]                                   # true s_t0 per calibration example
    lab_shuf = lab[torch.randperm(ncal).to(dev)]                  # CPU randperm (MPS randperm can no-op)
    def class_means(labels):
        mu = torch.zeros(S, D, device=dev)
        for c in range(S):
            sel = labels == c
            if sel.any():
                mu[c] = Hcal[sel].mean(0)
        return mu
    mu, mu_plac = class_means(lab), class_means(lab_shuf)

    # --- the intervention, per k ---
    results = {"meta": {"S": S, "t0": t0, "k_target": kt, "seed": seed, "probe_s_t": probe}, "by_k": {}}
    print(f"\n=== causal patch at t0={t0}: inject counterfactual c, expect answer = pi^(k-{t0})(c) ===", flush=True)
    for k in range(t0 + 2, kt + 1):
        n = 2048
        b = task.sample(n, ks=torch.full((n,), k), view="latent", seed=700 + k).to(dev)
        pi = decode_pi(b.input_ids); ar = torch.arange(n, device=dev)
        s_t0 = b.trajectory[:, t0]
        c = (s_t0 + torch.randint(1, S, (n,), device=dev)) % S    # a different symbol (c != s_t0)
        target = apply_pi(pi, c, k - t0)                          # faithful continuation
        s_k = b.answer                                           # "patch ignored" outcome (true answer)

        def run(vecs):
            def pf(t, h, a, rp):
                if t == t0:
                    h = h.clone(); h[a, rp] = vecs
                return h
            with torch.no_grad():
                out = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty,
                        n_steps_override=k, patch_fn=pf)
            return out["step_logits"][:, k - 1].argmax(-1)
        rate = lambda a, t: round((a == t).float().mean().item(), 3)

        # unpatched baseline (no intervention)
        with torch.no_grad():
            base = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty,
                     n_steps_override=k)["step_logits"][:, k - 1].argmax(-1)
        a_mu = run(mu[c])
        rnd = torch.randn(n, D, device=dev)
        rnd = rnd / rnd.norm(dim=1, keepdim=True) * mu[c].norm(dim=1, keepdim=True)
        a_rnd = run(rnd)
        a_plac = run(mu_plac[c])
        row = dict(unpatched_acc=rate(base, s_k),
                   meanpatch_to_cf=rate(a_mu, target), meanpatch_stays_true=rate(a_mu, s_k),
                   random_to_cf=rate(a_rnd, target), random_stays_true=rate(a_rnd, s_k),
                   placebo_to_cf=rate(a_plac, target), placebo_stays_true=rate(a_plac, s_k))
        results["by_k"][str(k)] = row
        print(f"  k={k} (continue {k - t0} hops): mean-patch->cf={row['meanpatch_to_cf']:.2f} "
              f"(stays-true {row['meanpatch_stays_true']:.2f}) | ctrl random->cf={row['random_to_cf']:.2f} "
              f"placebo->cf={row['placebo_to_cf']:.2f} | unpatched_acc={row['unpatched_acc']:.2f}", flush=True)

    os.makedirs("results/causal_patch", exist_ok=True)
    json.dump(results, open("results/causal_patch/causal_patch.json", "w"), indent=2)
    ks = list(results["by_k"].values())
    mp = round(statistics.mean(r["meanpatch_to_cf"] for r in ks), 3)
    rc = round(statistics.mean(r["random_to_cf"] for r in ks), 3)
    pc = round(statistics.mean(r["placebo_to_cf"] for r in ks), 3)
    print(f"\n=== mean steer-to-counterfactual: mean-patch={mp}  random={rc}  placebo={pc} (probe={probe}) ===")
    verdict = ("FAITHFUL — decoded s_t is causal: patching it steers to the exact pi^(k-t0)(c) continuation, controls do not"
               if (mp - max(rc, pc) > 0.3 and mp > 0.5) else
               "NOT causal / epiphenomenal — patch fails to steer to the continuation")
    print(f"VERDICT: {verdict}")
    print("saved results/causal_patch/causal_patch.json")


if __name__ == "__main__":
    main()
