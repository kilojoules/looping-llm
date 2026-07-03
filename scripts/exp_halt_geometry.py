"""HALT GEOMETRY: the SIR/SAVE transform of a looping halting score (interpretability x dichotomy).

Hypothesis (bridges the interaction-vs-separability project): the GEOMETRY of the stop decision in latent
space predicts whether it extrapolates. Take the loop's halt score z = lambda_t (the gate's "halt now?"
output) as the response and the per-step readout latent h_t as L, then run Sliced Inverse Regression (SIR)
and Sliced Average Variance Estimation (SAVE) to recover the effective-dimension-reduction (EDR) subspace
the halt decision lives in.

PREDICTION:
  content-detectable (until_sink): the halt rides on a low-dim, monotone "distance-to-fixed-point" content
    signal -> SIR recovers it: sharp eig1 >> eig2, low participation ratio, high linear-readability R^2.
  count-defined (iperm): the halt rides on a categorical step/hop index, not latent content -> SIR is
    BLIND / flat (the textbook SIR blind spot is symmetric/periodic geometry, cf. the phase pinwheel);
    SAVE (2nd-moment, symmetric-aware) should recover MORE than SIR (SAVE-eig1 > SIR-eig1, or lower PR)
    -> the "phase code of halting" signature: latent halt-info is non-separable / symmetric.

SIR/SAVE ported from ~/bdc/interaction-vs-separability/experiments/e9b_sir.py.
Env: STEPS_ITER=4000 STEPS_SINK=3000 S=12 SEED=0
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


def _whiten(L, reg=1e-3):
    Lc = L - L.mean(0)
    Sig = np.cov(Lc, rowvar=False) + reg * np.eye(L.shape[1])
    w, V = np.linalg.eigh(Sig)
    isqrt = V @ np.diag(1.0 / np.sqrt(np.clip(w, 1e-12, None))) @ V.T
    return Lc @ isqrt, isqrt


def sir(L, z, H=20):
    """Sliced Inverse Regression -> (eigvals desc, EDR dirs, whitened variates). 1st-moment (slice means)."""
    N, p = L.shape
    Z, isqrt = _whiten(L)
    order = np.argsort(z); M = np.zeros((p, p))
    for sl in np.array_split(order, H):
        mh = Z[sl].mean(0); M += (len(sl) / N) * np.outer(mh, mh)
    ev, evec = np.linalg.eigh(M); i = np.argsort(ev)[::-1]
    return ev[i], isqrt @ evec[:, i], Z


def save_edr(L, z, H=20):
    """Sliced Average Variance Estimation -> (eigvals desc, EDR dirs). 2nd-moment; catches SYMMETRIC
    directions SIR misses (the fix for SIR's phase/periodic blind spot)."""
    N, p = L.shape
    Z, isqrt = _whiten(L)
    order = np.argsort(z); M = np.zeros((p, p))
    for sl in np.array_split(order, H):
        Vh = np.cov(Z[sl], rowvar=False) if len(sl) > 1 else np.zeros((p, p))
        D = np.eye(p) - Vh
        M += (len(sl) / N) * (D @ D)
    ev, evec = np.linalg.eigh(M); i = np.argsort(ev)[::-1]
    return ev[i], isqrt @ evec[:, i]


def participation_ratio(ev):
    ev = np.clip(ev, 0, None)
    return float((ev.sum() ** 2) / (np.square(ev).sum() + 1e-12))   # ~effective # of dims


def lin_readout_r2(L, z, dirs, k=1):
    """R^2 of predicting z from the top-k EDR projections of L (how linearly readable the halt is)."""
    X = L @ dirs[:, :k]; X = np.column_stack([X, np.ones(len(X))])
    beta, *_ = np.linalg.lstsq(X, z, rcond=None)
    pred = X @ beta; ss_res = np.square(z - pred).sum(); ss_tot = np.square(z - z.mean()).sum()
    return float(1 - ss_res / (ss_tot + 1e-12))


TASKS = {
    "sink_content": dict(task="until_sink", kw=dict(n_symbols=12, k_vocab=32), ctx=32, kt=5,
                         steps_env="STEPS_SINK", steps_def=3000, hop=False, kind="content-detectable"),
    "iperm_count": dict(task="iterated_permutation", kw=dict(n_symbols=12, k_vocab=32, cycle_type="single"),
                        ctx=80, kt=6, steps_env="STEPS_ITER", steps_def=4000, hop=True, kind="count-defined"),
}
T_MAX = 8; INFER = 16


def main():
    S = int(os.environ.get("S", 12)); seed = int(os.environ.get("SEED", 0))
    dev = get_device(os.environ.get("DEVICE"))
    out = {}
    for name, tc in TASKS.items():
        set_seed(seed)
        task = get_task(tc["task"], **tc["kw"])
        cfg = ModelConfig(vocab_size=task.vocab_size, context_length=tc["ctx"], n_embed=128, n_head=8,
                          inject="add", core_width=2)
        te_flag = os.environ.get("TIME_EMBED", "1") == "1"   # 0 => step-agnostic core (latent = content only)
        m = RecurrentDepth(cfg, T_max=T_MAX, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
                           deep_sup_weight=1.0, halt_sup_weight=0.5, gate_hop_signal=tc["hop"], use_time_embed=te_flag)
        steps = int(os.environ.get(tc["steps_env"], tc["steps_def"]))
        print(f"\n== {name} ({tc['kind']}) train<= {tc['kt']} ==", flush=True)
        train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=tc["kt"], curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, tc["kt"]), device=dev, seed=seed, log=lambda s: None)
        m.eval()
        # collect (h_t, lambda_t, remaining-depth k-t) over examples x steps from an extended forward
        Ls, Zlam, Zrem = [], [], []
        with torch.no_grad():
            for k in range(1, S):
                b = task.sample(256, ks=torch.full((256,), k), view="latent", seed=800 + k).to(dev)
                o = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=INFER)
                lat = o["step_latents"].cpu().numpy()       # (B, T, D)
                lam = o["lambdas"].cpu().numpy()            # (B, T)  halt score in [0,1]
                B, T = lam.shape
                rem = (k - (np.arange(T)[None, :] + 1)).repeat(B, 0).reshape(B, T)   # remaining depth k-t
                Ls.append(lat.reshape(-1, lat.shape[-1])); Zlam.append(lam.reshape(-1)); Zrem.append(rem.reshape(-1))
        L = np.concatenate(Ls).astype(np.float64)
        responses = {  # the gate's halt score (gate-contaminated) vs the GROUND-TRUTH stopping quantity
            "halt_lambda": np.concatenate(Zlam).astype(np.float64),
            "remaining_depth": np.concatenate(Zrem).astype(np.float64),
        }
        rec = {"kind": tc["kind"]}
        for rname, z in responses.items():
            Lx, zx = L, z
            if rname == "halt_lambda":                       # drop saturated 0/1 halt scores
                keep = (z > 1e-4) & (z < 1 - 1e-4)
                if keep.sum() > 2000:
                    Lx, zx = L[keep], z[keep]
            else:                                            # focus remaining-depth near the answer (-2..+max)
                keep = (z >= -2)
                Lx, zx = L[keep], z[keep]
            ev_sir, d_sir, _ = sir(Lx, zx); ev_save, _ = save_edr(Lx, zx)
            rec[rname] = dict(n=int(len(zx)),
                              sir_eig=[round(float(x), 4) for x in ev_sir[:4]],
                              sir_PR=round(participation_ratio(ev_sir), 2),
                              sir_eig2_over1=round(float(ev_sir[1] / (ev_sir[0] + 1e-12)), 3),
                              save1_over_sir1=round(float(ev_save[0] / (ev_sir[0] + 1e-12)), 2),
                              R2_dim1=round(lin_readout_r2(Lx, zx, d_sir, 1), 3),
                              R2_dim2=round(lin_readout_r2(Lx, zx, d_sir, 2), 3))
        out[name] = rec
        for rname in responses:
            r = rec[rname]
            print(f"  [{rname:15s}] SIR PR={r['sir_PR']} eig2/1={r['sir_eig2_over1']} "
                  f"R2(1d)={r['R2_dim1']} R2(2d)={r['R2_dim2']} SAVE/SIR={r['save1_over_sir1']}", flush=True)

    os.makedirs("results/halt_geometry", exist_ok=True)
    tag = "te1" if os.environ.get("TIME_EMBED", "1") == "1" else "te0_stepagnostic"
    json.dump(out, open(f"results/halt_geometry/halt_geometry_{tag}.json", "w"), indent=2)
    print("\n=== HALT GEOMETRY verdict — the CLEAN test: does the CONTENT latent encode remaining-depth? ===")
    print(f"  {'task':22s} {'response':16s} {'SIR PR':>7s} {'R2(1d)':>7s} {'SAVE/SIR':>9s}")
    for n, r in out.items():
        for rname in ("remaining_depth", "halt_lambda"):
            rr = r[rname]
            print(f"  {n+' ('+r['kind'][:7]+')':22s} {rname:16s} {rr['sir_PR']:7.2f} {rr['R2_dim1']:7.2f} {rr['save1_over_sir1']:9.2f}")
    print("  HYPOTHESIS: on remaining_depth, content (sink) high R2(1d) [progress is in the content];")
    print("              count (iperm) low R2(1d) [k-t is external, not in the content].")
    print(f"saved results/halt_geometry/halt_geometry_{tag}.json")


if __name__ == "__main__":
    main()
