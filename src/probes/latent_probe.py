"""Latent-trajectory probes for the recurrent model (science question 5).

Reads the per-step latents/logits the recurrent controller exposes and asks: as the loop runs,
is the latent carrying genuine intermediate computation (loop-step t encodes the true t-hop
partial s_t) or just smoothing toward an answer it already had?

Probes:
  - logit_lens         : per-step accuracy of decoding the FINAL answer through the LM head.
  - intermediate_probe : linear probe; does h at step t encode the t-hop partial s_t? (diagonal)
                         and does it encode the final answer s_k early? (answer-from-each-step)
  - convergence        : ||h_t - h_last|| and CE(y_t, answer) per step.
"""
from __future__ import annotations
import numpy as np
import torch

try:
    from sklearn.linear_model import LogisticRegression
    _HAS_SK = True
except Exception:
    _HAS_SK = False


@torch.no_grad()
def collect_traces(model, task, device, ks, n=512, n_steps_override=None):
    model.eval()
    acc = {"lat": [], "logit": [], "traj": [], "ans": [], "k": []}
    for k in ks:
        b = task.sample(n, ks=torch.full((n,), k), view="latent", seed=2024 + k).to(device)
        o = model(b.input_ids, readout_pos=b.readout_pos, n_steps_override=n_steps_override)
        acc["lat"].append(o["step_latents"].cpu())          # (n, T, D)
        acc["logit"].append(o["step_logits"].cpu())         # (n, T, V)
        acc["traj"].append(b.trajectory.cpu())              # (n, Kpad+1)
        acc["ans"].append(b.answer.cpu())                   # (n,)
        acc["k"].append(b.difficulty.cpu())                 # (n,)
    return {key: torch.cat(v, 0) for key, v in acc.items()}


def logit_lens(traces):
    """Per loop-step accuracy of decoding the final answer (averaged over all examples)."""
    logit, ans = traces["logit"], traces["ans"]
    T = logit.shape[1]
    return [round((logit[:, s].argmax(-1) == ans).float().mean().item(), 3) for s in range(T)]


def convergence(traces):
    lat, logit, ans = traces["lat"], traces["logit"], traces["ans"]
    T = lat.shape[1]
    last = lat[:, -1:]
    dist = [round((lat[:, s:s + 1] - last).flatten(1).norm(dim=1).mean().item(), 3) for s in range(T)]
    ce = torch.nn.functional.cross_entropy(
        logit.reshape(-1, logit.shape[-1]), ans.repeat_interleave(T), reduction="none").reshape(-1, T)
    return {"dist_to_last": dist, "ce_per_step": [round(c, 3) for c in ce.mean(0).tolist()]}


def _probe_acc(X, y, n_train_frac=0.7, max_iter=1000, seed=0):
    if not _HAS_SK or len(np.unique(y)) < 2:
        return float("nan")
    # standardize features so logistic regression converges (latent norms vary a lot)
    X = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    ntr = int(len(y) * n_train_frac)
    tr, te = idx[:ntr], idx[ntr:]
    if len(te) == 0 or len(np.unique(y[tr])) < 2:
        return float("nan")
    clf = LogisticRegression(max_iter=max_iter, C=1.0)
    clf.fit(X[tr], y[tr])
    return round(float((clf.predict(X[te]) == y[te]).mean()), 3)


def intermediate_probe(traces, max_steps=None):
    """For each loop-step t: can a linear probe read the true t-hop partial s_t from h_t?
    (diagonal => genuine iteration). Also: can it read the FINAL answer s_k from h_t? (early => smoothing)."""
    lat, traj, ans, kk = traces["lat"], traces["traj"], traces["ans"], traces["k"]
    n, T, D = lat.shape
    max_steps = max_steps or T
    diag, answer_from = [], []
    for s in range(min(max_steps, T)):
        t = s + 1                                   # loop-step t reads partial s_t
        mask = (kk >= t) & (traj[:, t] >= 0) if t < traj.shape[1] else torch.zeros(n, dtype=torch.bool)
        if mask.sum() >= 40:
            X = lat[mask, s].numpy()
            diag.append(_probe_acc(X, traj[mask, t].numpy()))
            answer_from.append(_probe_acc(X, ans[mask].numpy()))
        else:
            diag.append(float("nan")); answer_from.append(float("nan"))
    return {"partial_s_t_at_step_t": diag, "final_answer_at_step_t": answer_from}


@torch.no_grad()
def perstep_accuracy(model, task, device, ks, n=512, n_steps_override=16):
    """Recurrent only: accuracy reading the answer at each loop step + the learned halt step.
    Separates iteration ability (oracle@k / best step) from halting ability (learned halt)."""
    model.eval()
    rows = {}
    for k in ks:
        b = task.sample(n, ks=torch.full((n,), k), view="latent", seed=999 + k).to(device)
        out = model(b.input_ids, readout_pos=b.readout_pos, n_steps_override=n_steps_override,
                    difficulty=b.difficulty)
        SL = out["step_logits"]
        perstep = [(SL[:, s].argmax(-1) == b.answer).float().mean().item() for s in range(SL.shape[1])]
        learned = (out["answer_logits"].argmax(-1) == b.answer).float().mean().item()
        oracle = perstep[min(k, SL.shape[1]) - 1] if k <= SL.shape[1] else perstep[-1]
        rows[k] = {"perstep": [round(p, 3) for p in perstep], "learned_halt_acc": round(learned, 3),
                   "best_step": int(torch.tensor(perstep).argmax()) + 1, "oracle_k_acc": round(oracle, 3),
                   "mean_halt_step": round(float(out["halt_step"].float().mean()), 2)}
    return rows


def run_probes(model, task, device, ks, n=512, n_steps_override=None):
    tr = collect_traces(model, task, device, ks, n=n, n_steps_override=n_steps_override)
    return {
        "logit_lens_answer_acc": logit_lens(tr),
        "convergence": convergence(tr),
        "intermediate_probe": intermediate_probe(tr),
        "note": "diagonal partial_s_t high => genuine iterated computation; "
                "final_answer high at early steps => answer-smoothing.",
    }


def print_report(rep):
    print("logit-lens (answer acc per step):", rep["logit_lens_answer_acc"])
    print("convergence dist_to_last       :", rep["convergence"]["dist_to_last"])
    print("convergence ce_per_step        :", rep["convergence"]["ce_per_step"])
    print("probe s_t @ step t (diagonal)  :", rep["intermediate_probe"]["partial_s_t_at_step_t"])
    print("probe final-answer @ step t    :", rep["intermediate_probe"]["final_answer_at_step_t"])
    print(rep["note"])
