"""Turn results dicts into figures/tables for the writeup. Headless (Agg)."""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ks(d):
    return sorted(int(k) for k in d.keys())


def plot_acc_vs_k(results, outpath, k_train=None, title="Exact-match accuracy vs hop count k"):
    plt.figure(figsize=(7, 4.5))
    for name, rec in results.items():
        acc = rec.get("final_acc", {})
        ks = _ks(acc)
        plt.plot(ks, [acc[str(k)] if str(k) in acc else acc[k] for k in ks], marker="o", label=name)
    if k_train is not None:
        plt.axvline(k_train + 0.5, ls="--", c="gray", alpha=0.6, label=f"train k<={k_train}")
    plt.axhline(1.0, ls=":", c="k", alpha=0.3)
    plt.xlabel("hop count k (difficulty)"); plt.ylabel("accuracy"); plt.ylim(-0.02, 1.02)
    plt.title(title); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=130); plt.close()
    return outpath


def plot_compute_vs_k(results, outpath, title="Compute used vs hop count k"):
    plt.figure(figsize=(7, 4.5))
    for name, rec in results.items():
        st = rec.get("final_steps", {})
        if not st:
            continue
        ks = _ks(st)
        plt.plot(ks, [st[str(k)] if str(k) in st else st[k] for k in ks], marker="s", label=name)
    # ideal adaptive compute = k
    ks_all = sorted({k for rec in results.values() for k in _ks(rec.get("final_steps", {}))})
    if ks_all:
        plt.plot(ks_all, ks_all, ls="--", c="gray", alpha=0.6, label="ideal (steps=k)")
    plt.xlabel("hop count k (difficulty)"); plt.ylabel("compute used (loop steps / iters)")
    plt.title(title); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=130); plt.close()
    return outpath


def plot_perstep_heatmap(perstep, outpath, title="Recurrent: per-loop-step answer accuracy"):
    """perstep: {k: {'perstep': [acc per step]}}. Rows = k, cols = loop step."""
    import numpy as np
    ks = sorted(int(k) for k in perstep.keys())
    mat = np.array([perstep[k]["perstep"] if k in perstep else perstep[str(k)]["perstep"] for k in ks])
    plt.figure(figsize=(7, 4.5))
    im = plt.imshow(mat, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1,
                    extent=[0.5, mat.shape[1] + 0.5, ks[0] - 0.5, ks[-1] + 0.5])
    plt.colorbar(im, label="answer accuracy")
    # overlay diagonal (step == k) where iteration would put the answer
    plt.plot([k for k in ks], [k for k in ks], "r--", alpha=0.7, label="step = k")
    plt.xlabel("loop step"); plt.ylabel("hop count k"); plt.title(title)
    plt.legend(); plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=130); plt.close()
    return outpath


def markdown_table(results, eval_ks):
    head = "| variant | params | " + " | ".join(f"k={k}" for k in eval_ks) + " |"
    sep = "|" + "---|" * (len(eval_ks) + 2)
    lines = [head, sep]
    for name, rec in results.items():
        acc = rec.get("final_acc", {})
        row = [name, f"{rec.get('params', 0)/1e3:.0f}K"]
        row += [f"{acc.get(str(k), acc.get(k, float('nan'))):.2f}" for k in eval_ks]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
