"""EXTERNAL-TAPE (#8): does a re-readable CoT tape beat a fixed latent register for DELAYED recall?

Completes the unmeasured half of the CoT-vs-loop router. answer = (s_k + s_j) mod S needs a DEEP value
s_k (depth k) AND an EARLY value s_j (j<k, queried at the end). A CoT model emits the chain s_1..s_k as a
re-readable tape and reads both off in O(1); a latent loop iterating forward to s_k has OVERWRITTEN s_j and
must have STORED it (carry capacity) or RE-COMPUTE it. KEY MEASUREMENT: accuracy stratified by recall
DELAY d = k - j. Prediction: CoT ~flat in d; latent loop DECAYS in d (longer hold through more overwrites);
a carry-bottlenecked loop decays sooner. If no model crystallizes at this scale, that is the honest result
(the same tiny-scale reach-limit that deferred #8) and it is reported as such.

Env: STEPS=5000 S=8 KMAX=8 SEEDS=0,1 BVALUES=full,4  TMAX=12  [SMOKE=1 for a fast single-seed check]
"""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.models.factory import build_model, view_for
from src.train.trainer import train, evaluate


@torch.no_grad()
def acc_by_delay(m, task, dev, view, S, kmax, override):
    """Eval accuracy stratified by recall delay d=k-j (and overall)."""
    by_d = {}
    ar = None
    for k in range(2, kmax + 1):
        for j in range(1, k):
            d = k - j
            b = task.sample(160, ks=torch.full((160,), k), view=view, seed=1000 * k + j)
            # force the query index j on every example by overwriting the QRY token + recomputing answer
            ar = torch.arange(len(b))
            s_k = b.trajectory[ar, b.difficulty]; s_j = b.trajectory[ar, j]
            ans = (s_k + s_j) % S
            qpos = (b.input_ids >= task.QRY0) & (b.input_ids < task.QRY0 + task.k_vocab)
            b.input_ids[qpos] = task.qry_token(j)
            b.answer = ans; b.targets[ar, b.readout_pos] = ans
            b = b.to(dev)
            if view == "cot":
                # teacher-forced: the CoT model SEES the true chain on its tape and reads off s_j,s_k to
                # compute the sum (this provided-tape advantage is exactly what #8 measures vs a loop that
                # must COMPUTE the chain). answer_logits is at rpos (the position predicting the sum).
                out = m(b.input_ids, readout_pos=b.readout_pos, targets=None); pred = out["answer_logits"].argmax(-1)
            else:
                out = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=override)
                pred = out["answer_logits"].argmax(-1)
            acc = (pred == b.answer).float().mean().item()
            by_d.setdefault(d, []).append(acc)
    return {d: round(float(np.mean(v)), 3) for d, v in sorted(by_d.items())}


def main():
    steps = int(os.environ.get("STEPS", 5000)); S = int(os.environ.get("S", 8))
    kmax = int(os.environ.get("KMAX", 8)); T_max = int(os.environ.get("TMAX", 12))
    smoke = os.environ.get("SMOKE"); bs = int(os.environ.get("BS", 256))
    seeds = [0] if smoke else [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    bvals = os.environ.get("BVALUES", "full,4").split(",")
    dev = get_device(os.environ.get("DEVICE"))
    task = get_task("iterperm_recall", n_symbols=S, k_vocab=32)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=2 * S + kmax + 8, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)
    override = T_max

    # arms: cot (tape), recurrent full register, recurrent carry-bottlenecked to b dims
    ARMS = [("cot", "cot", {})]
    for b in bvals:
        if b == "full":
            ARMS.append(("loop_full", "recurrent", dict(T_max=T_max, halt="pondernet", deep_sup_weight=0.0, init="zero")))
        else:
            ARMS.append((f"loop_b{b}", "recurrent", dict(T_max=T_max, halt="pondernet", deep_sup_weight=0.0,
                         init="zero", readout_bottleneck=int(b), readout_bottleneck_carry=True)))

    path = "results/external_tape/external_tape.json"
    os.makedirs("results/external_tape", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {"meta": {"S": S, "kmax": kmax, "chance": round(1.0 / S, 3)}}

    for name, fac, kw in ARMS:
        results.setdefault(name, {})
        view = view_for(fac)
        for seed in seeds:
            sk = str(seed)
            if sk in results[name]:
                print(f"  skip {name} seed{seed} (cached)", flush=True); continue
            set_seed(seed)
            m = build_model(fac, cfg, task=task, **kw)
            print(f"\n== {name} seed{seed} params={count_params(m)/1e3:.0f}K ==", flush=True)
            train(m, task, view=view, steps=steps, bs=bs, lr=1e-3, k_target=kmax, curriculum_frac=0.5,
                  eval_every=steps, eval_ks=(2, kmax), device=dev, seed=seed, log=lambda s: None)
            m.eval()
            byd = acc_by_delay(m, task, dev, view, S, kmax, override)   # teacher-forced; cot & loop both
            overall = round(float(np.mean(list(byd.values()))), 3) if byd else 0.0
            results[name][sk] = {"overall": overall, "by_delay": byd}
            json.dump(results, open(path, "w"), indent=2)
            print(f"   overall={overall}  acc-by-delay(d=k-j)={byd}", flush=True)

    print("\n=== EXTERNAL-TAPE: accuracy vs recall delay d=k-j (mean over seeds) ===")
    chance = 1.0 / S
    ds = sorted({int(d) for a in results if isinstance(results[a], dict) and a != "meta"
                 for s in results[a] for d in results[a][s].get("by_delay", {})})
    print(f"  {'arm':10s} {'overall':>7s}  " + " ".join(f"d={d:<2d}" for d in ds))
    for name, _, _ in ARMS:
        if not results.get(name):
            continue
        seedrows = list(results[name].values())
        ov = round(float(np.mean([r["overall"] for r in seedrows])), 3)
        row = []
        for d in ds:
            vals = [r["by_delay"].get(str(d), r["by_delay"].get(d)) for r in seedrows]
            vals = [v for v in vals if v is not None]
            row.append(f"{statistics.mean(vals):.2f}" if vals else "  - ")
        print(f"  {name:10s} {ov:7.3f}  " + " ".join(f"{c:>4s}" for c in row))
    print(f"  (chance={chance:.3f})  CoT flat & loop-decays-in-d => external tape beats fixed register")
    print("saved", path)


if __name__ == "__main__":
    main()
