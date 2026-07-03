"""Strict-metric re-eval of the saved maze solver — does lenient IoU hide an under-iteration cliff?

IoU is graded (a partial path still overlaps the truth a lot). Re-score the SAME trained model under:
  recall    = fraction of TRUE path cells covered  (under-iteration shows up here: a short budget only
              propagates a frontier partway, so it misses the far end of the path)
  exact     = whole path map identical (strict)
  iou       = (reference, same as before)
for each read mode. No retraining — loads results/maze/model.pt.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from src.utils import get_device, set_seed
from src.tasks.maze import Maze
from src.models.maze_recurrent import MazeRecurrent, path_iou, convergence_step


def recall(pred_map, y):
    inter = ((pred_map == 1) & (y == 1)).sum(dim=(1, 2)).float()
    tot = (y == 1).sum(dim=(1, 2)).float().clamp(min=1)
    return inter / tot


def exact(pred_map, y):
    return (pred_map == y).all(dim=(1, 2)).float()


def main():
    eval_Ns = [int(x) for x in os.environ.get("EVAL_NS", "11,17,23,29").split(",")]
    fixedT = int(os.environ.get("FIXEDT", 6))
    evalT = int(os.environ.get("EVALT", 60))
    dev = get_device(os.environ.get("DEVICE"))
    set_seed(0)
    task = Maze()
    model = MazeRecurrent(C=48).to(dev)
    model.load_state_dict(torch.load("results/maze/model.pt", map_location=dev))
    model.eval()
    print(f"strict re-eval | sizes={eval_Ns} fixed={fixedT}", flush=True)
    results = {}
    with torch.no_grad():
        for N in eval_Ns:
            n = 128 if N <= 11 else (96 if N <= 21 else 64)
            Tn = max(evalT, int(2.6 * N))
            x, y, plen = task.sample(n, N=N, seed=9999)
            x, y = x.to(dev), y.to(dev)
            out = model(x, n_steps=Tn)
            SL = out["step_logits"]; HL = out["halt_logits"]
            ar = torch.arange(n, device=dev)
            cs = convergence_step(SL)
            fired = torch.sigmoid(HL) > 0.5
            hs = torch.where(fired.any(1), fired.float().argmax(1),
                             torch.full((n,), Tn - 1, device=dev, dtype=torch.long))
            modes = {
                "convergence": SL[ar, cs].argmax(1),
                f"fixed{fixedT}": SL[:, min(fixedT, Tn) - 1].argmax(1),
                "learned": SL[ar, hs].argmax(1),
                "oracle": SL[:, -1].argmax(1),
            }
            row = {}
            for name, pm in modes.items():
                row[name] = dict(iou=round(path_iou(pm, y).mean().item(), 3),
                                 recall=round(recall(pm, y).mean().item(), 3),
                                 exact=round(exact(pm, y).mean().item(), 3))
            results[N] = row
            c, f, l, o = row["convergence"], row[f"fixed{fixedT}"], row["learned"], row["oracle"]
            print(f"  N={N:2d}  exact: conv={c['exact']:.2f} fixed={f['exact']:.2f} learned={l['exact']:.2f}"
                  f" oracle(maxT)={o['exact']:.2f}  | recall conv={c['recall']:.2f} (conv_step {round(cs.float().mean().item(),1)})", flush=True)
    os.makedirs("results/maze", exist_ok=True)
    json.dump(results, open("results/maze/maze_strict.json", "w"), indent=2)
    big = [N for N in eval_Ns if N > eval_Ns[0]]
    cr = round(float(np.mean([results[N]["convergence"]["recall"] for N in big])), 3)
    fr = round(float(np.mean([results[N][f"fixed{fixedT}"]["recall"] for N in big])), 3)
    print(f"\n=== BIGGER-maze mean TRUE-PATH RECALL: convergence={cr}  fixed{fixedT}={fr} ===")
    print(f"VERDICT: {'fixed-budget UNDER-ITERATES (misses path tail); convergence covers it' if cr - fr > 0.15 else 'recall gap small too'}")
    print("saved results/maze/maze_strict.json")


if __name__ == "__main__":
    main()
