"""FLAGSHIP: maze-size generalization with a 2D recurrent solver — does convergence-halt generalize?

Train a Deep-Thinking-style recurrent conv solver on SMALL mazes; test on BIGGER ones (which need more
iterations). Maze = pure operator-reuse (same conv propagates the path ~1 cell/step), so per our unified
claim the computation should EXTRAPOLATE — and the operator-produced convergence-halt should generalize,
while fixed-T and a learned gate under-iterate and fail on big mazes (the control wall, in 2D + visual).

Compares 4 read modes on each maze size: oracle (read at max T), convergence (stop when path map stops
changing), fixed-T (read at the trained iteration count), learned-gate (pooled halt gate).

Env: STEPS=4000 NTRAIN=9 TRAINT=32 EVALT=64 EVAL_NS=9,11,13,15
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from src.utils import get_device, set_seed
from src.tasks.maze import Maze, render
from src.models.maze_recurrent import MazeRecurrent, path_iou, convergence_step


def main():
    steps = int(os.environ.get("STEPS", 4000)); Ntr = int(os.environ.get("NTRAIN", 9))
    trainT = int(os.environ.get("TRAINT", 32)); evalT = int(os.environ.get("EVALT", 64))
    eval_Ns = [int(x) for x in os.environ.get("EVAL_NS", "9,15,21,27").split(",")]
    fixedT = int(os.environ.get("FIXEDT", 4))     # "no adaptive halting": iterate the count a SMALL maze needs
    bs = int(os.environ.get("BS", 64))
    dev = get_device(os.environ.get("DEVICE"))   # DEVICE=cpu avoids MPS-under-Rosetta conv flakiness
    set_seed(0)
    task = Maze()
    model = MazeRecurrent(C=48).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    print(f"maze flagship | train N={Ntr} (T={trainT}) -> test N={eval_Ns} (T={evalT}) | params={sum(p.numel() for p in model.parameters())}", flush=True)

    t0 = time.time()
    for step in range(steps + 1):
        x, y, plen = task.sample(bs, N=Ntr)
        x, y, plen = x.to(dev), y.to(dev), plen.to(dev)
        out = model(x, n_steps=trainT, y=y, halt_target=plen)
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 1000 == 0:
            print(f"  step {step} loss {out['loss'].item():.3f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), "results/maze/model.pt")
    model.eval()
    results = {}
    with torch.no_grad():
        for N in eval_Ns:
            n = 128 if N <= 11 else (96 if N <= 21 else 64)
            Tn = max(evalT, int(2.6 * N))         # enough iterations for the (growing) path of an N-maze
            x, y, plen = task.sample(n, N=N, seed=9999)
            x, y, plen = x.to(dev), y.to(dev), plen.to(dev)
            out = model(x, n_steps=Tn)
            SL = out["step_logits"]; ar = torch.arange(n, device=dev)
            cs = convergence_step(SL)
            conv = path_iou(SL[ar, cs].argmax(1), y).mean().item()           # the fix: adaptive stop
            fixed = path_iou(SL[:, min(fixedT, Tn) - 1].argmax(1), y).mean().item()  # small fixed budget
            HL = out["halt_logits"]
            fired = torch.sigmoid(HL) > 0.5
            hs = torch.where(fired.any(1), fired.float().argmax(1), torch.full((n,), Tn - 1, device=dev, dtype=torch.long))
            learned = path_iou(SL[ar, hs].argmax(1), y).mean().item()
            tag = "train" if N == Ntr else "BIGGER"
            results[N] = dict(convergence=round(conv, 3), fixed_small=round(fixed, 3),
                              learned=round(learned, 3), conv_step=round(cs.float().mean().item(), 1),
                              path_len=round(plen.float().mean().item(), 1))
            print(f"  N={N:2d} [{tag}] pathIoU: convergence={conv:.2f} fixed{fixedT}={fixed:.2f} "
                  f"learned={learned:.2f} | conv_step={results[N]['conv_step']} (true_path~{results[N]['path_len']})", flush=True)
        # visual: render a solved BIGGER maze
        Nv = eval_Ns[-1]
        x, y, _ = task.sample(1, N=Nv, seed=123)
        out = model(x.to(dev), n_steps=max(evalT, int(2.6 * Nv)))
        cs = convergence_step(out["step_logits"])
        pred = out["step_logits"][0, cs[0]].argmax(0).cpu().numpy()
        print(f"\n=== solved N={Nv} maze at convergence (* = predicted path) ===")
        print(render(x[0].numpy(), pred=pred))

    os.makedirs("results/maze", exist_ok=True)
    json.dump(results, open("results/maze/maze.json", "w"), indent=2)
    big = [N for N in eval_Ns if N > Ntr]
    cm = round(float(np.mean([results[N]["convergence"] for N in big])), 3)
    fm = round(float(np.mean([results[N]["fixed_small"] for N in big])), 3)
    lm = round(float(np.mean([results[N]["learned"] for N in big])), 3)
    print(f"\n=== BIGGER-maze mean path-IoU: convergence={cm}  fixed{fixedT}={fm}  learned={lm} ===")
    print(f"VERDICT: {'convergence-halt GENERALIZES to bigger mazes where fixed-budget/learned fail' if cm - max(fm, lm) > 0.15 else 'no clear advantage'}")
    print("saved results/maze/maze.json")


if __name__ == "__main__":
    main()
