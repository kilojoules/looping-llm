"""Maze: ARCHITECTURE × SCALE × HALTING (multi-seed + recurrence control + fixed fixed-T).

Architectures (each: convs/step, n_cores, trainT, seeds). Halting modes are eval-time reads of one model.
  rec2        tied 2-conv, trainT=40            — mildly depth-bound (the original)
  rec1        tied 1-conv, trainT=40            — strongly depth-bound
  untied2     untied 2-conv (40 cores), trainT=40 — budget-enough untied (≈ rec2 if iters < budget)
  rec2_T12    tied 2-conv, trainT=12            — small-budget TIED  } matched-trainT pair: does weight-
  untied2_T12 untied 2-conv (12 cores), trainT=12 — small-budget UNTIED } tying let you extrapolate compute
                                                                          beyond the trained depth (N where
                                                                          conv_step>12)?
Fixed-T budget = the model's TRAIN-SIZE (N=11) convergence step, held across sizes (honest 'no adaptive
compute' baseline that under-iterates big mazes). Resumable: skips (arch,seed) already in the json; saves
after every cell. Train N=11; test N=9/15/21/27; metric exact-match + IoU.

Env: STEPS=2000 NTRAIN=11 EVAL_NS=9,15,21,27 BS=64 C=48  [ONLY=rec2,rec1 to restrict]
"""
import sys, os, json, statistics, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from src.utils import get_device, set_seed
from src.tasks.maze import Maze
from src.models.maze_recurrent import MazeRecurrent, path_iou, convergence_step

ARCHS = {
    "rec2":        dict(core_convs=2, n_cores=1,  trainT=40, seeds=[0, 1, 2]),
    "rec1":        dict(core_convs=1, n_cores=1,  trainT=40, seeds=[0, 1, 2]),
    "untied2":     dict(core_convs=2, n_cores=40, trainT=40, seeds=[0, 1]),
    "rec2_T12":    dict(core_convs=2, n_cores=1,  trainT=12, seeds=[0, 1]),
    "untied2_T12": dict(core_convs=2, n_cores=12, trainT=12, seeds=[0, 1]),
}


@torch.no_grad()
def exact_match(pred_map, y):
    return (pred_map == y).all(dim=(1, 2)).float()


def main():
    steps = int(os.environ.get("STEPS", 2000)); Ntr = int(os.environ.get("NTRAIN", 11))
    bs = int(os.environ.get("BS", 64)); C = int(os.environ.get("C", 48))
    eval_Ns = [int(x) for x in os.environ.get("EVAL_NS", "9,15,21,27").split(",")]
    only = os.environ.get("ONLY")
    archs = {k: v for k, v in ARCHS.items() if (not only or k in only.split(","))}
    dev = get_device(os.environ.get("DEVICE"))
    task = Maze()
    path = "results/maze_arch/maze_arch.json"
    os.makedirs("results/maze_arch", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {}

    def train_one(p, seed):
        set_seed(seed); cc = p["core_convs"]; trainT = p["trainT"]
        m = MazeRecurrent(C=C, halt_sup_weight=0.3, core_convs=cc, n_cores=p["n_cores"]).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
        for step in range(steps + 1):
            x, y, pl = task.sample(bs, N=Ntr); x, y, pl = x.to(dev), y.to(dev), pl.to(dev)
            ht = (pl.float() / cc).ceil().clamp(1, trainT - 1).long()
            out = m(x, n_steps=trainT, y=y, halt_target=ht)
            opt.zero_grad(); out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval(); return m

    @torch.no_grad()
    def fixed_budget(m, cc):                              # the train-size (N=11) convergence step
        x, _, _ = task.sample(64, N=Ntr, seed=123); x = x.to(dev)
        SL = m(x.to(dev), n_steps=max(20, int(8 * Ntr / cc)))["step_logits"]
        return max(1, int(round(convergence_step(SL).float().mean().item())))

    @torch.no_grad()
    def eval_model(m, cc, N, fixedT):
        n = 96 if N <= 15 else 64
        evalT = max(50, int(7 * N / cc))
        x, y, pl = task.sample(n, N=N, seed=9999); x, y = x.to(dev), y.to(dev)
        SL = m(x, n_steps=evalT)["step_logits"]; HL = m(x, n_steps=evalT)["halt_logits"]
        ar = torch.arange(n, device=dev); dec = SL.argmax(2)
        em = (dec == y[:, None]).all(dim=(2, 3)).float()
        cs = convergence_step(SL)
        fired = torch.sigmoid(HL) > 0.5
        ls = torch.where(fired.any(1), fired.float().argmax(1), torch.full((n,), evalT - 1, device=dev, dtype=torch.long))
        modes = {"best": em.argmax(1), "convergence": cs, "learned": ls,
                 "fixed": torch.full((n,), min(fixedT, evalT) - 1, device=dev, dtype=torch.long)}
        res = {"conv_step": round(cs.float().mean().item(), 1), "path_len": round(pl.float().mean().item(), 1),
               "fixedT": fixedT, "evalT": evalT}
        for mode, st in modes.items():
            pm = dec[ar, st]
            res[mode] = {"exact": round(exact_match(pm, y).mean().item(), 3),
                         "iou": round(path_iou(pm, y).mean().item(), 3)}
        return res

    for name, p in archs.items():
        results.setdefault(name, {})
        for seed in p["seeds"]:
            if str(seed) in results[name]:
                print(f"  skip {name} seed{seed} (cached)", flush=True); continue
            t0 = time.time()
            m = train_one(p, seed)
            fb = fixed_budget(m, p["core_convs"])
            byN = {str(N): eval_model(m, p["core_convs"], N, fb) for N in eval_Ns}
            results[name][str(seed)] = byN
            json.dump(results, open(path, "w"), indent=2)                 # incremental save
            for N in eval_Ns:
                r = byN[str(N)]
                print(f"  {name} seed{seed} N={N:2d}: exact best={r['best']['exact']:.2f} learned={r['learned']['exact']:.2f} "
                      f"conv={r['convergence']['exact']:.2f} fixed{fb}={r['fixed']['exact']:.2f} | conv_step={r['conv_step']} (path~{r['path_len']})", flush=True)
            print(f"  -> {name} seed{seed} done ({time.time()-t0:.0f}s)\n", flush=True)

    # synthesis (means over completed seeds)
    def amean(name, N, mode):
        vals = [results[name][s][str(N)][mode]["exact"] for s in results.get(name, {})
                if str(N) in results[name][s]]
        return round(statistics.mean(vals), 3) if vals else None
    print("\n=== CEILING (best) exact-match, mean over seeds, by architecture × size ===")
    print("  arch         " + " ".join(f"N={N:<4d}" for N in eval_Ns) + "   (#seeds)")
    for name in archs:
        if results.get(name):
            row = " ".join(f"{amean(name,N,'best') or 0:.2f}" for N in eval_Ns)
            print(f"  {name:12s} {row}   ({len(results[name])})")
    print("\n=== halt-mode exact-match at N=15 & 21 (learned vs convergence vs fixed), mean over seeds ===")
    for name in archs:
        if results.get(name):
            for N in [x for x in (15, 21) if x in eval_Ns]:
                print(f"  {name:12s} N={N}: learned={amean(name,N,'learned')} convergence={amean(name,N,'convergence')} fixed={amean(name,N,'fixed')} best={amean(name,N,'best')}")
    print("\n=== TYING test (matched trainT=12): does tied extrapolate where untied runs out? ===")
    for N in eval_Ns:
        t = amean("rec2_T12", N, "best"); u = amean("untied2_T12", N, "best")
        cs = results.get("rec2_T12", {}).get("0", {}).get(str(N), {}).get("conv_step")
        print(f"  N={N} (conv_step~{cs}): tied rec2_T12={t}  untied2_T12={u}")
    print("saved", path)


if __name__ == "__main__":
    main()
