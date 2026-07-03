"""Aggregate the definitive matrix (results/definitive/*.json) into summary tables + figures.

Produces, per benchmark: a config x metric table (trained-k / unseen-k mean accuracy, and for
recurrent configs the oracle generalization), and the headline contrasts:
  - D4: oracle (computation) vs learned-halt (control) on unseen k
  - D6: rec_anytime oracle vs rec_learned oracle (does anytime corrupt computation?)
  - fix: rec_functional / rec_struct unseen-k vs rec_learned (did either fix generalize?)
Run after (or during) the matrix; tolerates missing runs.
"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

IN = "results/definitive"
KT = {"iterperm": 8, "s5": 8, "parity": 10}     # train k_target per benchmark
ORDER = ["vanilla", "cot", "rec_learned", "rec_functional", "rec_struct", "rec_anytime"]


def load():
    runs = {}
    for f in glob.glob(f"{IN}/*.json"):
        d = json.load(open(f))
        d["acc"] = {int(k): v for k, v in d["acc"].items()}
        if "oracle" in d:
            d["oracle"] = {int(k): v for k, v in d["oracle"].items()}
        runs.setdefault((d["bench"], d["config"]), []).append(d)
    return runs


def mean_over(seeds, field, ks):
    vals = []
    for d in seeds:
        if field in d:
            vals.append(np.mean([d[field][k] for k in ks if k in d[field]]))
    return (round(float(np.mean(vals)), 3), round(float(np.std(vals)), 3), len(vals)) if vals else (None, None, 0)


def main():
    runs = load()
    benches = sorted({b for (b, _) in runs})
    out = []
    for b in benches:
        kt = KT[b]
        ks_all = sorted({k for (bb, _), seeds in runs.items() if bb == b for d in seeds for k in d["acc"]})
        tr_ks = [k for k in ks_all if k <= kt]
        un_ks = [k for k in ks_all if k > kt]
        out.append(f"\n### {b}  (train k<={kt}; seeds report mean±std)\n")
        out.append("| config | trained acc | unseen acc | unseen oracle | n |")
        out.append("|---|---|---|---|---|")
        for cfg in ORDER:
            seeds = runs.get((b, cfg))
            if not seeds:
                continue
            tr = mean_over(seeds, "acc", tr_ks)
            un = mean_over(seeds, "acc", un_ks)
            oc = mean_over(seeds, "oracle", un_ks)
            ocs = f"{oc[0]}±{oc[1]}" if oc[0] is not None else "—"
            out.append(f"| {cfg} | {tr[0]}±{tr[1]} | {un[0]}±{un[1]} | {ocs} | {tr[2]} |")
        # headline contrasts
        rl = runs.get((b, "rec_learned"))
        if rl:
            o = mean_over(rl, "oracle", un_ks); l = mean_over(rl, "acc", un_ks)
            out.append(f"\n**D4 ({b}):** unseen oracle(computation)={o[0]} vs learned-halt(control)={l[0]}"
                       f" → {'computation extrapolates, control does not' if (o[0] or 0) - (l[0] or 0) > 0.3 else 'inconclusive'}")
        ra = runs.get((b, "rec_anytime"))
        if rl and ra:
            o_rl = mean_over(rl, "oracle", tr_ks)[0]; o_ra = mean_over(ra, "oracle", tr_ks)[0]
            out.append(f"**D6 ({b}):** trained oracle rec_learned={o_rl} vs rec_anytime={o_ra}"
                       f" → {'anytime corrupts computation' if (o_rl or 0) - (o_ra or 0) > 0.2 else 'no clear corruption'}")
    text = "\n".join(out)
    print(text)
    os.makedirs("results/definitive", exist_ok=True)
    open("results/definitive/SUMMARY.md", "w").write("# Definitive matrix summary\n" + text + "\n")
    print(f"\n[{sum(len(v) for v in runs.values())} runs across {len(benches)} benchmarks] -> results/definitive/SUMMARY.md")


if __name__ == "__main__":
    main()
