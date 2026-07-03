"""Position-indexed anchor density — is D2's "one anchor suffices" a property of operator-REUSE?

D2: on iterated_permutation a single intermediate anchor (+ endpoint) pins the whole reusable operator,
because weight-tying applies the SAME map every step. Here we run the same supervision-density sweep on a
matched-cardinality POSITION-INDEXED twin (posidx_perm: step t applies a DIFFERENT permutation sigma_t),
where there is no single operator to pin. Prediction: iperm keeps deep_first ~= deep_all; posidx needs
DENSE anchors (deep_first collapses) because each step's map must be learned separately. Readout: in-dist
oracle@k and the s_t probe DIAGONAL (localized collapse at unanchored steps).

Env: STEPS=3000 SEEDS=0,1 S=6 KTARGET=5 BS=256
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
    steps = int(os.environ.get("STEPS", 3000)); S = int(os.environ.get("S", 6))
    kt = int(os.environ.get("KTARGET", 5)); bs = int(os.environ.get("BS", 256))
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
    dev = get_device(os.environ.get("DEVICE"))
    indist = tuple(range(1, kt + 1))
    tasks = {
        "iperm(reuse)": get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single"),
        "posidx(indexed)": get_task("posidx_perm", n_symbols=S, k_vocab=32, n_steps=kt + 1),
    }
    base = dict(T_max=8, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, halt_sup_weight=0.5, init="zero")
    DENS = {
        "deep_all":   dict(deep_sup_weight=1.0, deep_sup_steps="all"),
        "deep_every2": dict(deep_sup_weight=1.0, deep_sup_steps="every2", deep_sup_keep_answer_step=True),
        "deep_first": dict(deep_sup_weight=1.0, deep_sup_steps="first", deep_sup_keep_answer_step=True),
        "deep_last":  dict(deep_sup_weight=1.0, deep_sup_steps="last"),
    }

    def fit(task, dens, seed):
        set_seed(seed)
        cfg = ModelConfig(vocab_size=task.vocab_size, context_length=256, n_embed=128, n_head=8,
                          n_blocks=6, inject="add", core_width=2)
        kw = dict(base); kw.update(dens)
        m = build_model("recurrent", cfg, task=task, **kw)
        train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=kt, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
        m.eval()
        ps = latent_probe.perstep_accuracy(m, task, dev, indist, n_steps_override=10)
        oracle = round(statistics.mean(ps[k]["oracle_k_acc"] for k in indist), 3)
        try:
            tr = latent_probe.collect_traces(m, task, dev, indist, n_steps_override=10)
            diag = latent_probe.intermediate_probe(tr)["partial_s_t_at_step_t"]
            vals = [v for v in (diag.values() if isinstance(diag, dict) else diag) if isinstance(v, (int, float))]
            probe = round(statistics.mean(vals[:kt]), 3)
        except Exception:
            probe = None
        return oracle, probe

    results = {"meta": {"S": S, "k_target": kt, "seeds": seeds, "steps": steps}}
    for tname, task in tasks.items():
        print(f"\n=== {tname} (S={S}, k<={kt}) ===", flush=True)
        results[tname] = {}
        for dname, dens in DENS.items():
            os_, ps_ = [], []
            for seed in seeds:
                o, p = fit(task, dens, seed)
                os_.append(o); ps_.append(p if p is not None else 0.0)
            agg = dict(oracle=round(statistics.mean(os_), 3), probe=round(statistics.mean(ps_), 3))
            results[tname][dname] = agg
            print(f"  {dname:11s}: in-dist oracle={agg['oracle']:.3f}  probe={agg['probe']:.3f}", flush=True)

    os.makedirs("results/posidx", exist_ok=True)
    json.dump(results, open("results/posidx/posidx.json", "w"), indent=2)
    print("\n=== one-anchor (deep_first) vs full (deep_all) — does sparse anchoring survive? ===")
    for tname in tasks:
        a = results[tname]["deep_all"]["oracle"]; f = results[tname]["deep_first"]["oracle"]
        keep = "survives (one anchor ~ full)" if a > 0.7 and f > 0.7 * a else \
               ("INCONCLUSIVE (deep_all didn't crystallize)" if a <= 0.7 else "BREAKS (deep_first << deep_all)")
        print(f"  {tname:16s}: deep_all={a:.2f}  deep_first={f:.2f}  ->  {keep}")
    print("  Expectation: iperm survives (operator-reuse); posidx breaks (each step a different map).")
    print("saved results/posidx/posidx.json")


if __name__ == "__main__":
    main()
