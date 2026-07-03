"""Definitive matrix (overnight, MPS): 3 benchmarks x key configs x 3 seeds.

Goal: a definitive, multi-benchmark, multi-seed claim — "computation extrapolates, control does not,
and standard halting fixes fail for supervision-linked reasons" — PLUS the attempted fix (functional/
extrapolation-safe gate encoding). Each run is saved incrementally to results/definitive/<key>.json and
SKIPPED if already present, so the batch is resumable after interruption.

Benchmarks (all depth-bound; run at WIDE difficulty to escape the small-k shortcut regime):
  iterperm : iterated_permutation S=12 single-cycle (period 12 -> test k<=11), has CoT view + hop token
  s5       : perm_composition S_5 (non-solvable, NO periodicity) train n<=8 test n<=16, no difficulty token
  parity   : prefix-parity, train n<=10 test n<=20, boolean accumulation (structurally different)

Configs per benchmark:
  vanilla              fixed-depth baseline (depth wall)                      [D2]
  cot                  scratchpad (iterperm only)                            [D2]
  rec_learned          deep-sup + halt-sup, LEARNED (categorical) gate       [D2,D3,D4,D5 + oracle]
  rec_functional       deep-sup + halt-sup, FUNCTIONAL gate (THE FIX)        [does halting generalize?]
  rec_anytime          deep-sup + anytime loss, no halt-sup (D6 isolation)   [anytime corrupts computation?]

Env: SEEDS=0,1,2  STEPS_MULT=1.0  TASKS=iterperm,s5,parity
"""
import sys, os, json, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.models.base_transformer import VanillaTransformer
from src.loops.recurrent import RecurrentDepth
from src.loops.cot import CoT
from src.train.trainer import train, evaluate
from src.probes import latent_probe

OUT = "results/definitive"
os.makedirs(OUT, exist_ok=True)

# per-benchmark spec
BENCH = {
    "iterperm": dict(task=("iterated_permutation", dict(n_symbols=12, k_vocab=32, cycle_type="single")),
                     k_target=8, eval_ks=list(range(1, 12)), steps=3000, T_max=10, has_cot=True,
                     hop_signal=True),
    "s5":       dict(task=("perm_composition", dict(n_elem=5, k_vocab=32)),
                     k_target=8, eval_ks=list(range(1, 17)), steps=4000, T_max=10, has_cot=False,
                     hop_signal=False),
    "parity":   dict(task=("parity", dict(n_max=24, k_vocab=32)),
                     k_target=10, eval_ks=list(range(1, 21)), steps=3000, T_max=12, has_cot=False,
                     hop_signal=False),
}


def rec_kwargs(kind, spec):
    base = dict(T_max=spec["T_max"], halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
                gate_hop_signal=spec["hop_signal"])
    if kind == "rec_learned":
        return dict(base, deep_sup_weight=1.0, halt_sup_weight=0.5, gate_encoding="learned")
    if kind == "rec_functional":
        return dict(base, deep_sup_weight=1.0, halt_sup_weight=0.5, gate_encoding="functional")
    if kind == "rec_struct":
        return dict(base, deep_sup_weight=1.0, halt_sup_weight=0.2, gate_encoding="structural")
    if kind == "rec_anytime":
        return dict(base, deep_sup_weight=1.0, halt_sup_weight=0.0, anytime_loss=True, gate_encoding="learned")
    raise ValueError(kind)


def run_one(bench, cfg_name, spec, task, cfg, dev, steps, seed, infer):
    key = f"{bench}__{cfg_name}__seed{seed}"
    path = f"{OUT}/{key}.json"
    if os.path.exists(path):
        return json.load(open(path)), True
    set_seed(seed)
    is_rec = cfg_name.startswith("rec_")
    if cfg_name == "vanilla":
        model, view, ov = VanillaTransformer(cfg), "latent", None
    elif cfg_name == "cot":
        model, view, ov = CoT(cfg, think_id=task.THINK, ans_id=task.ANS, pad_id=task.PAD), "cot", None
    else:
        model, view, ov = RecurrentDepth(cfg, **rec_kwargs(cfg_name, spec)), "latent", infer
    t0 = time.time()
    train(model, task, view=view, steps=steps, bs=256, lr=1e-3, k_target=spec["k_target"],
          curriculum_frac=0.5, eval_every=steps, eval_ks=(1, spec["k_target"]), device=dev, seed=seed,
          log=lambda s: None)
    ev = evaluate(model, task, dev, spec["eval_ks"], view=view, n=1024, n_steps_override=ov)
    res = {"bench": bench, "config": cfg_name, "seed": seed, "params": count_params(model),
           "acc": {k: ev[k]["acc"] for k in spec["eval_ks"]},
           "steps": {k: ev[k]["steps"] for k in spec["eval_ks"]}, "wall_s": round(time.time() - t0)}
    if is_rec:
        ps = latent_probe.perstep_accuracy(model, task, dev, spec["eval_ks"], n_steps_override=infer)
        res["oracle"] = {k: ps[k]["oracle_k_acc"] for k in spec["eval_ks"]}
        pr = latent_probe.run_probes(model, task, dev, tuple(range(1, spec["k_target"] + 1)),
                                     n=512, n_steps_override=infer)
        res["probe_partial"] = pr["intermediate_probe"]["partial_s_t_at_step_t"]
    json.dump(res, open(path, "w"), indent=2)
    return res, False


def main():
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
    smult = float(os.environ.get("STEPS_MULT", "1.0"))
    benches = os.environ.get("TASKS", "iterperm,s5,parity").split(",")
    dev = get_device()
    print(f"definitive matrix | seeds={seeds} tasks={benches} device={dev}", flush=True)
    t_start = time.time()
    for bench in benches:
        spec = BENCH[bench]
        tname, tkw = spec["task"]
        task = get_task(tname, **tkw)
        ctx = max(spec["eval_ks"]) * 2 + 40
        cfg = ModelConfig(vocab_size=task.vocab_size, context_length=ctx, n_embed=128, n_head=8,
                          n_blocks=6, inject="add", core_width=2)
        steps = int(spec["steps"] * smult)
        infer = max(spec["eval_ks"]) + 6
        configs = (["vanilla", "rec_learned", "rec_functional", "rec_struct", "rec_anytime"]
                   + (["cot"] if spec["has_cot"] else []))
        for cfg_name in configs:
            for seed in seeds:
                try:
                    res, cached = run_one(bench, cfg_name, spec, task, cfg, dev, steps, seed, infer)
                    tag = "cache" if cached else f"{res['wall_s']}s"
                    acc = {int(k): v for k, v in res["acc"].items()}   # JSON reload makes keys str
                    tr = round(float(np.mean([acc[k] for k in range(1, spec["k_target"] + 1)])), 3)
                    un = round(float(np.mean([acc[k] for k in spec["eval_ks"] if k > spec["k_target"]])), 3)
                    extra = ""
                    if "oracle" in res:
                        orc = {int(k): v for k, v in res["oracle"].items()}
                        un_o = round(float(np.mean([orc[k] for k in spec["eval_ks"] if k > spec["k_target"]])), 3)
                        extra = f" | unseen oracle={un_o}"
                    print(f"  [{bench}/{cfg_name}/s{seed} {tag}] trained={tr} unseen={un}{extra}", flush=True)
                except Exception:
                    print(f"  [{bench}/{cfg_name}/s{seed}] FAILED\n{traceback.format_exc()}", flush=True)
    print(f"\nDONE in {round((time.time()-t_start)/60)} min. Results in {OUT}/", flush=True)


if __name__ == "__main__":
    main()
