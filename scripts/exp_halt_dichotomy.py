"""THE HALTING DICHOTOMY: adaptive halting extrapolates iff termination is CONTENT-DETECTABLE.

The control-wall is the program's most-replicated finding (every learned halt fails OOD). This isolates
its *shape*: is the wall universal, or only the count-defined corner? We cross TASK-TYPE × GATE-TYPE:

  TASK-TYPE
    iterperm  (count-defined):     stop at EXACTLY k hops; k is HANDED to you as a categorical token;
                                   every step's state is a valid permutation -> arrival is NOT in content.
    until_sink (content-detectable): chase to an absorbing sink; path length L is HIDDEN; the right stop
                                   is "the state stopped changing" -> arrival IS in content.
  GATE-TYPE (same core, gate detached, same halt-sup; only the gate's INPUT FEATURES differ)
    learned : categorical step-embedding (+ hop token on iterperm) -> a learned function of depth (OOD rows).
    content : reads ONLY the latent the operator produces (no step index, no hop) -> operator-produced,
              position-free by construction; informative ONLY if arrival is content-detectable.
    convergence : parameter-free content rule (halt when argmax(s_t)==argmax(s_{t-1})).

PREDICTION (the resolution of the open problem):
  until_sink: content & convergence PLATEAU out-of-distribution; the categorical learned gate COLLAPSES.
  iterperm:   the content gate fails EVEN IN-DISTRIBUTION (content carries no "k hops done" signal);
              the learned gate is fine in-dist then collapses OOD; NOTHING extrapolates -> only oracle.
  => the wall is the COUNT-DEFINED corner; content-detectable termination escapes it.

Env: SEEDS=0,1,2 STEPS_ITER=4000 STEPS_SINK=3000  [ONLY=iterperm|sink to restrict]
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


@torch.no_grad()
def convergence_halt(step_logits):
    """Parameter-free content rule: halt at first t>=2 whose decoded state == previous step's."""
    dec = step_logits.argmax(-1)                                   # (B, T)
    B, T = dec.shape
    same = dec[:, 1:] == dec[:, :-1]
    has = same.any(1)
    first = torch.where(has, same.float().argmax(1) + 1, torch.full((B,), T - 1, device=dec.device, dtype=torch.long))
    ar = torch.arange(B, device=dec.device)
    return dec[ar, first], (first + 1)


TASKS = {
    "iterperm": dict(task_name="iterated_permutation", kw=dict(n_symbols=16, k_vocab=32, cycle_type="single"),
                     ctx=80, k_target=6, test_ks=list(range(1, 12)), learned_hop=True, steps_env="STEPS_ITER",
                     steps_default=4000, kind="count-defined"),
    "sink":     dict(task_name="until_sink", kw=dict(n_symbols=12, k_vocab=32),
                     ctx=32, k_target=5, test_ks=list(range(1, 12)), learned_hop=False, steps_env="STEPS_SINK",
                     steps_default=3000, kind="content-detectable"),
}
T_MAX = 8
INFER = 14


def train_model(tcfg, gate_encoding, learned_hop, steps, seed, dev):
    set_seed(seed)
    task = get_task(tcfg["task_name"], **tcfg["kw"])
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=tcfg["ctx"], n_embed=128, n_head=8,
                      inject="add", core_width=2)
    # content gate never gets a hop token; learned gate gets one only where the task hands out k (iterperm)
    hop = learned_hop if gate_encoding == "learned" else False
    m = RecurrentDepth(cfg, T_max=T_MAX, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
                       deep_sup_weight=1.0, halt_sup_weight=0.5, gate_encoding=gate_encoding, gate_hop_signal=hop)
    train(m, task, view="latent", steps=steps, bs=256, lr=1e-3, k_target=tcfg["k_target"], curriculum_frac=0.5,
          eval_every=steps, eval_ks=(1, tcfg["k_target"]), device=dev, seed=seed, log=lambda s: None)
    m.eval()
    return m, task


@torch.no_grad()
def eval_rule(m, task, k, dev):
    b = task.sample(512, ks=torch.full((512,), k), view="latent", seed=700 + k).to(dev)
    out = m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty, n_steps_override=INFER)
    SL = out["step_logits"]
    learned = (out["answer_logits"].argmax(-1) == b.answer).float().mean().item()
    cp, _ = convergence_halt(SL)
    conv = (cp == b.answer).float().mean().item()
    oracle = (SL[:, -1].argmax(-1) == b.answer).float().mean().item()
    halt_step = round(float(out["halt_step"].float().mean()), 2)
    return dict(gate=round(learned, 3), convergence=round(conv, 3), oracle=round(oracle, 3), halt_step=halt_step)


def main():
    only = os.environ.get("ONLY")
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
    dev = get_device()
    path = "results/halt_dichotomy/halt_dichotomy.json"
    os.makedirs("results/halt_dichotomy", exist_ok=True)
    results = json.load(open(path)) if os.path.exists(path) else {}

    for tname, tcfg in TASKS.items():
        if only and tname not in only.split(","):
            continue
        steps = int(os.environ.get(tcfg["steps_env"], tcfg["steps_default"]))
        results.setdefault(tname, {"kind": tcfg["kind"], "k_target": tcfg["k_target"], "per_seed": {}})
        for seed in seeds:
            sk = str(seed)
            if sk in results[tname]["per_seed"]:
                print(f"  skip {tname} seed{seed} (cached)", flush=True); continue
            print(f"\n== {tname} ({tcfg['kind']}) seed{seed}: train<= {tcfg['k_target']}, test {tcfg['test_ks'][0]}..{tcfg['test_ks'][-1]} ==", flush=True)
            m_learn, task = train_model(tcfg, "learned", tcfg["learned_hop"], steps, seed, dev)
            m_cont, _ = train_model(tcfg, "content", tcfg["learned_hop"], steps, seed, dev)
            rows = {}
            for k in tcfg["test_ks"]:
                rl = eval_rule(m_learn, task, k, dev)          # learned-gate + convergence + oracle (shared core)
                rc = eval_rule(m_cont, task, k, dev)           # content-gate
                rows[str(k)] = dict(learned=rl["gate"], content=rc["gate"], convergence=rl["convergence"],
                                    oracle=rl["oracle"], hs_learned=rl["halt_step"], hs_content=rc["halt_step"])
                tag = "train " if k <= tcfg["k_target"] else "UNSEEN"
                print(f"  k={k:2d} [{tag}] learned={rows[str(k)]['learned']:.2f} content={rows[str(k)]['content']:.2f} "
                      f"conv={rows[str(k)]['convergence']:.2f} oracle={rows[str(k)]['oracle']:.2f}", flush=True)
            results[tname]["per_seed"][sk] = rows
            json.dump(results, open(path, "w"), indent=2)       # incremental save

    # synthesis: in-dist vs OOD mean per rule per task
    print("\n=== HALTING DICHOTOMY: in-distribution vs out-of-distribution mean accuracy ===")
    print(f"  {'task (kind)':28s} {'split':7s} {'learned':>8s} {'content':>8s} {'converg':>8s} {'oracle':>8s}")
    for tname, tcfg in TASKS.items():
        if tname not in results or not results[tname]["per_seed"]:
            continue
        kt = results[tname]["k_target"]; ps = results[tname]["per_seed"]
        def mean(rule, split):
            vals = [r[rule] for s in ps for kk, r in ps[s].items()
                    if (int(kk) <= kt) == (split == "in")]
            return round(float(np.mean(vals)), 3) if vals else None
        for split, lab in (("in", "in-dist"), ("ood", "UNSEEN")):
            print(f"  {tname+' ('+results[tname]['kind']+')':28s} {lab:7s} "
                  f"{mean('learned',split) or 0:8.3f} {mean('content',split) or 0:8.3f} "
                  f"{mean('convergence',split) or 0:8.3f} {mean('oracle',split) or 0:8.3f}  ({len(ps)} seeds)")
    print("saved", path)


if __name__ == "__main__":
    main()
