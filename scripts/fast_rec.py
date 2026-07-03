"""Fast, sharp localization of the recurrent learnability bug on k=1 (S=8), cw=2, short runs.
Reports oracle@1 (read true step) AND learned-halt. T_max=1 reduces the model to a vanilla-equiv
single forward — if that fails, the CoreBlock/injection is buggy; if it passes, the bug is the
multi-step / halting machinery."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.loops.recurrent import RecurrentDepth
from src.train.trainer import train
from src.probes import latent_probe

S = 8; STEPS = 500
dev = get_device()
task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")


def run(tag, T_max, **kw):
    set_seed(0)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8,
                      inject=kw.pop("inject", "concat"), core_width=2)
    m = RecurrentDepth(cfg, T_max=T_max, halt="pondernet", lambda_p=0.3, ponder_weight=0.01, **kw)
    t0 = time.time()
    train(m, task, view="latent", steps=STEPS, bs=256, lr=1e-3, k_target=1, curriculum_frac=0.0,
          eval_every=STEPS, eval_ks=(1,), device=dev, seed=0, log=lambda s: None)
    ps = latent_probe.perstep_accuracy(m, task, dev, (1,), n_steps_override=max(T_max, 2))
    print(f"  {tag:32s} L={ps[1]['learned_halt_acc']} O={ps[1]['oracle_k_acc']} "
          f"best={ps[1]['best_step']} perstep={ps[1]['perstep']}  ({time.time()-t0:.0f}s)", flush=True)


print(f"S={S} steps={STEPS} cw=2 k=1-only")
run("Tmax1 deep0 (vanilla-equiv)", 1, deep_sup_weight=0.0, halt_sup_weight=0.0)
run("Tmax1 deep1", 1, deep_sup_weight=1.0, halt_sup_weight=0.0)
run("Tmax3 deep1 haltsup0", 3, deep_sup_weight=1.0, halt_sup_weight=0.0)
run("Tmax3 deep1 haltsup0.5", 3, deep_sup_weight=1.0, halt_sup_weight=0.5)
run("Tmax3 deep1 add init0", 3, deep_sup_weight=1.0, halt_sup_weight=0.0, inject="add", init="zero")
print("done")
