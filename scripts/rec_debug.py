"""Isolate the recurrent machinery on the easy k=1 (then k<=3) setting, reporting ORACLE per-step
accuracy (read at the true step) to separate iteration ability from halting. Ablates the
recurrent-specific knobs: injection mode, init, halt supervision."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.loops.recurrent import RecurrentDepth
from src.train.trainer import train
from src.probes import latent_probe

S = int(os.environ.get("S", 8))
STEPS = int(os.environ.get("STEPS", 800))
KT = int(os.environ.get("KTARGET", 1))
dev = get_device()
task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
eval_ks = tuple(range(1, KT + 1)) if KT > 1 else (1,)


def run(tag, **kw):
    set_seed(0)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8,
                      inject=kw.pop("inject", "concat"), core_width=kw.pop("cw", 4))
    m = RecurrentDepth(cfg, T_max=4, halt="pondernet", lambda_p=0.3, ponder_weight=0.01, **kw)
    train(m, task, view="latent", steps=STEPS, bs=256, lr=1e-3, k_target=KT,
          curriculum_frac=0.3, eval_every=STEPS, eval_ks=eval_ks, device=dev, seed=0, log=lambda s: None)
    ps = latent_probe.perstep_accuracy(m, task, dev, eval_ks, n_steps_override=6)
    out = {k: dict(learned=ps[k]["learned_halt_acc"], oracle=ps[k]["oracle_k_acc"],
                   best=ps[k]["best_step"], perstep=ps[k]["perstep"]) for k in eval_ks}
    print(f"  {tag:34s} " + "  ".join(f"k{k}:L{out[k]['learned']}/O{out[k]['oracle']}/b{out[k]['best']}" for k in eval_ks), flush=True)
    if KT == 1:
        print(f"        perstep k=1: {out[1]['perstep']}", flush=True)
    return out


print(f"S={S} steps={STEPS} k_target={KT}  (L=learned-halt acc, O=oracle@k acc, b=best step)")
run("cw4 concat random deep+haltsup", cw=4, inject="concat", init="random", deep_sup_weight=1.0, halt_sup_weight=0.5)
run("cw4 concat random deep ONLY  ", cw=4, inject="concat", init="random", deep_sup_weight=1.0, halt_sup_weight=0.0)
run("cw4 add    zero   deep ONLY  ", cw=4, inject="add", init="zero", deep_sup_weight=1.0, halt_sup_weight=0.0)
run("cw2 concat random deep ONLY  ", cw=2, inject="concat", init="random", deep_sup_weight=1.0, halt_sup_weight=0.0)
print("done")
