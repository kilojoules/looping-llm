"""Capacity diagnostic: how many layers does ONE induction hop (k=1) need?
Tests vanilla depth and recurrent core_width on k=1-only, to set the per-loop-step depth floor."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.models.base_transformer import VanillaTransformer
from src.loops.recurrent import RecurrentDepth
from src.train.trainer import train, evaluate

S = int(os.environ.get("S", 8))
STEPS = int(os.environ.get("STEPS", 700))
dev = get_device()
task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")


def run(tag, model):
    set_seed(0)
    train(model, task, view="latent", steps=STEPS, bs=256, lr=1e-3, k_target=1,
          curriculum_frac=0.0, eval_every=STEPS, eval_ks=(1,), device=dev, seed=0, log=lambda s: None)
    acc = evaluate(model, task, dev, (1,), view="latent", n=1024, n_steps_override=8)[1]["acc"]
    print(f"  {tag:24s} k=1 acc = {acc}", flush=True)
    return acc


print(f"S={S} steps={STEPS} (k=1 only)")
print("VANILLA depth:")
for nb in [2, 3, 4, 6]:
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8, n_blocks=nb)
    run(f"vanilla n_blocks={nb}", VanillaTransformer(cfg))

print("RECURRENT core_width (deep+halt sup, T_max=4):")
for cw in [2, 4]:
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=80, n_embed=128, n_head=8,
                      inject="concat", core_width=cw)
    m = RecurrentDepth(cfg, T_max=4, halt="pondernet", lambda_p=0.3, ponder_weight=0.01,
                       deep_sup_weight=1.0, halt_sup_weight=0.5)
    run(f"recurrent cw={cw}", m)
print("done")
