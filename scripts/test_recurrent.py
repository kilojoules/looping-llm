"""Unit checks for the recurrent-depth controller: shapes, finite loss, backward, telemetry,
both halting modes, truncated BPTT, and inference with extra loops."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.tasks.synthetic import get_task
from src.loops.recurrent import RecurrentDepth

torch.manual_seed(0)
dev = "cpu"
task = get_task("iterated_permutation", n_symbols=8, k_vocab=32)
cfg = ModelConfig(vocab_size=task.vocab_size, context_length=64, n_embed=64, n_head=4, inject="concat")


def run(halt, grad_horizon=None, T_max=6, override=None):
    m = RecurrentDepth(cfg, T_max=T_max, halt=halt, grad_horizon=grad_horizon).to(dev)
    b = task.sample(16, k_min=1, k_max=4, view="latent").to(dev)
    out = m(b.input_ids, targets=b.targets, readout_pos=b.readout_pos, n_steps_override=override)
    loss = out["loss"]
    loss.backward()
    gnorm = torch.norm(torch.stack([p.grad.norm() for p in m.parameters() if p.grad is not None]))
    al = out["answer_logits"]
    assert al.shape == (16, task.vocab_size), al.shape
    assert torch.isfinite(loss), loss
    return dict(
        halt=halt, gh=grad_horizon, T=override or T_max,
        loss=round(loss.item(), 3), task=round(out["task_loss"].item(), 3),
        n_steps=round(out["n_steps"], 2), gnorm=round(gnorm.item(), 3),
        halt_step_mean=round(out["halt_step"].float().mean().item(), 2),
        keys=sorted(out.keys()),
    )


print("pondernet      :", run("pondernet"))
print("pondernet gh=2 :", run("pondernet", grad_horizon=2))
print("pondernet gh=1 :", run("pondernet", grad_horizon=1))
print("act            :", run("act"))
print("pondernet T->12:", run("pondernet", override=12), "(inference with extra loops)")
print("OK")
