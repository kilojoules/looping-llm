"""Smoke test: base architecture + task plumbing learn on MPS."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params, human
from src.tasks.synthetic import get_task
from src.models.base_transformer import VanillaTransformer


def readout_acc(out, b, dev):
    ar = torch.arange(len(b), device=dev)
    pred = out["logits"][ar, b.readout_pos].argmax(-1)
    return (pred == b.answer).float().mean().item()


def main():
    set_seed(0)
    dev = get_device()
    task = get_task("iterated_permutation", n_symbols=12, k_vocab=32)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=64, n_embed=128, n_head=8, n_blocks=6)
    model = VanillaTransformer(cfg).to(dev)
    print(f"device={dev}  params={human(count_params(model))}  vocab={task.vocab_size}")

    # quick view sanity
    for v in ("latent", "refine", "cot"):
        b = task.sample(4, k_min=1, k_max=4, view=v)
        print(f"  view={v:7s} input{tuple(b.input_ids.shape)} answer={b.answer.tolist()}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(401):
        b = task.sample(256, k_min=1, k_max=4, view="latent").to(dev)
        out = model(b.input_ids, b.targets)
        opt.zero_grad(); out["loss"].backward(); opt.step()
        if step % 80 == 0:
            print(f"  step {step:4d}  loss {out['loss'].item():.4f}  acc {readout_acc(out, b, dev):.3f}")

    # generalization peek: same model on k=6,7,8 (unseen depth)
    with torch.no_grad():
        bg = task.sample(512, ks=torch.full((512,), 7), view="latent").to(dev)
        og = model(bg.input_ids)
        print(f"  [unseen k=7] acc {readout_acc(og, bg, dev):.3f}")


if __name__ == "__main__":
    main()
