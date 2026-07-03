"""Diagnostic: can a sufficiently deep vanilla model learn iterated_permutation, and how does
accuracy break down per hop-count k (incl. unseen k)? Establishes the task is a clean testbed."""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params, human
from src.tasks.synthetic import get_task
from src.models.base_transformer import VanillaTransformer


def evaluate(model, task, dev, ks_list, n=512):
    model.eval(); accs = {}
    with torch.no_grad():
        for k in ks_list:
            b = task.sample(n, ks=torch.full((n,), k), view="latent").to(dev)
            out = model(b.input_ids)
            ar = torch.arange(n, device=dev)
            pred = out["logits"][ar, b.readout_pos].argmax(-1)
            accs[k] = round((pred == b.answer).float().mean().item(), 2)
    model.train(); return accs


def main():
    S = int(os.environ.get("S", 12))
    n_blocks = int(os.environ.get("NB", 6))
    steps = int(os.environ.get("STEPS", 2000))
    lr = float(os.environ.get("LR", 1e-3))
    kmax = int(os.environ.get("KMAX", 4))
    bs = int(os.environ.get("BS", 256))

    set_seed(0); dev = get_device()
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32)
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=64, n_embed=128, n_head=8, n_blocks=n_blocks)
    model = VanillaTransformer(cfg).to(dev)
    print(f"S={S} blocks={n_blocks} params={human(count_params(model))} steps={steps} lr={lr} kmax={kmax}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    t0 = time.time()
    for step in range(steps + 1):
        b = task.sample(bs, k_min=1, k_max=kmax, view="latent").to(dev)
        out = model(b.input_ids, b.targets)
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            accs = evaluate(model, task, dev, [1, 2, 3, 4, 5, 6, 8])
            print(f"step {step:5d}  loss {out['loss'].item():.3f}  {accs}  ({time.time()-t0:.0f}s)")
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
