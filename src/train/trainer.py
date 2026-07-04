"""Unified training loop + evaluation for every variant.

Curriculum over difficulty k (grow 1 -> k_target over the first `curriculum_frac` of training)
helps every variant equally and is the standard recipe for these depth-bound tasks.
Eval reports per-k exact-match accuracy and the compute actually used (n_steps) per k, which is
what the adaptive-compute and generalization analyses read.
"""
from __future__ import annotations
import math
import time
import torch

from src.utils import set_seed


def cosine_warmup(step, steps, warmup):
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def k_curriculum(step, steps, k_target, frac):
    if frac <= 0:
        return k_target
    prog = min(1.0, step / (frac * steps))
    return 1 + int(round((k_target - 1) * prog))


@torch.no_grad()
def evaluate(model, task, device, eval_ks, view="latent", n=512, n_steps_override=None, seed=12345):
    was_training = model.training
    model.eval()
    is_cot = view == "cot" and hasattr(model, "generate_answer") and hasattr(task, "table_len")
    res = {}
    for k in eval_ks:
        b = task.sample(n, ks=torch.full((n,), k), view=view, seed=seed + k).to(device)
        if is_cot:
            prompt = b.input_ids[:, : 5 + task.table_len]          # up to and incl. THINK
            pred, emitted = model.generate_answer(prompt, max_new=task.k_vocab + 2)
            steps = float(emitted.float().mean())
        else:
            out = model(b.input_ids, readout_pos=b.readout_pos, n_steps_override=n_steps_override,
                        difficulty=b.difficulty)   # difficulty: used by the functional gate at eval
            pred = out["answer_logits"].argmax(-1)
            spe = out.get("steps_per_example")
            steps = float(spe.float().mean()) if spe is not None else float(out.get("n_steps", 0.0))
        acc = (pred == b.answer).float().mean().item()
        res[k] = {"acc": round(acc, 3), "steps": round(steps, 2)}
    if was_training:
        model.train()
    return res


def train(model, task, *, view="latent", steps=3000, bs=256, lr=1e-3, k_target=6,
          curriculum_frac=0.5, warmup=100, eval_every=300, eval_ks=(1, 2, 4, 6, 8),
          device="cpu", weight_decay=0.01, grad_clip=1.0, seed=0, log=print, eval_override=None,
          train_n_steps_fn=None, eval_n=512):
    # train_n_steps_fn(step, kcur) -> int loop count for this batch (Huginn-style variable-depth
    # training). None => the model's default T_max (fixed depth).
    set_seed(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_warmup(s, steps, warmup))
    hist = []
    t0 = time.time()
    for step in range(steps + 1):
        kcur = k_curriculum(step, steps, k_target, curriculum_frac)
        b = task.sample(bs, k_min=1, k_max=kcur, view=view).to(device)
        nso = train_n_steps_fn(step, kcur) if train_n_steps_fn is not None else None
        out = model(b.input_ids, targets=b.targets, readout_pos=b.readout_pos,
                    trajectory=b.trajectory, difficulty=b.difficulty,
                    **({"n_steps_override": nso} if nso is not None else {}))
        loss = out["loss"]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()
        if step % eval_every == 0:
            ev = evaluate(model, task, device, eval_ks, view, n=eval_n, n_steps_override=eval_override)
            row = {"step": step, "loss": round(loss.item(), 3), "kcur": kcur,
                   "task_loss": round(float(out.get("task_loss", loss).detach().item()), 3), "eval": ev}
            hist.append(row)
            accs = {k: ev[k]["acc"] for k in eval_ks}
            stp = {k: ev[k]["steps"] for k in eval_ks}
            log(f"step {step:5d} loss {row['loss']:.3f} kcur={kcur} acc {accs} steps {stp} ({time.time()-t0:.0f}s)")
    return hist, model
