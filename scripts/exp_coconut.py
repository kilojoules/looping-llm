"""B — CoT x latent loops (Coconut): redundancy vs complementarity.

Strided CoT: emit only every `stride`-th hop, so each emitted token requires `stride` hops of
computation from its predecessor. The fixed per-token trunk is deliberately shallow (n_blocks=2),
so bridging a stride-hop gap needs extra depth — supplied by Coconut-style latent loops between
tokens. Question: can latent reasoning SUBSTITUTE for emitted reasoning tokens?

Configs (stride, latent_loops):
  (1, 0)  full CoT, 1 hop/token        — baseline (k tokens)
  (3, 0)  sparse CoT, 3 hops/token, NO latent loops  — should FAIL (shallow trunk)
  (3, 3)  sparse CoT + 3 latent loops  — should RECOVER (latent depth bridges the gap)
  (3, 6)  sparse CoT + 6 latent loops

Reports accuracy, #emitted tokens, and total serial compute (tokens x trunk-depth) per k.

Env: STEPS=2500 S=8 KTARGET=9
"""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.loops.cot import CoT
from src.train.trainer import cosine_warmup

# (stride, latent_loops) pairs; env CONFIGS="1:0,5:0,5:3,5:6" overrides to push the per-token gap past
# the shallow trunk so the bottleneck actually bites (the default low-stride set did not).
CONFIGS = [tuple(int(x) for x in c.split(":")) for c in
           os.environ.get("CONFIGS", "1:0,3:0,3:3,3:6").split(",")]


def train_cot(model, task, stride, k_target, steps, dev, bs=256, lr=1e-3):
    set_seed(0); model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_warmup(s, steps, 100))
    n_mult = max(1, k_target // stride)
    for step in range(steps + 1):
        prog = min(1.0, step / (0.5 * steps))
        cur_mult = 1 + int(round((n_mult - 1) * prog))
        ks = stride * torch.randint(1, cur_mult + 1, (bs,))
        b = task.sample(bs, ks=ks, view="cot", stride=stride).to(dev)
        out = model(b.input_ids, targets=b.targets, readout_pos=b.readout_pos)
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()


@torch.no_grad()
def eval_cot(model, task, stride, ks, dev, n=512):
    model.eval()
    res = {}
    for k in ks:
        b = task.sample(n, ks=torch.full((n,), k), view="cot", stride=stride).to(dev)
        prompt = b.input_ids[:, : 5 + task.table_len]
        pred, emit = model.generate_answer(prompt, max_new=k // stride + 3)
        res[k] = {"acc": round((pred == b.answer).float().mean().item(), 3),
                  "tokens": round(float(emit.float().mean()), 2)}
    return res


def main():
    steps = int(os.environ.get("STEPS", 2500))
    S = int(os.environ.get("S", 8)); k_target = int(os.environ.get("KTARGET", 9))
    n_blocks = int(os.environ.get("NB", 2))
    dev = get_device()
    eval_ks = tuple(int(x) for x in os.environ.get("EVAL_KS", "3,6,9").split(","))  # must be multiples of every stride used
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    results = {}
    for stride, J in CONFIGS:
        cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                          n_blocks=n_blocks, inject="add", core_width=1)
        set_seed(0)
        model = CoT(cfg, think_id=task.THINK, ans_id=task.ANS, pad_id=task.PAD, latent_loops=J)
        depth = n_blocks + J                      # trunk depth per emitted token
        name = f"stride={stride},loops={J}"
        print(f"\n== {name}  params={count_params(model)/1e3:.0f}K trunk_depth={depth} ==", flush=True)
        train_cot(model, task, stride, k_target, steps, dev)
        ev = eval_cot(model, task, stride, eval_ks, dev)
        for k in eval_ks:
            ev[k]["compute"] = round(ev[k]["tokens"] * depth, 1)   # tokens x depth = serial compute
        results[name] = {"stride": stride, "latent_loops": J, "trunk_depth": depth,
                         "params": count_params(model), "by_k": ev}
        print(f"   acc={ {k: ev[k]['acc'] for k in eval_ks} }  "
              f"tokens={ {k: ev[k]['tokens'] for k in eval_ks} }  "
              f"compute={ {k: ev[k]['compute'] for k in eval_ks} }", flush=True)

    os.makedirs("results/coconut", exist_ok=True)
    with open("results/coconut/coconut.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== reading: does latent compute substitute for emitted tokens? ===")
    kmax = max(eval_ks)
    for n, r in results.items():
        bk = r["by_k"][kmax]
        print(f"  {n:18s} k={kmax} acc={bk['acc']}  tokens={bk['tokens']}  compute={bk['compute']}")
    print("\nsaved results/coconut/coconut.json")


if __name__ == "__main__":
    main()
