"""T1: does CoT's re-readable tape let it COUNT to unseen k (escape the count-defined wall)?

A silent loop can't halt on "do exactly k steps" at unseen k (no content signal). The tape-as-counter
hypothesis: a CoT model emits one token per hop, so its trace IS a step counter it can re-read -> it
*should* generalize the stop to unseen k. This tests it directly on count-defined iperm (S=16, period 16,
train k<=6): generate autoregressively at k=1..12 and measure BOTH answer accuracy AND the emitted COUNT
(does n_emitted track k past the trained range?).

PREDICTION (dichotomy modality-invariance): CoT does NOT escape — at unseen k it can neither emit the right
count (n_emitted plateaus near the trained max) nor get the answer, exactly like the loop's learned halt.
If so, the halting dichotomy is MODALITY-INVARIANT: visible CoT and silent loops both fail count-defined
halting OOD; the tape does not act as an extrapolating counter.

Env: STEPS=4000 S=16 KTARGET=6 SEED=0
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed, count_params
from src.tasks.synthetic import get_task
from src.models.factory import build_model
from src.train.trainer import train


def main():
    steps = int(os.environ.get("STEPS", 4000)); S = int(os.environ.get("S", 16))
    kt = int(os.environ.get("KTARGET", 6)); seed = int(os.environ.get("SEED", 0))
    dev = get_device(os.environ.get("DEVICE"))
    test = list(range(1, 13))
    task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
    cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                      n_blocks=6, inject="add", core_width=2)
    tl = task.table_len; think_pos = 4 + tl                       # THINK sits at 4+tl in the cot view
    set_seed(seed)
    m = build_model("cot", cfg, task=task)
    print(f"== cot (iperm count-defined) S={S} train<= {kt} params={count_params(m)/1e3:.0f}K ==", flush=True)
    train(m, task, view="cot", steps=steps, bs=256, lr=1e-3, k_target=kt, curriculum_frac=0.5,
          eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
    m.eval()
    rows = {}
    with torch.no_grad():
        for k in test:
            b = task.sample(256, ks=torch.full((256,), k), view="cot", seed=300 + k).to(dev)
            prompt = b.input_ids[:, :think_pos + 1]                # everything up to & incl. THINK
            ans, emitted = m.generate_answer(prompt, max_new=task.k_vocab + 2)
            acc = (ans == b.answer).float().mean().item()
            nemit = emitted.float().mean().item()
            right_count = (emitted == k).float().mean().item()     # did it emit exactly k hops?
            rows[str(k)] = dict(acc=round(acc, 3), n_emitted=round(nemit, 2), frac_count_correct=round(right_count, 3))
            tag = "train " if k <= kt else "UNSEEN"
            print(f"  k={k:2d} [{tag}] answer_acc={acc:.2f}  n_emitted={nemit:4.1f} (true k={k})  "
                  f"emit-count-correct={right_count:.2f}", flush=True)

    os.makedirs("results/cot_dichotomy", exist_ok=True)
    json.dump({"meta": {"S": S, "kt": kt}, "rows": rows}, open("results/cot_dichotomy/cot_dichotomy.json", "w"), indent=2)
    ood = [k for k in test if k > kt]
    acc_ood = round(float(np.mean([rows[str(k)]["acc"] for k in ood])), 3)
    cnt_ood = round(float(np.mean([rows[str(k)]["frac_count_correct"] for k in ood])), 3)
    nemit_ood = round(float(np.mean([rows[str(k)]["n_emitted"] for k in ood])), 2)
    print(f"\n=== T1 verdict (unseen k>{kt}) ===")
    print(f"  CoT answer acc={acc_ood}  emit-count-correct={cnt_ood}  mean n_emitted={nemit_ood} (vs true k {ood[0]}..{ood[-1]})")
    print(f"  {'TAPE DOES NOT COUNT to unseen k -> dichotomy MODALITY-INVARIANT' if cnt_ood < 0.3 else 'CoT counts OOD -> tape acts as a counter'}")
    print("saved results/cot_dichotomy/cot_dichotomy.json")


if __name__ == "__main__":
    main()
