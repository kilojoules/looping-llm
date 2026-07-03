"""Carry-bottleneck — does the latent loop's bandwidth edge live in the DECODE register or the inter-step CARRY?

#4 found the per-step readout register collapses below b~log2(S). But that bottleneck squeezes only the
decode path; the loop still CARRIES full-width state between steps. Here we add the carry squeeze (write the
b-dim vector back into the inter-step state) and compare, across S in {8,16} (entropy ~3,4 bits):
  decode-only : squeeze what each step exposes (the #4 setting)
  carry+decode: squeeze what the loop carries forward too
If both collapse at b~log2(S), the loop's per-step advantage is real carried information; if carry collapses
at a HIGHER b than decode, the binding bottleneck is the decode register, not the carry.

Env: STEPS=2500 SEEDS=0 SVALUES=8,16 BWIDTHS=2,3,4,6,8,full KTARGET=6 BS=256
"""
import sys, os, json, statistics, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.models.factory import build_model
from src.train.trainer import train
from src.probes import latent_probe


def main():
    steps = int(os.environ.get("STEPS", 2500)); kt = int(os.environ.get("KTARGET", 6))
    bs = int(os.environ.get("BS", 256)); seeds = [int(s) for s in os.environ.get("SEEDS", "0").split(",")]
    Svals = [int(x) for x in os.environ.get("SVALUES", "8,16").split(",")]
    bwidths = [None if x.lower() in ("full", "none") else int(x)
               for x in os.environ.get("BWIDTHS", "2,3,4,6,8,full").split(",")]
    dev = get_device(os.environ.get("DEVICE"))
    indist = tuple(range(1, kt + 1))

    def fit(S, b, carry, seed):
        set_seed(seed)
        task = get_task("iterated_permutation", n_symbols=S, k_vocab=32, cycle_type="single")
        cfg = ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                          n_blocks=6, inject="add", core_width=2)
        m = build_model("recurrent", cfg, task=task, T_max=8, halt="pondernet", lambda_p=0.2,
                        ponder_weight=0.01, deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero",
                        readout_bottleneck=b, readout_bottleneck_carry=carry)
        train(m, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=kt, curriculum_frac=0.5,
              eval_every=steps, eval_ks=(1, kt), device=dev, seed=seed, log=lambda s: None)
        m.eval()
        ps = latent_probe.perstep_accuracy(m, task, dev, indist, n_steps_override=12)
        return round(statistics.mean(ps[k]["oracle_k_acc"] for k in indist), 3)

    results = {"meta": {"Svals": Svals, "bwidths": [str(b) for b in bwidths], "seeds": seeds, "steps": steps}}
    for S in Svals:
        l2 = round(math.log2(S), 2)
        print(f"\n=== S={S} (log2 S={l2}) ===", flush=True)
        results[str(S)] = {"log2_S": l2}
        for carry in (False, True):
            mode = "carry+decode" if carry else "decode-only"
            curve = {}
            for b in bwidths:
                acc = round(statistics.mean(fit(S, b, carry, s) for s in seeds), 3)
                curve[str(b)] = acc
                print(f"  {mode:12s} b={str(b):4s}: in-dist oracle={acc:.3f}", flush=True)
            # crossover: smallest finite b reaching >=0.9*full
            full = curve.get("None", max(curve.values()))
            finite = sorted(b for b in bwidths if b is not None)
            recover = next((b for b in finite if curve[str(b)] >= 0.9 * full), None)
            results[str(S)][mode] = {"curve": curve, "recover_b": recover, "full": full}
            print(f"  >> {mode:12s} recovers by b={recover} (full={full}, log2 S={l2})", flush=True)

    os.makedirs("results/carry_bottleneck", exist_ok=True)
    json.dump(results, open("results/carry_bottleneck/carry_bottleneck.json", "w"), indent=2)
    print("\n=== decode vs carry crossover (b where in-dist recovers; compare to log2 S) ===")
    for S in Svals:
        d = results[str(S)]["decode-only"]["recover_b"]; c = results[str(S)]["carry+decode"]["recover_b"]
        print(f"  S={S} (log2={results[str(S)]['log2_S']}): decode recovers b={d}, carry recovers b={c}")
    print("  Read: carry_b > decode_b => the inter-step carry is the tighter bottleneck; carry_b≈decode_b≈log2 S => same floor.")
    print("saved results/carry_bottleneck/carry_bottleneck.json")


if __name__ == "__main__":
    main()
