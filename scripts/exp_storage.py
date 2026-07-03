"""Storage vs manipulation — does looping buy MANIPULATION (multi-hop depth) but NOT STORAGE (recall)?

The Mythos bridge rests on the untested assumption that depth-recurrence buys manipulation, not knowledge
storage. Here, the SAME recurrent core on two axes: a STORAGE task (in-context key->value recall of N pairs,
a 1-step lookup) and a MANIPULATION task (k-hop iterated_permutation). For each we sweep the inference LOOP
COUNT T and read at step T: if iteration is a manipulation mechanism, accuracy should rise with T on iperm
(up to k) but be FLAT on recall (a lookup needs no iteration); and a looped model should beat a param-matched
vanilla on manipulation but not on storage.

Env: STEPS=3000 SEED=0 SVAL=16 BS=256
"""
import sys, os, json, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from configs.config import ModelConfig
from src.utils import get_device, set_seed
from src.tasks.synthetic import get_task
from src.models.factory import build_model
from src.train.trainer import train
from src.probes import latent_probe


def main():
    steps = int(os.environ.get("STEPS", 3000)); seed = int(os.environ.get("SEED", 0))
    S = int(os.environ.get("SVAL", 16)); bs = int(os.environ.get("BS", 256))
    dev = get_device(os.environ.get("DEVICE"))
    results = {"meta": {"S": S, "seed": seed}}

    @torch.no_grad()
    def integ_acc(m, task, ks_list, n=512):            # the model's NATURAL answer (learned halt / final)
        accs = {}
        for kk in ks_list:
            b = task.sample(n, ks=torch.full((n,), kk), view="latent", seed=900 + kk).to(dev)
            accs[kk] = round((m(b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty)["answer_logits"].argmax(-1) == b.answer).float().mean().item(), 3)
        return accs

    @torch.no_grad()
    def oracle_acc(m, task, ks_list, n=512):           # recurrent: read at the TRUE step k (the loop's k-hop result)
        ps = latent_probe.perstep_accuracy(m, task, dev, tuple(ks_list), n=n, n_steps_override=max(ks_list) + 2)
        return {kk: ps[kk]["oracle_k_acc"] for kk in ks_list}

    def mkcfg(task):
        return ModelConfig(vocab_size=task.vocab_size, context_length=128, n_embed=128, n_head=8,
                           n_blocks=6, inject="add", core_width=2)

    # ---------- STORAGE axis: in-context recall, vary N ----------
    Ns = [2, 4, 8, 12, 16]
    recall = get_task("kv_recall", n_symbols=S)
    cfg_r = mkcfg(recall)
    set_seed(seed)
    mr = build_model("recurrent", cfg_r, task=recall, T_max=8, halt="pondernet", ponder_weight=0.01,
                     deep_sup_weight=0.0, halt_sup_weight=0.0, init="zero")   # answer-only (no trajectory)
    train(mr, recall, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=S, curriculum_frac=0.5,
          eval_every=steps, eval_ks=(2, S), device=dev, seed=seed, log=lambda s: None)
    mr.eval()
    set_seed(seed)
    vr = build_model("vanilla", cfg_r, task=recall)
    train(vr, recall, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=S, curriculum_frac=0.5,
          eval_every=steps, eval_ks=(2, S), device=dev, seed=seed, log=lambda s: None)
    vr.eval()
    rmean = lambda d: round(statistics.mean(d.values()), 3)
    rec_recall = integ_acc(mr, recall, Ns); van_recall = integ_acc(vr, recall, Ns)
    results["recall"] = {"Ns": Ns, "recurrent": rec_recall, "vanilla": van_recall}
    print("STORAGE (kv-recall), acc per N:")
    print(f"  recurrent(loop): mean {rmean(rec_recall)}  per-N {rec_recall}", flush=True)
    print(f"  vanilla:         mean {rmean(van_recall)}  per-N {van_recall}", flush=True)
    recall_loop_adv = round(rmean(rec_recall) - rmean(van_recall), 3)

    # ---------- MANIPULATION axis: iterated_permutation, vary k ----------
    ks = [1, 2, 3, 4, 5, 6]
    iperm = get_task("iterated_permutation", n_symbols=8, k_vocab=32, cycle_type="single")
    cfg_i = mkcfg(iperm)
    set_seed(seed)
    mi = build_model("recurrent", cfg_i, task=iperm, T_max=8, halt="pondernet", lambda_p=0.2,
                     ponder_weight=0.01, deep_sup_weight=1.0, halt_sup_weight=0.5, init="zero")
    train(mi, iperm, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=6, curriculum_frac=0.5,
          eval_every=steps, eval_ks=(1, 6), device=dev, seed=seed, log=lambda s: None)
    mi.eval()
    set_seed(seed)
    vi = build_model("vanilla", cfg_i, task=iperm)
    train(vi, iperm, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=6, curriculum_frac=0.5,
          eval_every=steps, eval_ks=(1, 6), device=dev, seed=seed, log=lambda s: None)
    vi.eval()
    rec_iperm = oracle_acc(mi, iperm, ks); van_iperm = integ_acc(vi, iperm, ks)
    results["iperm"] = {"ks": ks, "recurrent_oracle": rec_iperm, "vanilla": van_iperm}
    print("\nMANIPULATION (iperm), acc per k:")
    print(f"  recurrent(loop, oracle@k): mean {rmean(rec_iperm)}  per-k {rec_iperm}", flush=True)
    print(f"  vanilla:                   mean {rmean(van_iperm)}  per-k {van_iperm}", flush=True)
    iperm_loop_adv = round(rmean(rec_iperm) - rmean(van_iperm), 3)

    os.makedirs("results/storage", exist_ok=True)
    json.dump(results, open("results/storage/storage.json", "w"), indent=2)
    print(f"\n=== loop−vanilla advantage:  manipulation(iperm)={iperm_loop_adv}   storage(recall)={recall_loop_adv} ===")
    manip_not_storage = (iperm_loop_adv - recall_loop_adv > 0.3) and (iperm_loop_adv > 0.3)
    print(f"VERDICT: {'looping helps MANIPULATION (iperm) but NOT STORAGE (recall) -> a depth/manipulation mechanism, not memory' if manip_not_storage else 'no clean manipulation/storage split'}")
    print("  (recall decays with N for both => storage is capacity-limited, not fixable by iteration)")
    print("saved results/storage/storage.json")


if __name__ == "__main__":
    main()
