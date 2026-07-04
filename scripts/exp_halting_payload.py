"""Leakage-resistant test of persistent-state halting.

The historical positive tasks reveal the answer as the unique self-loop in the input table.  This
experiment keeps the visible self-loop as a stop marker but makes the answer a path-accumulated payload.
Finding the sink without executing the path gives only 1/P payload accuracy.

Arms
----
one_step_ao  : one recurrent application, answer-only.  Detects a residual static shortcut.
content_t0   : stationary core + content-only learned gate; no post-terminal supervision.
content_t3   : same, with three explicitly supervised post-terminal steps.
learned_t3   : stationary core + step-indexed learned gate, with the same terminal supervision.

The parameter-free decoded-repeat rule is evaluated on content_t3.  A positive halting result is
admissible only when, per seed, (i) oracle@true-L >= .90, (ii) trajectory fidelity through L >= .90,
and (iii) the one-step control remains near the 1/P payload baseline.  The learned content gate must
also avoid a training-horizon plateau (OOD halt MAE <= 1.0).  These criteria are fixed before the run.

Env: SEEDS=0,1,2,3,4 STEPS=2500 S=8 P=4 KTARGET=4 TMAX=7 INFER=10
Smoke: STEPS=50 SEEDS=0 ARMS=content_t3 N_EVAL=64
"""
from __future__ import annotations

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from configs.config import ModelConfig
from src.loops.recurrent import RecurrentDepth
from src.tasks.synthetic import get_task
from src.train.trainer import train
from src.utils import get_device, set_seed


def decoded_repeat_steps(step_logits):
    """First repeated decoded joint state; returns zero-based indices into step_logits."""
    dec = step_logits.argmax(-1)
    same = dec[:, 1:] == dec[:, :-1]
    has = same.any(1)
    return torch.where(
        has,
        same.float().argmax(1) + 1,
        torch.full((len(dec),), dec.shape[1] - 1, device=dec.device, dtype=torch.long),
    )


def make_model(cfg, arm, tmax):
    if arm == "one_step_ao":
        return RecurrentDepth(
            cfg, T_max=1, halt="pondernet", ponder_weight=0.0, init="zero",
            deep_sup_weight=0.0, halt_sup_weight=0.0, gate_hop_signal=False,
            gate_encoding="content", use_time_embed=False,
        )
    tail = 3 if arm.endswith("t3") else 0
    gate = "content" if arm.startswith("content") else "learned"
    return RecurrentDepth(
        cfg, T_max=tmax, halt="pondernet", lambda_p=0.2, ponder_weight=0.01, init="zero",
        deep_sup_weight=1.0, halt_sup_weight=0.5, deep_sup_tail_steps=tail,
        gate_hop_signal=False, gate_encoding=gate, use_time_embed=False,
    )


@torch.no_grad()
def evaluate_arm(model, task, ks, infer, n, dev, include_repeat=False):
    rows = {}
    for L in ks:
        b = task.sample(n, ks=torch.full((n,), L), view="latent", seed=7100 + L).to(dev)
        steps = 1 if model.T_max == 1 else infer
        o = model(
            b.input_ids, readout_pos=b.readout_pos, difficulty=b.difficulty,
            n_steps_override=steps,
        )
        sl = o["step_logits"]
        pred = sl.argmax(-1)
        ar = torch.arange(n, device=dev)
        ans_control, ans_payload = task.decode_pair(b.answer)

        def scores(tok):
            control, payload = task.decode_pair(tok)
            return {
                "pair": float((tok == b.answer).float().mean()),
                "control": float((control == ans_control).float().mean()),
                "payload": float((payload == ans_payload).float().mean()),
            }

        if model.T_max == 1:
            natural_tok = o["answer_logits"].argmax(-1)
            row = {"natural": scores(natural_tok), "early": scores(pred[:, 0])}
        else:
            halt_idx = o["halt_step"].long() - 1
            natural_tok = pred[ar, halt_idx.clamp(max=steps - 1)]
            oracle_idx = min(L - 1, steps - 1)
            valid_steps = min(L, steps)
            traj_target = b.trajectory[:, 1:valid_steps + 1]
            trajectory_fidelity = float((pred[:, :valid_steps] == traj_target).float().mean())
            stability = []
            for extra in range(5):
                idx = min(L - 1 + extra, steps - 1)
                stability.append(scores(pred[:, idx]))
            row = {
                "natural": scores(natural_tok),
                "oracle": scores(pred[:, oracle_idx]),
                "early": scores(pred[:, 0]),
                "trajectory_fidelity": trajectory_fidelity,
                "halt_mean": float((halt_idx + 1).float().mean()),
                "halt_mae": float(((halt_idx + 1).float() - L).abs().mean()),
                "halt_exact": float(((halt_idx + 1) == L).float().mean()),
                "stability_L_to_L4": stability,
            }
            if include_repeat:
                repeat_idx = decoded_repeat_steps(sl)
                repeat_tok = pred[ar, repeat_idx]
                # A decoded repeat requires observing both terminal emissions, so ideal step is L+1.
                row["repeat"] = scores(repeat_tok)
                row["repeat_mean"] = float((repeat_idx + 1).float().mean())
                row["repeat_mae"] = float(((repeat_idx + 1).float() - (L + 1)).abs().mean())
        rows[str(L)] = row
    return rows


def mean_metric(rows, ks, path):
    vals = []
    for k in ks:
        obj = rows[str(k)]
        for key in path:
            obj = obj[key]
        vals.append(float(obj))
    return round(statistics.mean(vals), 4)


def summarize(results, kt, test_ks, P):
    ood = [k for k in test_ks if k > kt]
    summary = {"criteria": {
        "oracle_pair_min": 0.90,
        "trajectory_fidelity_min": 0.90,
        "one_step_payload_max": round(1 / P + 0.10, 3),
        "halt_pair_min": 0.80,
        "halt_mae_max": 1.0,
    }, "arms": {}}
    for arm in (k for k in results if k != "meta"):
        per_seed = {}
        for seed, rows in results[arm].items():
            rec = {
                "ood_natural_pair": mean_metric(rows, ood, ("natural", "pair")),
                "ood_natural_payload": mean_metric(rows, ood, ("natural", "payload")),
                "ood_early_payload": mean_metric(rows, ood, ("early", "payload")),
            }
            if arm != "one_step_ao":
                rec.update({
                    "ood_oracle_pair": mean_metric(rows, ood, ("oracle", "pair")),
                    "ood_trajectory_fidelity": mean_metric(rows, ood, ("trajectory_fidelity",)),
                    "ood_halt_mae": mean_metric(rows, ood, ("halt_mae",)),
                    "ood_terminal_stability_m4": round(statistics.mean(
                        rows[str(k)]["stability_L_to_L4"][4]["pair"] for k in ood), 4),
                })
                if arm == "content_t3":
                    rec.update({
                        "ood_repeat_pair": mean_metric(rows, ood, ("repeat", "pair")),
                        "ood_repeat_mae": mean_metric(rows, ood, ("repeat_mae",)),
                    })
            per_seed[seed] = rec
        summary["arms"][arm] = per_seed

    # Gate each claimed mechanism on execution.  This intentionally produces no pooled positive when
    # even one seed fails to crystallize; seed fragility is part of the result, not averaged away.
    one = summary["arms"].get("one_step_ao", {})
    tail = summary["arms"].get("content_t3", {})
    verdicts = {}
    common = sorted(set(one) & set(tail), key=int)
    for seed in common:
        shortcut_clean = one[seed]["ood_natural_payload"] <= summary["criteria"]["one_step_payload_max"]
        execution_clean = (tail[seed]["ood_oracle_pair"] >= 0.90 and
                           tail[seed]["ood_trajectory_fidelity"] >= 0.90)
        content_ok = (tail[seed]["ood_natural_pair"] >= 0.80 and tail[seed]["ood_halt_mae"] <= 1.0)
        repeat_ok = (tail[seed].get("ood_repeat_pair", 0) >= 0.80 and
                     tail[seed].get("ood_repeat_mae", 99) <= 1.0)
        verdicts[seed] = {
            "shortcut_clean": shortcut_clean,
            "execution_clean": execution_clean,
            "learned_content_halt": bool(shortcut_clean and execution_clean and content_ok),
            "decoded_repeat_halt": bool(shortcut_clean and execution_clean and repeat_ok),
        }
    summary["per_seed_verdicts"] = verdicts
    summary["all_seed_learned_content"] = bool(verdicts) and all(
        x["learned_content_halt"] for x in verdicts.values())
    summary["all_seed_decoded_repeat"] = bool(verdicts) and all(
        x["decoded_repeat_halt"] for x in verdicts.values())
    return summary


def main():
    seeds = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
    steps = int(os.environ.get("STEPS", 2500))
    S = int(os.environ.get("S", 8)); P = int(os.environ.get("P", 4))
    kt = int(os.environ.get("KTARGET", 4)); tmax = int(os.environ.get("TMAX", 7))
    infer = int(os.environ.get("INFER", 10)); n_eval = int(os.environ.get("N_EVAL", 256))
    n_embed = int(os.environ.get("N_EMBED", 64)); n_head = int(os.environ.get("N_HEAD", 4))
    core_width = int(os.environ.get("CORE_WIDTH", 2)); bs = int(os.environ.get("BS", 128))
    train_eval_n = int(os.environ.get("TRAIN_EVAL_N", 64))
    run_name = os.environ.get("RUN_NAME", "halting_payload")
    arms = os.environ.get("ARMS", "one_step_ao,content_t0,content_t3,learned_t3").split(",")
    dev = get_device(os.environ.get("DEVICE"))
    test_ks = list(range(1, S))
    task = get_task("until_sink_payload", n_symbols=S, n_payloads=P, k_vocab=max(32, infer + 2))
    cfg = ModelConfig(
        vocab_size=task.vocab_size, context_length=task.table_len + 8,
        n_embed=n_embed, n_head=n_head, inject="add", core_width=core_width,
    )
    out_dir = "results/halting_payload"
    out_path = f"{out_dir}/{run_name}.json"
    os.makedirs(out_dir, exist_ok=True)
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    meta = {"S": S, "P": P, "k_target": kt, "test_ks": test_ks, "steps": steps,
            "infer": infer, "n_eval": n_eval, "n_embed": n_embed, "core_width": core_width,
            "batch_size": bs, "payload_given_sink_chance": 1 / P}
    if results.get("meta") not in (None, meta):
        raise RuntimeError(f"cached result metadata differs: {results['meta']} != {meta}")
    results["meta"] = meta

    for arm in arms:
        results.setdefault(arm, {})
        for seed in seeds:
            sk = str(seed)
            if sk in results[arm]:
                print(f"skip {arm} seed{seed} (cached)", flush=True)
                continue
            set_seed(seed)
            model = make_model(cfg, arm, tmax)
            print(f"\n== {arm} seed{seed}: train L<= {kt}, steps={steps} ==", flush=True)
            train(
                model, task, view="latent", steps=steps, bs=bs, lr=1e-3, k_target=kt,
                curriculum_frac=0.5, eval_every=max(1, steps), eval_ks=(1, kt),
                device=dev, seed=seed, log=print, eval_n=train_eval_n,
            )
            model.eval()
            results[arm][sk] = evaluate_arm(
                model, task, test_ks, infer, n_eval, dev, include_repeat=(arm == "content_t3"),
            )
            json.dump(results, open(out_path, "w"), indent=2)

    summary = summarize(results, kt, test_ks, P)
    summary_path = f"{out_dir}/{run_name}_SUMMARY.json"
    json.dump(summary, open(summary_path, "w"), indent=2)
    print("\n=== LEAKAGE-RESISTANT HALTING SUMMARY ===")
    for arm, seeds_rec in summary["arms"].items():
        print(f"  {arm}")
        for seed, rec in seeds_rec.items():
            print(f"    seed{seed}: {rec}")
    print("  verdicts:", summary["per_seed_verdicts"])
    print("  all-seed learned-content:", summary["all_seed_learned_content"])
    print("  all-seed decoded-repeat:", summary["all_seed_decoded_repeat"])
    print("saved", out_path, summary_path)


if __name__ == "__main__":
    main()
