"""TIER 1: the halting dichotomy on Huginn-0125 (3.5B public looped LM) — self-contained GPU probe.

The absorb-toggle, in text. Same random letter-chains, single-letter answers; ONLY the stop rule differs:
  COUNT   : "apply the mapping exactly k times"            (nothing marks arrival — count-defined)
  CONTENT : "follow until you reach the letter that maps to itself" (the k-th element self-loops —
             arrival is in the content; path length is hidden)

Registered predictions (docs/SCALE_PLAN.md):
  P1 stability    : accuracy-vs-num_steps past the peak corrupts COUNT more than CONTENT (knife-edge vs
                    attractor at scale).
  P2 adaptive exit: Huginn's own KL-exit (a content/convergence stop) holds accuracy on CONTENT and loses
                    it on COUNT relative to fixed depth at comparable compute.
  P3 the scale question: if COUNT stopping extrapolates in k anyway, pretraining coverage has dissolved
                    the count wall (internalized countdown) — the optimistic scaling story. Informative
                    either way.

Provisioning: 1x A100-80GB/H100, bf16, `pip install torch transformers accelerate`, ~40GB disk.
Run: python huginn_dichotomy.py --smoke   (eyeball parsing first!)
     python huginn_dichotomy.py           (full: ~4-10 GPU-hours at defaults)
Env: N_PER=25 DEPTHS=4,8,16,32,64 DIFFS=1..12 OUT=huginn_dichotomy.json
"""
import argparse, json, os, random, string, time

import torch

MODEL = "tomg-group-umd/huginn-0125"
LETTERS = list(string.ascii_lowercase[:16])          # 16-letter alphabet


# ---------------------------------------------------------------- task text
def make_chain(rng, difficulty, kind):
    """One instance: mapping lines + instruction + query. Answer is 1 letter.
    kind='count': full cycle, 'apply exactly k times'. kind='content': element k self-loops, 'follow to
    the self-mapper'. Same chains, same answer position — only the stop rule differs."""
    order = LETTERS[:]
    rng.shuffle(order)
    start_idx = 0
    answer = order[(start_idx + difficulty) % len(order)]
    pairs = {}
    for i, a in enumerate(order):
        pairs[a] = order[(i + 1) % len(order)]
    if kind == "content":
        pairs[answer] = answer                        # the target ABSORBS (self-loop marks arrival)
    items = sorted(pairs.items())
    rng.shuffle(items)
    mapping = ", ".join(f"{a}->{b}" for a, b in items)
    start = order[start_idx]
    if kind == "count":
        q = (f"Mapping: {mapping}\n"
             f"Apply the mapping to '{start}' exactly {difficulty} times. Answer with one letter.\n"
             f"Answer: {answer}")
    else:
        q = (f"Mapping: {mapping}\n"
             f"Follow the mapping from '{start}' until you reach the letter that maps to itself. "
             f"Answer with that one letter.\n"
             f"Answer: {answer}")
    return q, answer


def make_prompt(rng, difficulty, kind, n_shots=4, shot_diffs=(1, 2, 3, 4, 5)):
    shots = []
    for _ in range(n_shots):
        d = rng.choice(shot_diffs)
        shots.append(make_chain(rng, d, kind)[0])
    query, answer = make_chain(rng, difficulty, kind)
    # end at "Answer:" with NO trailing space — the few-shot answer token is " x" (BPE fuses the space),
    # so a trailing space breaks the pattern and the model starts a new example instead of answering.
    prompt = "\n\n".join(shots) + "\n\n" + query[: query.rfind(" ")]
    return prompt, answer


# ---------------------------------------------------------------- model io
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True, device_map="auto")
    model.eval()
    return model, tok


def parse_letter(text):
    for ch in text:
        if ch.isalpha():
            return ch.lower()
    return ""


@torch.no_grad()
def gen_fixed(model, tok, prompt, num_steps, max_new=3):
    ids = tok.encode(prompt, return_tensors="pt").to(model.device)
    try:
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False, num_steps=num_steps,
                             pad_token_id=tok.eos_token_id)
    except TypeError:                                  # some revisions want a GenerationConfig positional
        from transformers import GenerationConfig
        cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        out = model.generate(ids, cfg, num_steps=num_steps)
    return parse_letter(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))


@torch.no_grad()
def gen_adaptive(model, tok, prompt, cap=64, max_new=3):
    """Huginn's own zero-shot KL exit. Returns (letter, mean_steps_used or None)."""
    ids = tok.encode(prompt, return_tensors="pt").to(model.device)
    from transformers import GenerationConfig
    cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    out = model.generate_with_adaptive_compute(
        ids, cfg, num_steps=cap, tokenizer=tok, continuous_compute=False,
        criterion="kl", exit_threshold=5e-4, cache_kwargs={"lookup_strategy": "latest-m4"})
    seq = out.sequences if hasattr(out, "sequences") else out
    steps = None
    for attr in ("compute_steps", "num_steps_taken", "steps_taken", "exit_steps"):   # defensive
        if hasattr(out, attr):
            v = getattr(out, attr)
            try:
                steps = float(torch.as_tensor(v, dtype=torch.float).mean())
            except Exception:
                pass
            break
    return parse_letter(tok.decode(seq[0, ids.shape[1]:], skip_special_tokens=True)), steps


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    n_per = 2 if args.smoke else int(os.environ.get("N_PER", 25))
    depths = [8] if args.smoke else [int(x) for x in os.environ.get("DEPTHS", "4,8,16,32,64").split(",")]
    diffs = [2, 6] if args.smoke else [int(x) for x in os.environ.get("DIFFS", "1,2,3,4,5,6,7,8,9,10,11,12").split(",")]
    outp = os.environ.get("OUT", "huginn_dichotomy.json")
    results = json.load(open(outp)) if os.path.exists(outp) else {}
    model, tok = load_model()
    rng = random.Random(0)
    t0 = time.time()
    for kind in ("count", "content"):
        results.setdefault(kind, {})
        for d in diffs:
            key = str(d)
            row = results[kind].setdefault(key, {})
            prompts = [make_prompt(rng, d, kind) for _ in range(n_per)]
            for r in depths:
                mk = f"fixed{r}"
                if mk in row:
                    continue
                acc = sum(gen_fixed(model, tok, p, r) == a for p, a in prompts) / n_per
                row[mk] = round(acc, 3)
                json.dump(results, open(outp, "w"), indent=2)
                print(f"[{time.time()-t0:7.0f}s] {kind} d={d:2d} {mk:8s} acc={acc:.2f}", flush=True)
            if "adaptive" not in row:
                accs, steps_used = [], []
                for p, a in prompts:
                    letter, st = gen_adaptive(model, tok, p)
                    accs.append(letter == a)
                    if st is not None:
                        steps_used.append(st)
                row["adaptive"] = round(sum(accs) / n_per, 3)
                row["adaptive_steps"] = round(sum(steps_used) / len(steps_used), 1) if steps_used else None
                json.dump(results, open(outp, "w"), indent=2)
                print(f"[{time.time()-t0:7.0f}s] {kind} d={d:2d} adaptive acc={row['adaptive']:.2f} "
                      f"steps={row['adaptive_steps']}", flush=True)
            if args.smoke:                             # eyeball one raw generation
                p, a = prompts[0]
                print(f"--- smoke {kind} d={d} truth={a}\n{p[-300:]}\n---", flush=True)

    # summary: P1 (peak vs deepest fixed), P2 (adaptive vs best fixed), per kind
    print("\n=== HUGINN DICHOTOMY SUMMARY ===")
    for kind in ("count", "content"):
        for d in diffs:
            row = results[kind].get(str(d), {})
            fixed = {k: v for k, v in row.items() if k.startswith("fixed")}
            if not fixed:
                continue
            best = max(fixed.values()); deepest = row.get(f"fixed{max(depths)}", None)
            print(f"  {kind:7s} d={d:2d} best-fixed={best:.2f} deepest={deepest} "
                  f"adaptive={row.get('adaptive')} steps={row.get('adaptive_steps')}")
    print(f"saved {outp}")


if __name__ == "__main__":
    main()
