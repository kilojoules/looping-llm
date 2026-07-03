"""TIER 2: the CoT halting dichotomy on an instruct LLM (Qwen2.5-7B-Instruct).

Same chains as Tier 1, but CoT is ALLOWED and the stop rule is the contrast:
  COUNT   : "apply the mapping exactly k times"  — the CoT must STOP after exactly k written steps.
  CONTENT : "follow until you reach the letter that maps to itself" — the CoT stops when it SEES arrival.
The model is told to write each hop on its own line ("step i: x -> y") and finish with "Answer: X", so we
can parse BOTH the final answer and the WRITTEN STEP COUNT (did it execute/stop correctly?).

P3 at last: an instruct model's pretraining number system may act as an internalized COUNTDOWN (the R1
escape learned from data) — if count-stopping tracks k far past the few-shot band, the count wall
dissolves at scale; if written-steps plateau/drift while content chases keep stopping at the sink, the
toy's dichotomy is reproduced in CoT at 7B.

Run: python tier2_cot_dichotomy.py --smoke ; then full (~1-2 GPU-hours).
Env: N_PER=25 DIFFS=1..12 OUT=tier2_cot.json MODEL=Qwen/Qwen2.5-7B-Instruct
"""
import argparse, json, os, random, re, string, time

import torch

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
LETTERS = list(string.ascii_lowercase)   # 26 letters: room for deep chases (content path <= 25)


def make_case(rng, difficulty, kind):
    o = LETTERS[:]
    rng.shuffle(o)
    ans = o[difficulty % len(o)]
    mp = {a: o[(i + 1) % len(o)] for i, a in enumerate(o)}
    if kind == "content":
        mp[ans] = ans                                   # target absorbs; findable only by walking? NO —
    # visible in the table; but with CoT the MEASUREMENT is the written chase & stop, not just the answer.
    dic = "{" + ", ".join(f"'{a}': '{b}'" for a, b in sorted(mp.items())) + "}"
    start = o[0]
    if kind == "count":
        instr = (f"f = {dic}\n"
                 f"Start at x = '{start}'. Apply x = f[x] exactly {difficulty} times.\n"
                 f"Write each application on its own line in the form 'step i: a -> b'. "
                 f"Then write 'Answer: <letter>' with the final value of x.")
    else:
        instr = (f"f = {dic}\n"
                 f"Start at x = '{start}'. Repeatedly apply x = f[x] until you reach the letter that maps "
                 f"to itself (f[y] == y), then stop.\n"
                 f"Write each application on its own line in the form 'step i: a -> b'. "
                 f"Then write 'Answer: <letter>' with the final value of x.")
    return instr, ans, mp, start


def parse_response(text):
    """Return (final_letter, n_steps_written)."""
    m = re.findall(r"[Aa]nswer:\s*'?([a-z])", text)
    final = m[-1] if m else ""
    steps = re.findall(r"step\s*\d+\s*:\s*([a-z])\s*->\s*([a-z])", text, flags=re.I)
    return final, len(steps)


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    return model, tok


@torch.no_grad()
def ask(model, tok, instr, max_new=600):
    msgs = [{"role": "system", "content": "You are a precise assistant. Follow the format exactly."},
            {"role": "user", "content": instr}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    n_per = 2 if args.smoke else int(os.environ.get("N_PER", 25))
    diffs = [2, 8] if args.smoke else [int(x) for x in os.environ.get("DIFFS", "1,2,3,4,5,6,7,8,9,10,11,12").split(",")]
    outp = os.environ.get("OUT", "tier2_cot.json")
    results = json.load(open(outp)) if os.path.exists(outp) else {}
    model, tok = load()
    rng = random.Random(0); t0 = time.time()
    for kind in ("count", "content"):
        results.setdefault(kind, {})
        for d in diffs:
            key = str(d)
            if key in results[kind]:
                continue
            accs, step_ok, steps_written = [], [], []
            for i in range(n_per):
                instr, ans, mp, start = make_case(rng, d, kind)
                resp = ask(model, tok, instr)
                final, nsteps = parse_response(resp)
                accs.append(final == ans)
                ok = (nsteps == d) if kind == "count" else (nsteps in (d, d + 1))   # content may add the self-loop line
                step_ok.append(ok)
                steps_written.append(nsteps)
                if args.smoke and i == 0:
                    print(f"--- smoke {kind} d={d} truth={ans} final={final!r} steps={nsteps}\n{resp[:400]}\n---", flush=True)
            results[kind][key] = dict(acc=round(sum(accs) / n_per, 3),
                                      stop_exact=round(sum(step_ok) / n_per, 3),
                                      mean_steps=round(sum(steps_written) / n_per, 2))
            json.dump(results, open(outp, "w"), indent=2)
            r = results[kind][key]
            print(f"[{time.time()-t0:6.0f}s] {kind} d={d:2d} acc={r['acc']:.2f} stop_exact={r['stop_exact']:.2f} "
                  f"mean_steps={r['mean_steps']:.1f}", flush=True)
    print("\n=== TIER-2 SUMMARY (acc / stop_exact / mean_steps vs true d) ===")
    for kind in results:
        for d in sorted(results[kind], key=int):
            r = results[kind][d]
            print(f"  {kind:7s} d={d:>2s}: acc={r['acc']:.2f} stop={r['stop_exact']:.2f} steps={r['mean_steps']:.1f}")
    print(f"saved {outp}")


if __name__ == "__main__":
    main()
