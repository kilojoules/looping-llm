"""Synthetic depth-bound tasks.

Each task renders a problem instance into one of three *views* so different model families
train on the same underlying problem:
  - 'latent' : input tokens -> single answer token at the final position (vanilla/recurrent/deq)
  - 'refine' : input tokens + k answer slots -> fill the trajectory non-autoregressively (refine)
  - 'cot'    : input tokens + THINK -> emit the trajectory then the answer, autoregressively (cot)

Every `sample(...)` returns a `Batch` carrying the tokens AND ground-truth structure
(per-example difficulty, full trajectory, answer, readout position) used by eval + probes.

The permutation table is encoded as explicit interleaved [key, value] pairs
    [0, pi(0), 1, pi(1), ..., S-1, pi(S-1)]
so a lookup `table[cur]` is content-matching (match query symbol to a key, copy the next token):
the induction-head mechanism. Iterating it k times stays genuinely depth-k bound.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch

IGNORE = -100


@dataclass
class Batch:
    input_ids: torch.Tensor      # (B, T) long
    targets: torch.Tensor        # (B, T) long, IGNORE where no loss
    difficulty: torch.Tensor     # (B,) long  (k or n)
    trajectory: torch.Tensor     # (B, Kpad+1) long, s_0..s_k then -1 padding (probe labels)
    answer: torch.Tensor         # (B,) long  (final target symbol)
    readout_pos: torch.Tensor    # (B,) long  (index of the answer position in input_ids)
    view: str

    def to(self, device):
        for f in ("input_ids", "targets", "difficulty", "trajectory", "answer", "readout_pos"):
            setattr(self, f, getattr(self, f).to(device))
        return self

    def __len__(self):
        return self.input_ids.shape[0]


# --------------------------------------------------------------------------------------
# Task A: iterated permutation (pointer chasing / k-hop)
# --------------------------------------------------------------------------------------
class IteratedPermutation:
    """Apply a random permutation pi to a start symbol s, k times. Target = pi^k(s)."""

    name = "iterated_permutation"

    def __init__(self, n_symbols: int = 12, k_vocab: int = 32, cycle_type: str = "single"):
        # cycle_type 'single': permutation is one S-cycle, so pi^k(s) != s for 0<k<S
        #   -> removes the "copy the start symbol" shortcut that random perms allow
        #   (copy accuracy = P(cycle length of s divides k), which is non-trivial for random perms).
        # 'random': arbitrary permutation (report copy-baseline separately).
        self.S = n_symbols
        self.k_vocab = k_vocab
        self.cycle_type = cycle_type
        self.SEP = self.S + 0
        self.ANS = self.S + 1
        self.THINK = self.S + 2
        self.MASK = self.S + 3
        self.PAD = self.S + 4
        self.BOS = self.S + 5
        self.HOP0 = self.S + 6            # HOP_k id = HOP0 + (k-1)
        self.vocab_size = self.S + 6 + k_vocab

    def hop_token(self, k):
        return self.HOP0 + (k - 1)

    @property
    def table_len(self):
        return 2 * self.S

    def _table(self, perms):
        B = perms.shape[0]
        keys = torch.arange(self.S).unsqueeze(0).expand(B, self.S)
        tbl = torch.empty(B, 2 * self.S, dtype=torch.long)
        tbl[:, 0::2] = keys
        tbl[:, 1::2] = perms
        return tbl

    def _instances(self, B, k_min, k_max, ks, generator):
        if ks is None:
            ks = torch.randint(k_min, k_max + 1, (B,), generator=generator)
        else:
            ks = ks.clone()
        if self.cycle_type == "single":
            # one random S-cycle per example: pi(order[j]) = order[(j+1) % S]
            perms = torch.empty(B, self.S, dtype=torch.long)
            for i in range(B):
                order = torch.randperm(self.S, generator=generator)
                perms[i, order] = torch.roll(order, -1)
        else:
            perms = torch.stack([torch.randperm(self.S, generator=generator) for _ in range(B)])
        starts = torch.randint(0, self.S, (B,), generator=generator)
        maxk = int(ks.max())
        traj = torch.full((B, self.k_vocab + 1), -1, dtype=torch.long)
        traj[:, 0] = starts
        cur = starts.clone()
        ar = torch.arange(B)
        for t in range(1, maxk + 1):
            cur = perms[ar, cur]
            traj[:, t] = cur
        answer = traj[ar, ks]
        return ks, perms, starts, traj, answer

    def sample(self, batch_size, k_min=1, k_max=8, ks=None, view="latent", device="cpu", seed=None, stride=1):
        gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size
        ks, perms, starts, traj, answer = self._instances(B, k_min, k_max, ks, gen)
        ar = torch.arange(B)
        tbl = self._table(perms)
        tl = self.table_len

        def _scaffold(T):
            inp = torch.full((B, T), self.PAD, dtype=torch.long)
            tgt = torch.full((B, T), IGNORE, dtype=torch.long)
            inp[:, 0] = self.BOS
            inp[:, 1:1 + tl] = tbl
            inp[:, 1 + tl] = self.SEP
            inp[:, 2 + tl] = starts
            inp[:, 3 + tl] = self.hop_token(ks)
            return inp, tgt

        if view == "latent":
            # [BOS, table(2S), SEP, start, HOP_k, ANS]
            inp, tgt = _scaffold(tl + 5)
            inp[:, 4 + tl] = self.ANS
            rpos = torch.full((B,), 4 + tl, dtype=torch.long)
            tgt[ar, rpos] = answer

        elif view == "refine":
            # prefix + k MASK slots (filled with s_1..s_k), bidirectional
            maxk = int(ks.max())
            pre = 4 + tl
            inp, tgt = _scaffold(pre + maxk)
            rpos = torch.empty(B, dtype=torch.long)
            for i in range(B):
                ki = int(ks[i])
                inp[i, pre:pre + ki] = self.MASK
                tgt[i, pre:pre + ki] = traj[i, 1:ki + 1]
                rpos[i] = pre + ki - 1

        elif view == "cot":
            # prefix + THINK + emitted hops + ANS, autoregressive next-token targets.
            # stride>1 = "strided CoT": emit only every stride-th hop (s_stride, s_2stride, ..., s_k),
            # so each emitted token requires `stride` hops of computation from its predecessor.
            maxk = int(ks.max())
            pre = 5 + tl                      # first emitted-trajectory slot
            max_emit = maxk // stride
            inp, tgt = _scaffold(pre + max_emit + 1)
            inp[:, 4 + tl] = self.THINK
            rpos = torch.empty(B, dtype=torch.long)
            for i in range(B):
                ki = int(ks[i])
                ne = ki // stride             # number of emitted hops (assumes ki multiple of stride)
                emit = traj[i, stride:ne * stride + 1:stride]    # s_stride, s_2stride, ..., s_{ne*stride}
                inp[i, pre:pre + ne] = emit
                inp[i, pre + ne] = self.ANS
                tgt[i, pre - 1:pre + ne] = inp[i, pre:pre + ne + 1]
                rpos[i] = pre + ne - 1

        else:
            raise ValueError(f"unknown view {view!r}")

        return Batch(inp, tgt, ks, traj, answer, rpos, view)


# --------------------------------------------------------------------------------------
# Task B: parity (total XOR of n bits) — fast classic sanity check
# --------------------------------------------------------------------------------------
class Parity:
    name = "parity"

    def __init__(self, n_max: int = 32, k_vocab: int = 32):
        self.SEP = 2
        self.ANS = 3
        self.PAD = 4
        self.BOS = 5
        self.n_max = n_max
        self.k_vocab = max(n_max, k_vocab)
        self.vocab_size = 6
        self.table_len = 0

    def sample(self, batch_size, k_min=4, k_max=16, ks=None, view="latent", device="cpu", seed=None, stride=1):
        gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size
        if ks is None:
            ks = torch.randint(k_min, k_max + 1, (B,), generator=gen)
        else:
            ks = ks.clone()
        n = int(ks.max())
        bits = torch.randint(0, 2, (B, n), generator=gen)
        mask = torch.arange(n)[None, :] < ks[:, None]
        bits = bits * mask
        ar = torch.arange(B)
        # prefix-parity trajectory s_t = XOR(first t bits): deep-sup target + probe label.
        c = bits.cumsum(dim=1) % 2                                  # c[:,j] = parity of first j+1 bits
        traj = torch.full((B, self.k_vocab + 1), -1, dtype=torch.long)
        traj[:, 0] = 0
        traj[:, 1:n + 1] = c
        answer = traj[ar, ks]                                       # = total parity (zeros beyond k don't change it)

        # [BOS, bits (left-aligned, pad to n), ANS]  -- ANS at a fixed position
        T = n + 2
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS
        for i in range(B):
            ki = int(ks[i])
            inp[i, 1:1 + ki] = bits[i, :ki]
        rpos = torch.full((B,), 1 + n, dtype=torch.long)
        inp[ar, rpos] = self.ANS
        tgt[ar, rpos] = answer
        return Batch(inp, tgt, ks, traj, answer, rpos, view)


# --------------------------------------------------------------------------------------
# Task C: S_n permutation composition / state tracking (non-solvable for n>=5 => no shortcut)
# --------------------------------------------------------------------------------------
class PermutationComposition:
    """Compose a sequence of n generators (adjacent transpositions of S_n) applied to a start
    element; track its image. Target = the element after applying g_1..g_n in order. Difficulty = n.

    For n_elem>=5 the group is non-solvable (NC1-complete word problem) => genuinely depth-bound with
    NO constant-depth shortcut (Liu et al. 2022). Unlike single-cycle iterated_permutation there is no
    periodicity in k, so train-short/test-long generalization is confound-free. Latent view only."""

    name = "perm_composition"

    def __init__(self, n_elem: int = 5, k_vocab: int = 32):
        self.S = n_elem
        gens = []
        for i in range(n_elem - 1):                      # adjacent transpositions generate S_n
            p = list(range(n_elem)); p[i], p[i + 1] = p[i + 1], p[i]; gens.append(p)
        self.gens = torch.tensor(gens, dtype=torch.long)  # (G, S)
        self.G = len(gens)
        self.GEN0 = self.S                                # generator token g = GEN0 + idx
        self.SEP = self.S + self.G
        self.ANS = self.SEP + 1
        self.THINK = self.ANS + 1
        self.MASK = self.THINK + 1
        self.PAD = self.MASK + 1
        self.BOS = self.PAD + 1
        self.k_vocab = k_vocab
        self.vocab_size = self.BOS + 1
        self.table_len = 0

    def _instances(self, B, k_min, k_max, ks, g):
        ks = ks.clone() if ks is not None else torch.randint(k_min, k_max + 1, (B,), generator=g)
        maxn = int(ks.max())
        seq = torch.randint(0, self.G, (B, maxn), generator=g)      # generator index per step
        starts = torch.randint(0, self.S, (B,), generator=g)
        traj = torch.full((B, self.k_vocab + 1), -1, dtype=torch.long)
        traj[:, 0] = starts
        cur = starts.clone(); ar = torch.arange(B)
        for t in range(1, maxn + 1):
            perm_t = self.gens[seq[:, t - 1]]            # (B, S)
            cur = perm_t[ar, cur]                         # apply generator to current element
            traj[:, t] = cur
        answer = traj[ar, ks]
        return ks, seq, starts, traj, answer

    def sample(self, batch_size, k_min=1, k_max=8, ks=None, view="latent", device="cpu", seed=None, stride=1):
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size
        ks, seq, starts, traj, answer = self._instances(B, k_min, k_max, ks, g)
        ar = torch.arange(B); maxn = int(ks.max())
        if view != "latent":
            raise NotImplementedError("perm_composition currently supports the 'latent' view only")
        # [BOS, g_1..g_n (left-aligned, pad), SEP, start, ANS]  -- ANS at a fixed position
        T = maxn + 4
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS
        for i in range(B):
            ki = int(ks[i])
            inp[i, 1:1 + ki] = self.GEN0 + seq[i, :ki]
        inp[:, 1 + maxn] = self.SEP
        inp[:, 2 + maxn] = starts
        inp[:, 3 + maxn] = self.ANS
        rpos = torch.full((B,), 3 + maxn, dtype=torch.long)
        tgt[ar, rpos] = answer
        return Batch(inp, tgt, ks, traj, answer, rpos, view)


# --------------------------------------------------------------------------------------
# Task D: until_sink — chase a chain to its absorbing fixed point. Difficulty (path length) is
# NOT given; the model must infer when it is done. The natural stop is CONVERGENCE (the decoded
# state stops changing) — an operator-produced, extrapolation-safe halt, the regime where our
# proposed "halt = reapplied operator, not a learned function of difficulty" fix could actually work.
# --------------------------------------------------------------------------------------
class UntilSink:
    name = "until_sink"

    def __init__(self, n_symbols: int = 12, k_vocab: int = 32):
        self.S = n_symbols
        self.k_vocab = k_vocab
        self.SEP = self.S + 0
        self.ANS = self.S + 1
        self.THINK = self.S + 2
        self.MASK = self.S + 3
        self.PAD = self.S + 4
        self.BOS = self.S + 5
        self.vocab_size = self.S + 6
        self.table_len = 2 * self.S

    def _table(self, fmap):                              # fmap: (B,S) f(i) ; interleave [i, f(i)]
        B = fmap.shape[0]
        keys = torch.arange(self.S).unsqueeze(0).expand(B, self.S)
        tbl = torch.empty(B, 2 * self.S, dtype=torch.long)
        tbl[:, 0::2] = keys
        tbl[:, 1::2] = fmap
        return tbl

    def sample(self, batch_size, k_min=1, k_max=8, ks=None, view="latent", device="cpu", seed=None, stride=1):
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size
        # path length L (= difficulty, NOT encoded in the input); start sits L hops from the sink
        Ls = ks.clone() if ks is not None else torch.randint(k_min, k_max + 1, (B,), generator=g)
        Ls = Ls.clamp(max=self.S - 1)
        fmap = torch.empty(B, self.S, dtype=torch.long)
        starts = torch.empty(B, dtype=torch.long)
        sinks = torch.empty(B, dtype=torch.long)
        maxL = int(Ls.max())
        traj = torch.full((B, self.k_vocab + 1), -1, dtype=torch.long)
        for i in range(B):
            order = torch.randperm(self.S, generator=g)
            f = torch.empty(self.S, dtype=torch.long)
            f[order[:-1]] = order[1:]                     # chain order[0]->order[1]->...->order[S-1]
            f[order[-1]] = order[-1]                      # sink = self-loop at the chain end
            fmap[i] = f
            sinks[i] = order[-1]
            Li = int(Ls[i])
            starts[i] = order[self.S - 1 - Li]            # start L hops from the sink
            # trajectory s_t = f^t(start), converging to the sink at t=L (then staying)
            cur = starts[i]
            traj[i, 0] = cur
            for t in range(1, self.k_vocab + 1):
                cur = f[cur]
                traj[i, t] = cur
        answer = sinks
        ar = torch.arange(B)
        tbl = self._table(fmap); tl = self.table_len
        if view != "latent":
            raise NotImplementedError("until_sink supports the 'latent' view only")
        # [BOS, table(2S), SEP, start, ANS]  -- NO difficulty token (path length is hidden)
        T = tl + 5
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS
        inp[:, 1:1 + tl] = tbl
        inp[:, 1 + tl] = self.SEP
        inp[:, 2 + tl] = starts
        inp[:, 3 + tl] = self.ANS                         # note: ANS at 3+tl (no hop token slot)
        inp[:, 4 + tl] = self.PAD
        rpos = torch.full((B,), 3 + tl, dtype=torch.long)
        tgt[ar, rpos] = answer
        return Batch(inp, tgt, Ls, traj, answer, rpos, view)


class UntilSinkPayload:
    """Leakage-resistant absorbing computation.

    A control state ``a`` follows a random chain to its unique self-loop.  A payload ``p`` is updated
    on every edge by a random non-zero modular increment attached to the current control state::

        a_next = f(a)
        p_next = p + delta[a] (mod P)

    At the sink, ``f(a)=a`` and ``delta[a]=0``, so all P joint states ``(sink, p)`` are absorbing.
    The input is an explicit lookup table over the S*P joint states.  A static scan therefore reveals
    P terminal candidates, not which one the sampled start reaches.  Identifying the correct payload
    still requires following the path, while each recurrent step remains a simple content lookup.
    """

    name = "until_sink_payload"

    def __init__(self, n_symbols: int = 12, n_payloads: int = 8, k_vocab: int = 32):
        self.S = int(n_symbols)
        self.P = int(n_payloads)
        self.k_vocab = int(k_vocab)
        self.PAIR0 = 0
        self.SEP = self.S * self.P
        self.ANS = self.SEP + 1
        self.PAD = self.SEP + 2
        self.BOS = self.SEP + 3
        self.vocab_size = self.SEP + 4
        self.table_len = 2 * self.S * self.P

    def pair_token(self, control, payload):
        return self.PAIR0 + control * self.P + payload

    def decode_pair(self, token):
        z = token - self.PAIR0
        return torch.div(z, self.P, rounding_mode="floor"), z.remainder(self.P)

    def sample(self, batch_size, k_min=1, k_max=8, ks=None, view="latent", device="cpu",
               seed=None, stride=1):
        if view != "latent":
            raise NotImplementedError("until_sink_payload supports the 'latent' view only")
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B, S, P = batch_size, self.S, self.P
        Ls = (ks.clone() if ks is not None else
              torch.randint(k_min, k_max + 1, (B,), generator=g)).clamp(1, S - 1)
        fmap = torch.empty(B, S, dtype=torch.long)
        delta = torch.empty(B, S, dtype=torch.long)
        starts = torch.empty(B, dtype=torch.long)
        payload0 = torch.randint(0, P, (B,), generator=g)
        sinks = torch.empty(B, dtype=torch.long)
        traj = torch.full((B, self.k_vocab + 1), -1, dtype=torch.long)

        for i in range(B):
            order = torch.randperm(S, generator=g)
            f = torch.empty(S, dtype=torch.long)
            f[order[:-1]] = order[1:]
            f[order[-1]] = order[-1]
            # Every pre-terminal edge changes the payload.  Therefore the joint decoded state cannot
            # repeat before arrival; at the terminal it repeats forever.
            d = torch.randint(1, P, (S,), generator=g)
            d[order[-1]] = 0
            fmap[i], delta[i], sinks[i] = f, d, order[-1]
            Li = int(Ls[i])
            a = order[S - 1 - Li]
            p = payload0[i]
            starts[i] = a
            traj[i, 0] = self.pair_token(a, p)
            for t in range(1, self.k_vocab + 1):
                p = (p + d[a]) % P
                a = f[a]
                traj[i, t] = self.pair_token(a, p)

        ar = torch.arange(B)
        answer = traj[ar, Ls]
        # Explicit joint-state transition table followed by the joint start state.  The P entries
        # (sink, p)->(sink, p) are all fixed points, so table scanning alone leaves P equiprobable
        # terminal payloads.
        joint = torch.arange(S * P)
        joint_a = torch.div(joint, P, rounding_mode="floor")
        joint_p = joint.remainder(P)
        jmap = torch.empty(B, S * P, dtype=torch.long)
        for i in range(B):
            na = fmap[i, joint_a]
            npay = (joint_p + delta[i, joint_a]) % P
            jmap[i] = self.pair_token(na, npay)

        # [BOS, (joint, F(joint))*(S*P), SEP, start-joint, ANS]
        T = self.table_len + 4
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS
        inp[:, 1:1 + self.table_len:2] = joint.unsqueeze(0).expand(B, -1)
        inp[:, 2:1 + self.table_len:2] = jmap
        sep = 1 + self.table_len
        inp[:, sep] = self.SEP
        inp[:, sep + 1] = traj[:, 0]
        inp[:, sep + 2] = self.ANS
        rpos = torch.full((B,), sep + 2, dtype=torch.long)
        tgt[ar, rpos] = answer
        return Batch(inp, tgt, Ls, traj, answer, rpos, view)


class KeyValueRecall:
    """In-context key->value recall (the STORAGE axis): N pairs then a query -> its value. ~zero
    manipulation depth (a 1-step associative lookup), so loop iteration should NOT help — the foil
    to multi-hop manipulation. Difficulty = N (number of pairs = storage load). 'latent' view only."""
    name = "kv_recall"

    def __init__(self, n_symbols=16, k_vocab=32, **kw):
        self.S = n_symbols
        self.PAD = self.S; self.BOS = self.S + 1; self.QUERY = self.S + 2; self.ANS = self.S + 3
        self.vocab_size = self.S + 4

    def sample(self, batch_size, k_min=2, k_max=8, ks=None, view="latent", device="cpu", seed=None, **kw):
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size
        Ns = (ks.clone() if ks is not None else torch.randint(k_min, k_max + 1, (B,), generator=g)).clamp(2, self.S)
        maxN = int(Ns.max())
        T = 1 + 2 * maxN + 3                               # BOS + N (key,val) pairs + QUERY + q + ANS
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        traj = torch.full((B, 2), -1, dtype=torch.long)    # trivial 1-step "trajectory": query -> answer
        answer = torch.zeros(B, dtype=torch.long)
        rpos = torch.zeros(B, dtype=torch.long)
        for i in range(B):
            N = int(Ns[i])
            keys = torch.randperm(self.S, generator=g)[:N]            # distinct keys
            vals = torch.randint(0, self.S, (N,), generator=g)       # values (may repeat)
            inp[i, 0] = self.BOS
            inp[i, 1:1 + 2 * N:2] = keys
            inp[i, 2:2 + 2 * N:2] = vals
            qi = int(torch.randint(0, N, (1,), generator=g).item())
            base = 1 + 2 * N
            inp[i, base] = self.QUERY; inp[i, base + 1] = keys[qi]; inp[i, base + 2] = self.ANS
            rpos[i] = base + 2
            answer[i] = vals[qi]
            tgt[i, rpos[i]] = vals[qi]
            traj[i, 0] = keys[qi]; traj[i, 1] = vals[qi]
        return Batch(inp, tgt, Ns, traj, answer, rpos, view)


class DualPermutation:
    """Two chains under the SAME single-cycle pi: answer = (pi^k(a0) + pi^k(b0)) mod S. The running sum
    can't propagate itself (sum_{t+1} is not a function of sum_t), so the model MUST hold BOTH partials
    internally — a forced SUPERPOSITION. Deep-sup targets the sum; the probe then asks whether the two
    individual partials s^A_t, s^B_t stay LINEARLY decodable under superposition (the test of whether the
    causal-faithful clean-regime result survives when the intermediate is not a single symbol)."""
    name = "dual_perm"

    def __init__(self, n_symbols=8, k_vocab=32, cycle_type="single", **kw):
        self.S = n_symbols
        self.SEP = self.S; self.ANS = self.S + 1; self.PAD = self.S + 2; self.BOS = self.S + 3
        self.HOP0 = self.S + 4
        self.vocab_size = self.S + 4 + k_vocab

    def hop_token(self, k):
        return self.HOP0 + (k - 1)

    def sample(self, batch_size, k_min=1, k_max=6, ks=None, view="latent", device="cpu", seed=None, **kw):
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size; S = self.S
        ks = (ks.clone() if ks is not None else torch.randint(k_min, k_max + 1, (B,), generator=g)).clamp(1, S - 1)
        perms = torch.empty(B, S, dtype=torch.long)        # one random S-cycle per example
        for i in range(B):
            order = torch.randperm(S, generator=g)
            perms[i, order] = torch.roll(order, -1)
        a0 = torch.randint(0, S, (B,), generator=g); b0 = torch.randint(0, S, (B,), generator=g)
        ar = torch.arange(B); km = int(ks.max())
        A = torch.empty(B, km + 1, dtype=torch.long); Bt = torch.empty(B, km + 1, dtype=torch.long)
        A[:, 0] = a0; Bt[:, 0] = b0
        for t in range(1, km + 1):
            A[:, t] = perms.gather(1, A[:, t - 1:t]).squeeze(1)
            Bt[:, t] = perms.gather(1, Bt[:, t - 1:t]).squeeze(1)
        sum_traj = (A + Bt) % S                             # deep-sup target (the superposition readout)
        answer = sum_traj[ar, ks]
        keys = torch.arange(S)
        tbl = torch.empty(B, 2 * S, dtype=torch.long); tbl[:, 0::2] = keys.expand(B, S); tbl[:, 1::2] = perms
        T = 2 * S + 6                                       # BOS table(2S) SEP a0 b0 HOP ANS
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS; inp[:, 1:1 + 2 * S] = tbl
        inp[:, 1 + 2 * S] = self.SEP; inp[:, 2 + 2 * S] = a0; inp[:, 3 + 2 * S] = b0
        inp[:, 4 + 2 * S] = self.hop_token(ks); inp[:, 5 + 2 * S] = self.ANS
        rpos = torch.full((B,), 5 + 2 * S, dtype=torch.long)
        tgt[ar, rpos] = answer
        return Batch(inp, tgt, ks, sum_traj, answer, rpos, view)


class PositionIndexedPermutation:
    """Composition of k DIFFERENT permutations (position-INDEXED operator): step t applies sigma_t read
    from table t; answer = sigma_k o ... o sigma_1(start). The matched-cardinality twin of iterated_
    permutation (same S-way state) where the operator VARIES per step — to test whether D2's "one anchor
    suffices" is a property of operator-REUSE rather than of looping itself. 'latent' view only."""
    name = "posidx_perm"

    def __init__(self, n_symbols=6, k_vocab=32, n_steps=6, **kw):
        self.S = n_symbols
        self.L = n_steps                                   # number of provided permutations (= max k)
        self.SEP = self.S; self.ANS = self.S + 1; self.PAD = self.S + 2; self.BOS = self.S + 3
        self.HOP0 = self.S + 4
        self.vocab_size = self.S + 4 + k_vocab

    def hop_token(self, k):
        return self.HOP0 + (k - 1)

    def sample(self, batch_size, k_min=1, k_max=None, ks=None, view="latent", device="cpu", seed=None, **kw):
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size; S = self.S; L = self.L
        km = k_max if k_max is not None else L
        ks = (ks.clone() if ks is not None else torch.randint(k_min, km + 1, (B,), generator=g)).clamp(1, L)
        # L random permutations per example (sigma[i] indexed by symbol: sigma[i][x] = sigma_i(x))
        sig = torch.stack([torch.stack([torch.randperm(S, generator=g) for _ in range(L)]) for _ in range(B)])  # (B,L,S)
        starts = torch.randint(0, S, (B,), generator=g)
        # trajectory s_0..s_L ; answer = s_k
        traj = torch.empty(B, L + 1, dtype=torch.long); traj[:, 0] = starts
        ar = torch.arange(B)
        for t in range(1, L + 1):
            traj[:, t] = sig[ar, t - 1].gather(1, traj[:, t - 1:t]).squeeze(1)
        answer = traj[ar, ks]
        keys = torch.arange(S)
        T = 1 + L * 2 * S + 4                              # BOS + L tables + SEP + start + HOP_k + ANS
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS
        for t in range(L):                                # interleave [key, sigma_t(key)] per table
            off = 1 + t * 2 * S
            inp[:, off:off + 2 * S:2] = keys.unsqueeze(0).expand(B, S)
            inp[:, off + 1:off + 2 * S:2] = sig[:, t]
        base = 1 + L * 2 * S
        inp[:, base] = self.SEP; inp[:, base + 1] = starts; inp[:, base + 2] = self.hop_token(ks)
        inp[:, base + 3] = self.ANS
        rpos = torch.full((B,), base + 3, dtype=torch.long)
        tgt[ar, rpos] = answer
        # pad trajectory to a fixed width so deep-sup can index s_1..s_L
        return Batch(inp, tgt, ks, traj, answer, rpos, view)


class IterPermRecall:
    """EXTERNAL-TAPE test (#8): answer = (pi^k(start) + pi^j(start)) mod S, where j (<k) is a query index
    revealed at the END. The answer needs BOTH a DEEP value s_k (forces depth k) AND an EARLY value s_j.
    A CoT model emits the chain s_1..s_k (a re-readable external tape) then reads off s_j and s_k in O(1);
    a fixed-register latent loop, having iterated forward to s_k, has OVERWRITTEN s_j and must either have
    STORED it (carry capacity) or RE-COMPUTE it (j extra steps it may not have budget for). Sweeping the
    recall delay (k-j) and the loop's carry width measures where the re-readable tape beats the register.
    answer-only by necessity (the sum has no per-step partial to deep-supervise — the same reason #8 was
    deferred); 'latent' (loop/vanilla) and 'cot' (tape) views. trajectory = the chain (for store-probes)."""
    name = "iterperm_recall"

    def __init__(self, n_symbols=8, k_vocab=32, cycle_type="single", **kw):
        self.S = n_symbols
        self.k_vocab = k_vocab
        self.SEP = self.S; self.ANS = self.S + 1; self.PAD = self.S + 2; self.BOS = self.S + 3
        self.THINK = self.S + 4
        self.HOP0 = self.S + 5                              # HOP_k id = HOP0 + (k-1)   (the deep index)
        self.QRY0 = self.HOP0 + k_vocab                    # QRY_j id = QRY0 + (j-1)    (the early index)
        self.vocab_size = self.S + 5 + 2 * k_vocab

    def hop_token(self, k):
        return self.HOP0 + (k - 1)

    def qry_token(self, j):
        return self.QRY0 + (j - 1)

    def sample(self, batch_size, k_min=2, k_max=8, ks=None, view="latent", device="cpu", seed=None, stride=1):
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size; S = self.S
        ks = (ks.clone() if ks is not None else torch.randint(k_min, k_max + 1, (B,), generator=g)).clamp(2, S - 1)
        # early query index j uniform in [1, k-1] (a genuinely earlier hop than the endpoint)
        js = torch.maximum(torch.ones_like(ks), (torch.rand(B, generator=g) * (ks - 1)).long() + 1)
        perms = torch.empty(B, S, dtype=torch.long)        # one random S-cycle per example
        for i in range(B):
            order = torch.randperm(S, generator=g)
            perms[i, order] = torch.roll(order, -1)
        starts = torch.randint(0, S, (B,), generator=g)
        ar = torch.arange(B); km = int(ks.max())
        traj = torch.full((B, self.k_vocab + 1), -1, dtype=torch.long); traj[:, 0] = starts
        cur = starts.clone()
        for t in range(1, km + 1):
            cur = perms[ar, cur]; traj[:, t] = cur
        s_k = traj[ar, ks]; s_j = traj[ar, js]
        answer = (s_k + s_j) % S
        keys = torch.arange(S)
        tbl = torch.empty(B, 2 * S, dtype=torch.long); tbl[:, 0::2] = keys.expand(B, S); tbl[:, 1::2] = perms
        tl = 2 * S

        def scaffold(T):
            inp = torch.full((B, T), self.PAD, dtype=torch.long)
            tgt = torch.full((B, T), IGNORE, dtype=torch.long)
            inp[:, 0] = self.BOS; inp[:, 1:1 + tl] = tbl
            inp[:, 1 + tl] = self.SEP; inp[:, 2 + tl] = starts
            inp[:, 3 + tl] = self.hop_token(ks); inp[:, 4 + tl] = self.qry_token(js)
            return inp, tgt

        if view == "latent":
            # [BOS table(2S) SEP start HOP_k QRY_j ANS]
            inp, tgt = scaffold(tl + 6); inp[:, 5 + tl] = self.ANS
            rpos = torch.full((B,), 5 + tl, dtype=torch.long); tgt[ar, rpos] = answer
        elif view == "cot":
            # prefix + THINK + emitted chain s_1..s_k (the external tape) + the SUM. The CoT model can
            # re-read emitted s_j and s_k off the tape; targets teach it to emit the chain then the sum.
            pre = 6 + tl                                   # first emitted-chain slot (THINK at 5+tl)
            inp, tgt = scaffold(pre + km + 1); inp[:, 5 + tl] = self.THINK
            rpos = torch.empty(B, dtype=torch.long)
            for i in range(B):
                ki = int(ks[i])
                inp[i, pre:pre + ki] = traj[i, 1:ki + 1]            # emit s_1..s_k (the tape)
                inp[i, pre + ki] = answer[i]                        # then the sum token
                tgt[i, pre - 1:pre + ki] = inp[i, pre:pre + ki + 1]  # next-token over chain, then sum
                rpos[i] = pre + ki - 1                              # position whose target is the sum
        else:
            raise ValueError(f"unknown view {view!r}")
        return Batch(inp, tgt, ks, traj, answer, rpos, view)


class IterPermAbsorb:
    """CAUSAL count<->content test (T3): a k-hop chase whose ONLY toggle is whether the target ABSORBS.
    For t<=k the chain is IDENTICAL in both conditions (s_0..s_k via f[order[t]]=order[t+1]); the only
    difference is at the target:
      absorbing=False -> single S-cycle (= iterated_permutation): the state keeps changing, NO terminal
        state -> count-defined (must stop at exactly k).
      absorbing=True  -> order[k] is made a UNIQUE self-loop (f[order[k]]=order[k]); iterating past k STAYS
        -> content-detectable (the answer is the one symbol that maps to itself).
    Same k-hop computation, same answer, same hop token k given, same deep-sup chain. If adding absorption
    flips the halt from fails-OOD to extrapolates, the dichotomy is content-detectability PER SE, not the
    task or its parameterization. 'latent' view only."""
    name = "iterperm_absorb"

    def __init__(self, n_symbols=12, k_vocab=32, absorbing=True, **kw):
        self.S = n_symbols
        self.k_vocab = k_vocab
        self.absorbing = bool(absorbing)
        self.SEP = self.S; self.ANS = self.S + 1; self.PAD = self.S + 2; self.BOS = self.S + 3
        self.HOP0 = self.S + 4
        self.vocab_size = self.S + 4 + k_vocab

    def hop_token(self, k):
        return self.HOP0 + (k - 1)

    def sample(self, batch_size, k_min=1, k_max=8, ks=None, view="latent", device="cpu", seed=None, stride=1):
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size; S = self.S
        ks = (ks.clone() if ks is not None else torch.randint(k_min, k_max + 1, (B,), generator=g)).clamp(1, S - 1)
        fmap = torch.empty(B, S, dtype=torch.long)
        starts = torch.empty(B, dtype=torch.long)
        traj = torch.full((B, self.k_vocab + 1), -1, dtype=torch.long)
        ar = torch.arange(B)
        for i in range(B):
            order = torch.randperm(S, generator=g)
            f = torch.empty(S, dtype=torch.long)
            f[order[:-1]] = order[1:]                          # default path order[0]->..->order[S-1]
            if self.absorbing:
                ki = int(ks[i])
                f[order[ki]] = order[ki]                       # UNIQUE absorbing target at the answer
                tail = order[ki + 1:]
                if len(tail) >= 2:
                    f[tail] = torch.roll(tail, -1)             # tail cycles among itself (no extra fixpts)
                elif len(tail) == 1:
                    f[tail[0]] = order[0]                      # single tail -> feed start (not a fixpt)
            else:
                f[order[-1]] = order[0]                        # close the single S-cycle (count-defined)
            fmap[i] = f; starts[i] = order[0]
            cur = order[0]; traj[i, 0] = cur
            for t in range(1, self.k_vocab + 1):
                cur = f[cur]; traj[i, t] = cur
        answer = traj[ar, ks]
        keys = torch.arange(S)
        tbl = torch.empty(B, 2 * S, dtype=torch.long); tbl[:, 0::2] = keys.expand(B, S); tbl[:, 1::2] = fmap
        tl = 2 * S
        if view != "latent":
            raise NotImplementedError("iterperm_absorb supports the 'latent' view only")
        T = tl + 5
        inp = torch.full((B, T), self.PAD, dtype=torch.long); tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS; inp[:, 1:1 + tl] = tbl
        inp[:, 1 + tl] = self.SEP; inp[:, 2 + tl] = starts; inp[:, 3 + tl] = self.hop_token(ks)
        inp[:, 4 + tl] = self.ANS
        rpos = torch.full((B,), 4 + tl, dtype=torch.long); tgt[ar, rpos] = answer
        return Batch(inp, tgt, ks, traj, answer, rpos, view)


class IterPermUnary(IteratedPermutation):
    """iterperm with depth given in UNARY: k repeated MARK tokens instead of one categorical hop-token.

    The R1 depth-REPRESENTATION ablation: a categorical hop-token has an untrained embedding row at every
    unseen k (the diagnosed control wall); k identical MARK tokens have NO new rows at unseen k — the
    count is carried by input LENGTH, a constructed (not learned) code, like a CoT tape written in advance.
    Layout: [BOS, table(2S), SEP, start, MARK x k, ANS, PAD...]. 'latent' view only."""
    name = "iterperm_unary"

    def __init__(self, n_symbols=12, k_vocab=32, cycle_type="single"):
        super().__init__(n_symbols=n_symbols, k_vocab=k_vocab, cycle_type=cycle_type)
        self.MARK = self.THINK                                # reuse a reserved token id as the marker

    def sample(self, batch_size, k_min=1, k_max=8, ks=None, view="latent", device="cpu", seed=None, stride=1):
        if view != "latent":
            raise NotImplementedError("iterperm_unary supports the 'latent' view only")
        gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size
        ks, perms, starts, traj, answer = self._instances(B, k_min, k_max, ks, gen)
        ar = torch.arange(B)
        tbl = self._table(perms); tl = self.table_len
        T = 4 + tl + self.k_vocab                             # room for up to k_vocab markers
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS; inp[:, 1:1 + tl] = tbl
        inp[:, 1 + tl] = self.SEP; inp[:, 2 + tl] = starts
        base = 3 + tl
        pos = torch.arange(self.k_vocab)[None, :].expand(B, -1)
        markmask = pos < ks[:, None]
        block = torch.where(markmask, torch.full_like(pos, self.MARK), torch.full_like(pos, self.PAD))
        inp[:, base:base + self.k_vocab] = block
        rpos = base + ks                                      # ANS right after the k markers
        inp[ar, rpos] = self.ANS
        tgt[ar, rpos] = answer
        return Batch(inp, tgt, ks, traj, answer, rpos, view)


class ReachTarget:
    """PREDICATE termination (dichotomy v2): a marked target that does NOT absorb.

    Two chains under one single-cycle pi: a_t = pi^t(a0) chases a marked target tau (given in the input as
    a CONTENT token); b_t = pi^t(b0) is the payload track. Arrival is the PREDICATE a_L == tau; the answer
    is b_L — the payload at arrival. NOTHING absorbs: both chains keep moving past L (single cycle), so
    there is no fixed point for a convergence rule to catch; the stop must be computed by a position-
    invariant CONTENT comparison (is a_t == tau?). Contrast with until_sink (absorbing) and iterperm
    (count-defined): if a content-comparator halt extrapolates here, "content-detectable" generalizes from
    absorbing to predicate-detectable, fusing the halting law with the computation position-invariance law.

    Answer b_L is not copyable from the input (needs the chase to find L, and the B-track to know b_L).
    Deep-sup trajectory: t<L -> PAIR token encoding (a_t, b_t) [keeps BOTH tracks in the latent];
    t==L -> b_L (base symbol; the format switch is itself the arrival marker). 'latent' view only."""
    name = "reach_target"

    def __init__(self, n_symbols=10, k_vocab=32, **kw):
        self.S = n_symbols
        self.k_vocab = k_vocab
        self.SEP = self.S; self.ANS = self.S + 1; self.PAD = self.S + 2; self.BOS = self.S + 3
        self.PAIR0 = self.S + 4                              # pair id = PAIR0 + a*S + b
        self.vocab_size = self.S + 4 + self.S * self.S

    def pair_token(self, a, b):
        return self.PAIR0 + a * self.S + b

    def sample(self, batch_size, k_min=1, k_max=8, ks=None, view="latent", device="cpu", seed=None, stride=1):
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        B = batch_size; S = self.S
        Ls = (ks.clone() if ks is not None else torch.randint(k_min, k_max + 1, (B,), generator=g)).clamp(1, S - 1)
        fmap = torch.empty(B, S, dtype=torch.long)
        a0 = torch.empty(B, dtype=torch.long); taus = torch.empty(B, dtype=torch.long)
        b0 = torch.randint(0, S, (B,), generator=g)
        traj = torch.full((B, self.k_vocab + 1), -1, dtype=torch.long)
        answer = torch.empty(B, dtype=torch.long)
        for i in range(B):
            order = torch.randperm(S, generator=g)           # one random S-cycle: pi(order[j]) = order[j+1]
            f = torch.empty(S, dtype=torch.long)
            f[order] = torch.roll(order, -1)
            fmap[i] = f
            Li = int(Ls[i])
            ti = int(torch.randint(0, S, (1,), generator=g).item())
            taus[i] = order[ti]
            a0[i] = order[(ti - Li) % S]                     # start L hops before tau on the cycle
            a, b = int(a0[i]), int(b0[i])
            traj[i, 0] = self.pair_token(a, b)
            for t in range(1, self.k_vocab + 1):
                a, b = int(f[a]), int(f[b])
                if t < Li:
                    traj[i, t] = self.pair_token(a, b)       # mid-chase: supervise the PAIR
                elif t == Li:
                    traj[i, t] = b                           # arrival: supervise the bare payload = answer
                    answer[i] = b
                # t > Li stays -1 (unsupervised; the state keeps moving — nothing absorbs)
        ar = torch.arange(B)
        keys = torch.arange(S)
        tbl = torch.empty(B, 2 * S, dtype=torch.long); tbl[:, 0::2] = keys.expand(B, S); tbl[:, 1::2] = fmap
        tl = 2 * S
        if view != "latent":
            raise NotImplementedError("reach_target supports the 'latent' view only")
        # [BOS, table(2S), SEP, a0, b0, tau, ANS]  — tau sits at rpos-1 so the gate's hop_sig = CONTENT token
        T = tl + 6
        inp = torch.full((B, T), self.PAD, dtype=torch.long)
        tgt = torch.full((B, T), IGNORE, dtype=torch.long)
        inp[:, 0] = self.BOS; inp[:, 1:1 + tl] = tbl
        inp[:, 1 + tl] = self.SEP; inp[:, 2 + tl] = a0; inp[:, 3 + tl] = b0; inp[:, 4 + tl] = taus
        inp[:, 5 + tl] = self.ANS
        rpos = torch.full((B,), 5 + tl, dtype=torch.long)
        tgt[ar, rpos] = answer
        return Batch(inp, tgt, Ls, traj, answer, rpos, view)


TASKS = {
    "iterated_permutation": IteratedPermutation,
    "parity": Parity,
    "perm_composition": PermutationComposition,
    "until_sink": UntilSink,
    "until_sink_payload": UntilSinkPayload,
    "kv_recall": KeyValueRecall,
    "posidx_perm": PositionIndexedPermutation,
    "dual_perm": DualPermutation,
    "iterperm_recall": IterPermRecall,
    "iterperm_absorb": IterPermAbsorb,
    "iterperm_unary": IterPermUnary,
    "reach_target": ReachTarget,
}


def get_task(name, **kw):
    return TASKS[name](**kw)
