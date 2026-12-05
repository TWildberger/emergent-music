"""Stage 1 agent: Dirichlet-smoothed variable-order Markov predictors + curiosity.

Each agent keeps two tabula-rasa models over relational tokens:

* ``self``  -- trained only on its own voice (ostinato / self-consistency)
* ``ens``   -- trained on every voice's within-voice token stream, each with
  its own context. Because tokens are relational, a figure played by another
  voice in another register raises the probability of *this* agent continuing
  the same figure -- that is the route to imitation / call-and-response.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .base import (
    N_PITCH, N_RHYTHM, PITCH_BINS_PER_OCT, RHYTHM_BINS_PER_OCT, VOCAB,
    detokenize, pitch_bin, rhythm_bin, tokenize, wundt,
)


def _smooth_1d(v: np.ndarray, w: float = 0.18, passes: int = 2) -> np.ndarray:
    """Reflecting 3-tap smoothing on a 1D marginal. Preserves exact uniformity."""
    out = v.copy()
    for _ in range(passes):
        nxt = (1.0 - 2.0 * w) * out
        nxt[1:] += w * out[:-1]
        nxt[:-1] += w * out[1:]
        nxt[0] += w * out[0]
        nxt[-1] += w * out[-1]
        out = nxt
    return out


class BackoffModel:
    """Variable-order Markov model with recursive Dirichlet backoff.

    ``P_k(z | ctx_k) = (c_k(z) + m_k * P_{k-1}(z)) / (n_k + m_k)`` with
    pseudo-count mass ``m_k = conc * (distinct continuations seen in ctx_k)``
    (Witten-Bell-style). Bottoms out in a product of kernel-smoothed pitch and
    rhythm marginals so nearby intervals share prior plausibility without
    preventing repeated exact patterns from saturating toward zero surprisal.
    """

    def __init__(self, max_order: int = 4, conc: float = 1.0, prior_floor: float = 0.04):
        self.max_order = max_order
        self.conc = conc
        self.prior_floor = prior_floor
        # tables[k]: context tuple of length k -> [ {token: count}, total ]
        self.tables: list[dict] = [dict() for _ in range(max_order + 1)]
        self.pitch = np.zeros(N_PITCH)
        self.rhythm = np.zeros(N_RHYTHM)
        self.n = 0.0

    def update(self, ctx: tuple, token: int, w: float = 1.0) -> None:
        self.pitch[token // N_RHYTHM] = max(0.0, self.pitch[token // N_RHYTHM] + w)
        self.rhythm[token % N_RHYTHM] = max(0.0, self.rhythm[token % N_RHYTHM] + w)
        self.n = max(0.0, self.n + w)
        for k in range(min(len(ctx), self.max_order) + 1):
            key = ctx[len(ctx) - k:] if k else ()
            entry = self.tables[k].get(key)
            if entry is None:
                if w <= 0.0:
                    continue
                entry = self.tables[k][key] = [{}, 0.0]
            new_cnt = entry[0].get(token, 0.0) + w
            if new_cnt <= 1e-12:
                entry[0].pop(token, None)
            else:
                entry[0][token] = new_cnt
            entry[1] = max(0.0, entry[1] + w)
            if entry[1] <= 1e-12:
                self.tables[k].pop(key, None)

    def _base(self) -> np.ndarray:
        c = self.conc
        pp = (self.pitch + c / N_PITCH) / (self.n + c)
        pr = _smooth_1d((self.rhythm + c / N_RHYTHM) / (self.n + c), w=0.10, passes=1)
        return np.outer(pp, pr).ravel()

    def dist(self, ctx: tuple) -> np.ndarray:
        """Dense predictive distribution over the whole vocabulary."""
        base = self._base()
        if self.n <= 0.0:
            return base
        p = base.copy()
        c = self.conc
        # Start at k=1 since _base() already provides the smoothed unigram prior;
        # k=0 joint adjustments are blended lightly so unigrams are not double-discounted.
        e0 = self.tables[0].get(())
        if e0 is not None and e0[1] > 0.0 and e0[0]:
            m0 = c * max(1, len(e0[0]))
            inv0 = 1.0 / (e0[1] + m0)
            p *= m0 * inv0
            for tok, cnt in e0[0].items():
                p[tok] += cnt * inv0
        for k in range(1, min(len(ctx), self.max_order) + 1):
            entry = self.tables[k].get(ctx[len(ctx) - k:])
            if entry is None or entry[1] <= 0.0 or not entry[0]:
                break
            m = c * len(entry[0])
            inv = 1.0 / (entry[1] + m)
            p *= m * inv
            for tok, cnt in entry[0].items():
                p[tok] += cnt * inv
        floor = self.prior_floor * (self.n / (self.n + c))
        if floor > 0.0:
            escape = 0.7 * base + (0.3 / VOCAB)
            p = (1.0 - floor) * p + floor * escape
        return p / p.sum()

    def prob(self, ctx: tuple, token: int) -> float:
        return float(self.dist(ctx)[token])


class MarkovAgent:
    def __init__(
        self,
        idx: int,
        n_agents: int,
        *,
        context_len: int = 4,
        mu: float = 0.5,
        s_star: float = 2.2,
        sigma_s: float = 1.2,
        mode: str = "wundt",
        conc: float = 1.0,
        cp_span: int = 6,
        boredom_weight: float = 1.0,
    ):
        self.idx = idx
        self.mu = mu
        self.s_star = s_star
        self.sigma_s = sigma_s
        self.mode = mode
        self.cp_span = cp_span
        self.wundt_clip = 1.5
        self.boredom_weight = boredom_weight
        self.rhythm_share = 0.35
        self.self_model = BackoffModel(context_len, conc)
        self.ens_model = BackoffModel(context_len, conc)
        self.ctx = [deque(maxlen=context_len) for _ in range(n_agents)]
        self._recent: deque = deque(maxlen=cp_span)  # own (ctx, token) pairs
        self._p: np.ndarray | None = None

    # -- learning ---------------------------------------------------------
    def observe(self, voice: int, dl: float, dr: float, d: float = 0.0, a: float = 0.0) -> None:
        token = int(tokenize(dl, dr))
        ctx = tuple(self.ctx[voice])
        self.ens_model.update(ctx, token)
        if voice == self.idx:
            self.self_model.update(ctx, token)
            self._recent.append((ctx, token))
        self.ctx[voice].append(token)
        self._p = None

    # -- prediction -------------------------------------------------------
    def _mixture(self, ctx: tuple) -> np.ndarray:
        return self.mu * self.self_model.dist(ctx) + (1.0 - self.mu) * self.ens_model.dist(ctx)

    def begin_turn(self) -> None:
        self._p = self._mixture(tuple(self.ctx[self.idx]))

    def surprisal(self, dl, dr) -> np.ndarray:
        """Surprisal in bits of continuing own voice with (dl, dr)."""
        if self._p is None:
            self.begin_turn()
        return -np.log2(self._p[tokenize(dl, dr)])

    def curiosity(self, dl: np.ndarray, dr: np.ndarray) -> np.ndarray:
        if self.mode == "cp":
            return self._compression_progress(tokenize(dl, dr))
        if self.mode == "split":
            # separate inverted-U for the pitch and the rhythm channel, so the
            # surprisal budget cannot be met by one channel alone
            if self._p is None:
                self.begin_turn()
            g = self._p.reshape(N_PITCH, N_RHYTHM)
            s_p = -np.log2(g.sum(axis=1)[pitch_bin(dl)])
            s_r = -np.log2(g.sum(axis=0)[rhythm_bin(dr)])
            r = self.rhythm_share
            bw = self.boredom_weight
            return wundt(s_p, (1.0 - r) * self.s_star, self.sigma_s, self.wundt_clip, bw) + wundt(
                s_r, r * self.s_star, self.sigma_s, self.wundt_clip, bw
            )
        return wundt(
            self.surprisal(dl, dr),
            self.s_star,
            self.sigma_s,
            clip_sigmas=self.wundt_clip,
            boredom_weight=self.boredom_weight,
        )

    def _recent_logp(self) -> float:
        return sum(np.log2(self._mixture(c)[z]) for c, z in self._recent)

    def _compression_progress(self, tokens: np.ndarray) -> np.ndarray:
        """Gain in log-likelihood of own recent history if the candidate were
        learned (Schmidhuber-style compression progress), in bits."""
        out = np.zeros(len(tokens))
        if not self._recent:
            return out
        before = self._recent_logp()
        ctx = tuple(self.ctx[self.idx])
        for tok in np.unique(tokens):
            tok = int(tok)
            self.self_model.update(ctx, tok, 1.0)
            self.ens_model.update(ctx, tok, 1.0)
            gain = self._recent_logp() - before
            self.self_model.update(ctx, tok, -1.0)
            self.ens_model.update(ctx, tok, -1.0)
            out[tokens == tok] = gain
        return out

    def propose(self, n: int, rng: np.random.Generator):
        if self._p is None:
            self.begin_turn()
        cdf = np.cumsum(self._p)
        toks = np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1]), VOCAB - 1)
        dl, dr = detokenize(toks)
        # fine continuous jitter inside the bin so acoustics can tune exact consonance
        # without random-walking off the emerging pitch set
        jitter = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(-0.35, 0.35, n))
        dl = dl + jitter / PITCH_BINS_PER_OCT
        r_jitter = np.where(rng.random(n) < 0.45, 0.0, rng.uniform(-0.30, 0.30, n))
        dr = dr + r_jitter / RHYTHM_BINS_PER_OCT
        return dl, dr
