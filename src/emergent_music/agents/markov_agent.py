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


def _kernel_smooth(p: np.ndarray, wp: float = 0.15, wr: float = 0.10) -> np.ndarray:
    """Leak a little probability to neighbouring pitch / rhythm bins.

    Similar continuations are similarly expected, which is what gives the
    Wundt curve a graded middle ground between "certain" and "never seen".
    """
    g = p.reshape(N_PITCH, N_RHYTHM)
    out = (1.0 - 2.0 * wp) * g
    out[1:] += wp * g[:-1]
    out[:-1] += wp * g[1:]
    out[0] += wp * g[0]
    out[-1] += wp * g[-1]
    g = out
    out = (1.0 - 2.0 * wr) * g
    out[:, 1:] += wr * g[:, :-1]
    out[:, :-1] += wr * g[:, 1:]
    out[:, 0] += wr * g[:, 0]
    out[:, -1] += wr * g[:, -1]
    return out.ravel()


class BackoffModel:
    """Variable-order Markov model with recursive Dirichlet backoff.

    ``P_k(z | ctx_k) = (c_k(z) + m_k * P_{k-1}(z)) / (n_k + m_k)`` with
    pseudo-count mass ``m_k = conc * (distinct continuations seen in ctx_k)``
    (Witten-Bell-style: contexts that have been followed by many different
    things keep more mass for novelty, so surprisal is graded rather than
    all-or-nothing). Bottoms out in a product of (kernel-smoothed) pitch and
    rhythm marginals and then uniform. Zero counts => uniform over the vocab.
    """

    def __init__(self, max_order: int = 4, conc: float = 1.0):
        self.max_order = max_order
        self.conc = conc
        # tables[k]: context tuple of length k -> [ {token: count}, total ]
        self.tables: list[dict] = [dict() for _ in range(max_order + 1)]
        self.pitch = np.zeros(N_PITCH)
        self.rhythm = np.zeros(N_RHYTHM)
        self.n = 0.0

    def update(self, ctx: tuple, token: int, w: float = 1.0) -> None:
        self.pitch[token // N_RHYTHM] += w
        self.rhythm[token % N_RHYTHM] += w
        self.n += w
        for k in range(min(len(ctx), self.max_order) + 1):
            key = ctx[len(ctx) - k:] if k else ()
            entry = self.tables[k].get(key)
            if entry is None:
                entry = self.tables[k][key] = [{}, 0.0]
            entry[0][token] = entry[0].get(token, 0.0) + w
            entry[1] += w

    def _base(self) -> np.ndarray:
        c = self.conc
        pp = (self.pitch + c / N_PITCH) / (self.n + c)
        pr = (self.rhythm + c / N_RHYTHM) / (self.n + c)
        return np.outer(pp, pr).ravel()

    def dist(self, ctx: tuple) -> np.ndarray:
        """Dense predictive distribution over the whole vocabulary."""
        p = self._base()
        c = self.conc
        for k in range(min(len(ctx), self.max_order) + 1):
            entry = self.tables[k].get(ctx[len(ctx) - k:] if k else ())
            if entry is None or entry[1] <= 0.0:
                break
            m = c * len(entry[0])
            p *= m / (entry[1] + m)
            inv = 1.0 / (entry[1] + m)
            for tok, cnt in entry[0].items():
                p[tok] += cnt * inv
        return _kernel_smooth(p)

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
    ):
        self.idx = idx
        self.mu = mu
        self.s_star = s_star
        self.sigma_s = sigma_s
        self.mode = mode
        self.cp_span = cp_span
        self.wundt_clip = 1.5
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
            return wundt(s_p, (1.0 - r) * self.s_star, self.sigma_s, self.wundt_clip) + wundt(
                s_r, r * self.s_star, self.sigma_s, self.wundt_clip
            )
        return wundt(self.surprisal(dl, dr), self.s_star, self.sigma_s, clip_sigmas=self.wundt_clip)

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
        # continuous jitter inside the bin: the predictor is coarse, the
        # acoustic terms then pick the exact tuning
        dl = dl + rng.uniform(-0.5, 0.5, n) / PITCH_BINS_PER_OCT
        dr = dr + rng.uniform(-0.5, 0.5, n) / RHYTHM_BINS_PER_OCT
        return dl, dr
