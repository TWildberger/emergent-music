"""Stage 2 agent: strictly online fast-weight 2-layer GRU micro-agent.

Initialised randomly at ``t = 0`` with zeroed output heads so initial
predictions are exact uniform ``1 / VOCAB`` (zero pre-trained musical priors).
Weights are adapted online within each episode via analytical BPTT + Adam over
an episode-local replay ring buffer of continuous relational note trajectories,
and hidden states are logged incrementally for 2D PCA representation geometry probes.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numba import njit

from .base import (
    N_PITCH,
    N_RHYTHM,
    PITCH_BINS_PER_OCT,
    RHYTHM_BINS_PER_OCT,
    VOCAB,
    detokenize,
    pitch_bin,
    rhythm_bin,
    tokenize,
    wundt,
)

IN_DIM = 9


def _embed_event(dl: float, dr: float, d: float, a: float, is_self: float) -> np.ndarray:
    """Continuous relational feature vector in R^9 (zero octave or 12-TET priors).

    Uses strictly non-periodic smooth basis functions over ``dl in [-2, +2]`` so
    no harmonic 2:1 octave equivalence is privileged over stretched timbres.
    """
    dl_c = float(np.clip(dl, -2.0, 2.0))
    dr_c = float(np.clip(dr, -2.5, 2.5))
    return np.array(
        [
            dl_c / 2.0,
            np.sin(0.5 * np.pi * dl_c),
            np.cos(0.5 * np.pi * dl_c),
            np.tanh(1.5 * dl_c),
            0.25 * dl_c * dl_c - 0.5,
            dr_c / 2.5,
            (float(d) - 0.6) / 0.6,
            2.0 * float(a) - 1.0,
            float(is_self),
        ],
        dtype=np.float64,
    )


@njit(cache=True)
def _sig_scalar(v: float) -> float:
    if v < -30.0:
        v = -30.0
    elif v > 30.0:
        v = 30.0
    return 1.0 / (1.0 + np.exp(-v))


@njit(cache=True)
def _gru_step_one(
    x_1: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    Wx1: np.ndarray,
    Wh1: np.ndarray,
    b1: np.ndarray,
    Wx2: np.ndarray,
    Wh2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    d = h1.shape[1]
    gx1 = x_1 @ Wx1 + b1
    gh1 = h1 @ Wh1
    h1_out = np.empty((1, d))
    for j in range(d):
        z = _sig_scalar(gx1[0, j] + gh1[0, j])
        r = _sig_scalar(gx1[0, d + j] + gh1[0, d + j])
        n = np.tanh(gx1[0, 2 * d + j] + r * gh1[0, 2 * d + j])
        h1_out[0, j] = (1.0 - z) * n + z * h1[0, j]

    gx2 = h1_out @ Wx2 + b2
    gh2 = h2 @ Wh2
    h2_out = np.empty((1, d))
    for j in range(d):
        z = _sig_scalar(gx2[0, j] + gh2[0, j])
        r = _sig_scalar(gx2[0, d + j] + gh2[0, d + j])
        n = np.tanh(gx2[0, 2 * d + j] + r * gh2[0, 2 * d + j])
        h2_out[0, j] = (1.0 - z) * n + z * h2[0, j]
    return h1_out, h2_out


@njit(cache=True)
def _gru_forward_batch(
    batch_x: np.ndarray,
    Wx1: np.ndarray,
    Wh1: np.ndarray,
    b1: np.ndarray,
    Wx2: np.ndarray,
    Wh2: np.ndarray,
    b2: np.ndarray,
):
    B, T, _ = batch_x.shape
    d = Wh1.shape[0]
    h1 = np.zeros((B, d))
    h2 = np.zeros((B, d))
    H1_prev = np.empty((T, B, d))
    H1_out = np.empty((T, B, d))
    Z1 = np.empty((T, B, d))
    R1 = np.empty((T, B, d))
    N1 = np.empty((T, B, d))
    GHN1 = np.empty((T, B, d))

    H2_prev = np.empty((T, B, d))
    H2_out = np.empty((B, T, d))
    Z2 = np.empty((T, B, d))
    R2 = np.empty((T, B, d))
    N2 = np.empty((T, B, d))
    GHN2 = np.empty((T, B, d))

    for t in range(T):
        H1_prev[t] = h1
        xt = np.ascontiguousarray(batch_x[:, t, :])
        gx1 = xt @ Wx1 + b1
        gh1 = h1 @ Wh1
        h1_next = np.empty((B, d))
        for b in range(B):
            for j in range(d):
                z = _sig_scalar(gx1[b, j] + gh1[b, j])
                r = _sig_scalar(gx1[b, d + j] + gh1[b, d + j])
                ghn = gh1[b, 2 * d + j]
                n = np.tanh(gx1[b, 2 * d + j] + r * ghn)
                Z1[t, b, j] = z
                R1[t, b, j] = r
                N1[t, b, j] = n
                GHN1[t, b, j] = ghn
                h1_next[b, j] = (1.0 - z) * n + z * h1[b, j]
        h1 = h1_next
        H1_out[t] = h1

        H2_prev[t] = h2
        gx2 = h1 @ Wx2 + b2
        gh2 = h2 @ Wh2
        h2_next = np.empty((B, d))
        for b in range(B):
            for j in range(d):
                z = _sig_scalar(gx2[b, j] + gh2[b, j])
                r = _sig_scalar(gx2[b, d + j] + gh2[b, d + j])
                ghn = gh2[b, 2 * d + j]
                n = np.tanh(gx2[b, 2 * d + j] + r * ghn)
                Z2[t, b, j] = z
                R2[t, b, j] = r
                N2[t, b, j] = n
                GHN2[t, b, j] = ghn
                val = (1.0 - z) * n + z * h2[b, j]
                h2_next[b, j] = val
                H2_out[b, t, j] = val
        h2 = h2_next

    return H2_out, H1_prev, H1_out, Z1, R1, N1, GHN1, H2_prev, Z2, R2, N2, GHN2


@njit(cache=True)
def _gru_backward_batch(
    dh2_all: np.ndarray,
    batch_x: np.ndarray,
    Wx2: np.ndarray,
    Wh1: np.ndarray,
    Wh2: np.ndarray,
    H1_prev: np.ndarray,
    H1_out: np.ndarray,
    Z1: np.ndarray,
    R1: np.ndarray,
    N1: np.ndarray,
    GHN1: np.ndarray,
    H2_prev: np.ndarray,
    Z2: np.ndarray,
    R2: np.ndarray,
    N2: np.ndarray,
    GHN2: np.ndarray,
):
    B, T, d_in = batch_x.shape
    d = Wh1.shape[0]
    dWx1 = np.zeros((d_in, 3 * d))
    dWh1 = np.zeros((d, 3 * d))
    db1 = np.zeros(3 * d)
    dWx2 = np.zeros((d, 3 * d))
    dWh2 = np.zeros((d, 3 * d))
    db2 = np.zeros(3 * d)

    dh1_next = np.zeros((B, d))
    dh2_next = np.zeros((B, d))
    dgx2 = np.empty((B, 3 * d))
    dgh2 = np.empty((B, 3 * d))
    dgx1 = np.empty((B, 3 * d))
    dgh1 = np.empty((B, 3 * d))

    Wx2_T = np.ascontiguousarray(Wx2.T)
    Wh2_T = np.ascontiguousarray(Wh2.T)
    Wh1_T = np.ascontiguousarray(Wh1.T)

    for t in range(T - 1, -1, -1):
        dh2 = dh2_next + dh2_all[:, t, :]
        for b in range(B):
            for j in range(d):
                g = dh2[b, j]
                z = Z2[t, b, j]
                r = R2[t, b, j]
                n = N2[t, b, j]
                hp = H2_prev[t, b, j]
                ghn = GHN2[t, b, j]

                dz = g * (hp - n) * z * (1.0 - z)
                dn = g * (1.0 - z) * (1.0 - n * n)
                dr = (dn * ghn) * r * (1.0 - r)

                dgx2[b, j] = dz
                dgx2[b, d + j] = dr
                dgx2[b, 2 * d + j] = dn
                dgh2[b, j] = dz
                dgh2[b, d + j] = dr
                dgh2[b, 2 * d + j] = dn * r
                db2[j] += dz
                db2[d + j] += dr
                db2[2 * d + j] += dn

        h1_t = H1_out[t]
        h2_p = H2_prev[t]
        dWx2 += h1_t.T @ dgx2
        dWh2 += h2_p.T @ dgh2
        dh2_next = dh2 * Z2[t] + dgh2 @ Wh2_T

        dh1 = dh1_next + dgx2 @ Wx2_T
        for b in range(B):
            for j in range(d):
                g = dh1[b, j]
                z = Z1[t, b, j]
                r = R1[t, b, j]
                n = N1[t, b, j]
                hp = H1_prev[t, b, j]
                ghn = GHN1[t, b, j]

                dz = g * (hp - n) * z * (1.0 - z)
                dn = g * (1.0 - z) * (1.0 - n * n)
                dr = (dn * ghn) * r * (1.0 - r)

                dgx1[b, j] = dz
                dgx1[b, d + j] = dr
                dgx1[b, 2 * d + j] = dn
                dgh1[b, j] = dz
                dgh1[b, d + j] = dr
                dgh1[b, 2 * d + j] = dn * r
                db1[j] += dz
                db1[d + j] += dr
                db1[2 * d + j] += dn

        xt = np.ascontiguousarray(batch_x[:, t, :])
        h1_p = H1_prev[t]
        dWx1 += xt.T @ dgx1
        dWh1 += h1_p.T @ dgh1
        dh1_next = dh1 * Z1[t] + dgh1 @ Wh1_T

    return dWx1, dWh1, db1, dWx2, dWh2, db2


@njit(cache=True, fastmath=True)
def _adam_update_flat(
    p: np.ndarray,
    g: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    scale: float,
    b1: float,
    b2: float,
    step_lr: float,
    inv_s_bc2: float,
    eps: float,
) -> None:
    pf = p.ravel()
    gf = g.ravel()
    mf = m.ravel()
    vf = v.ravel()
    c1 = (1.0 - b1) * scale
    c2 = (1.0 - b2) * scale * scale
    for i in range(pf.shape[0]):
        gi = gf[i]
        mi = b1 * mf[i] + c1 * gi
        vi = b2 * vf[i] + c2 * gi * gi
        mf[i] = mi
        vf[i] = vi
        pf[i] -= step_lr * mi / (np.sqrt(vi) * inv_s_bc2 + eps)


class _TwoLayerGRU:
    """Vectorised 2-layer GRU + factored/joint logit head with exact BPTT."""

    def __init__(self, d_model: int = 64, lr: float = 0.015, seed: int = 0):
        self.d = d_model
        self.lr = lr
        rng = np.random.default_rng(seed)

        def init_w(r: int, c: int) -> np.ndarray:
            return rng.normal(0.0, np.sqrt(1.0 / max(1, r)), size=(r, c))

        # Layer 1: (IN_DIM + d) -> 3*d gates [z, r, n]; candidate uses r * (h @ Whn)
        self.Wx1 = init_w(IN_DIM, 3 * d_model)
        self.Wh1 = init_w(d_model, 3 * d_model)
        self.b1 = np.zeros(3 * d_model)

        # Layer 2: (d + d) -> 3*d
        self.Wx2 = init_w(d_model, 3 * d_model)
        self.Wh2 = init_w(d_model, 3 * d_model)
        self.b2 = np.zeros(3 * d_model)

        # Zero-initialised factored + joint residual head => exact uniform at t=0
        self.Wp = np.zeros((d_model, N_PITCH))
        self.bp = np.zeros(N_PITCH)
        self.Wr = np.zeros((d_model, N_RHYTHM))
        self.br = np.zeros(N_RHYTHM)
        self.Wj = np.zeros((d_model, VOCAB))

        self.params = [
            self.Wx1, self.Wh1, self.b1,
            self.Wx2, self.Wh2, self.b2,
            self.Wp, self.bp, self.Wr, self.br, self.Wj,
        ]
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self._step = 0

    def step_hidden(
        self, x_1: np.ndarray, h1: np.ndarray, h2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single O(1) incremental step for ``x_1: (1, IN_DIM)``, ``h1/h2: (1, D)``."""
        return _gru_step_one(
            x_1, h1, h2, self.Wx1, self.Wh1, self.b1, self.Wx2, self.Wh2, self.b2
        )

    def _head_probs(self, h: np.ndarray) -> np.ndarray:
        """``h: (B, D)`` -> normalised joint probabilities ``(B, VOCAB)``."""
        up = h @ self.Wp + self.bp  # (B, N_PITCH)
        ur = h @ self.Wr + self.br  # (B, N_RHYTHM)
        joint = (up[:, :, None] + ur[:, None, :]).reshape(h.shape[0], VOCAB) + 0.25 * (h @ self.Wj)
        joint = joint - joint.max(axis=1, keepdims=True)
        e = np.exp(joint)
        return e / e.sum(axis=1, keepdims=True)

    def forward_hidden(self, seq_x: np.ndarray) -> np.ndarray:
        """``seq_x: (T, IN_DIM)`` -> final top-layer hidden state ``(D,)``."""
        if seq_x.shape[0] == 0:
            return np.zeros(self.d)
        H2, *_ = _gru_forward_batch(
            seq_x[None, :, :], self.Wx1, self.Wh1, self.b1, self.Wx2, self.Wh2, self.b2
        )
        return H2[0, -1]

    def predict(self, seq_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(probs_over_vocab, h2_final)`` for a single context ``(T, IN_DIM)``."""
        if seq_x.shape[0] == 0:
            h2 = np.zeros((1, self.d))
        else:
            h2 = self.forward_hidden(seq_x)[None, :]
        return self._head_probs(h2)[0], h2[0]

    def predict_batch(self, batch_x: np.ndarray) -> np.ndarray:
        """Return ``(B, VOCAB)`` probabilities for equal-length contexts ``(B, T, IN_DIM)``."""
        H2, *_ = _gru_forward_batch(
            batch_x, self.Wx1, self.Wh1, self.b1, self.Wx2, self.Wh2, self.b2
        )
        return self._head_probs(np.ascontiguousarray(H2[:, -1, :]))

    def loss_and_grads(self, batch_x: np.ndarray, targets: np.ndarray):
        """BPTT cross-entropy loss (nats) and parameter gradients."""
        B, T, _ = batch_x.shape
        H2, H1_prev, H1_out, Z1, R1, N1, GHN1, H2_prev, Z2, R2, N2, GHN2 = _gru_forward_batch(
            batch_x, self.Wx1, self.Wh1, self.b1, self.Wx2, self.Wh2, self.b2
        )

        mask = targets >= 0
        valid = int(mask.sum())
        if valid == 0:
            return 0.0, [np.zeros_like(p) for p in self.params]
        inv_n = 1.0 / float(valid)

        H_v = np.ascontiguousarray(H2[mask])  # (V, D)
        tok_v = targets[mask]  # (V,)
        P_v = self._head_probs(H_v)  # (V, VOCAB)
        rows = np.arange(valid)
        tp = tok_v // N_RHYTHM
        tr = tok_v % N_RHYTHM
        t_mid = tp * N_RHYTHM + tr
        t_lo = np.maximum(0, tp - 1) * N_RHYTHM + tr
        t_hi = np.minimum(N_PITCH - 1, tp + 1) * N_RHYTHM + tr

        step_ce = (
            0.84 * np.log(np.clip(P_v[rows, t_mid], 1e-15, 1.0))
            + 0.08 * np.log(np.clip(P_v[rows, t_lo], 1e-15, 1.0))
            + 0.08 * np.log(np.clip(P_v[rows, t_hi], 1e-15, 1.0))
        )
        loss = -float(step_ce.sum()) * inv_n

        G_v = P_v * inv_n
        G_v[rows, t_mid] -= 0.84 * inv_n
        G_v[rows, t_lo] -= 0.08 * inv_n
        G_v[rows, t_hi] -= 0.08 * inv_n

        G_grid = G_v.reshape(valid, N_PITCH, N_RHYTHM)
        gp = np.ascontiguousarray(G_grid.sum(axis=2))
        gr = np.ascontiguousarray(G_grid.sum(axis=1))

        dWp = H_v.T @ gp
        dbp = gp.sum(axis=0)
        dWr = H_v.T @ gr
        dbr = gr.sum(axis=0)
        dWj = 0.25 * (H_v.T @ G_v)

        dh2_all = np.zeros((B, T, self.d))
        dh2_all[mask] = gp @ self.Wp.T + gr @ self.Wr.T + 0.25 * (G_v @ self.Wj.T)

        dWx1, dWh1, db1, dWx2, dWh2, db2 = _gru_backward_batch(
            dh2_all,
            batch_x,
            self.Wx2,
            self.Wh1,
            self.Wh2,
            H1_prev,
            H1_out,
            Z1,
            R1,
            N1,
            GHN1,
            H2_prev,
            Z2,
            R2,
            N2,
            GHN2,
        )
        grads = [dWx1, dWh1, db1, dWx2, dWh2, db2, dWp, dbp, dWr, dbr, dWj]
        return float(loss), grads

    def step_adam(self, grads: list[np.ndarray], clip_norm: float = 2.0) -> None:
        total_norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1.0, clip_norm / max(total_norm, 1e-12))
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        step_lr = self.lr / (1.0 - b1**self._step)
        inv_s_bc2 = 1.0 / np.sqrt(1.0 - b2**self._step)
        for p, g, m, v in zip(self.params, grads, self._m, self._v):
            _adam_update_flat(p, g, m, v, scale, b1, b2, step_lr, inv_s_bc2, eps)


class NeuralAgent:
    """Stage 2 online neural micro-agent sharing the Stage 1 Agent protocol."""

    def __init__(
        self,
        idx: int,
        n_agents: int,
        *,
        d_model: int = 64,
        context_len: int = 8,
        mu: float = 0.5,
        s_star: float = 3.0,
        sigma_s: float = 1.2,
        mode: str = "split",
        lr: float = 0.02,
        replay_size: int = 128,
        batch_size: int = 6,
        train_every: int = 1,
        boredom_weight: float = 1.0,
        hidden_log_max: int = 20_000,
        seed: int = 0,
    ):
        self.idx = idx
        self.n_agents = n_agents
        self.d_model = d_model
        self.context_len = context_len
        self.mu = mu
        self.s_star = s_star
        self.sigma_s = sigma_s
        self.mode = mode
        self.wundt_clip = 1.5
        self.boredom_weight = boredom_weight
        self.rhythm_share = 0.35
        self.batch_size = batch_size
        self.train_every = max(1, int(train_every))
        self._obs_count = 0
        self._rng = np.random.default_rng(seed)

        self.net = _TwoLayerGRU(d_model=d_model, lr=lr, seed=seed)
        self._voice_x = [deque(maxlen=context_len) for _ in range(n_agents)]
        self._voice_tok = [deque(maxlen=context_len) for _ in range(n_agents)]
        self._h1 = np.zeros((n_agents, d_model))
        self._h2 = np.zeros((n_agents, d_model))
        self._rep_cap = max(1, int(replay_size))
        self._rep_x: list[np.ndarray | None] = [None] * self._rep_cap
        self._rep_y: list[np.ndarray | None] = [None] * self._rep_cap
        self._rep_self = np.zeros(self._rep_cap, dtype=bool)
        self._rep_head = 0
        self._rep_len = 0
        self.hidden_log: deque[tuple[np.ndarray, float, float, int]] = deque(maxlen=hidden_log_max)
        self._p: np.ndarray | None = None

    def _ctx_array(self, voice: int, as_self: bool) -> np.ndarray:
        items = list(self._voice_x[voice])
        if not items:
            return np.zeros((0, IN_DIM))
        arr = np.stack(items, axis=0).copy()
        arr[:, -1] = 1.0 if as_self else 0.0
        return arr

    def _push_replay(self, seq_x: np.ndarray, seq_y: np.ndarray, is_self_flag: bool) -> None:
        h = self._rep_head
        self._rep_x[h] = seq_x
        self._rep_y[h] = seq_y
        self._rep_self[h] = is_self_flag
        self._rep_head = (h + 1) % self._rep_cap
        if self._rep_len < self._rep_cap:
            self._rep_len += 1

    def observe(self, voice: int, dl: float, dr: float, d: float = 0.5, a: float = 0.7) -> None:
        tok = int(tokenize(dl, dr))
        is_self = 1.0 if voice == self.idx else 0.0
        emb = _embed_event(dl, dr, d, a, is_self)

        if len(self._voice_x[voice]) >= 1:
            seq_x = np.stack(list(self._voice_x[voice]), axis=0)
            prev_toks = list(self._voice_tok[voice])
            seq_y = np.array(prev_toks[1:] + [tok], dtype=np.int64)
            self._push_replay(seq_x, seq_y, voice == self.idx)

        self._voice_x[voice].append(emb)
        self._voice_tok[voice].append(tok)
        self._p = None

        self._obs_count += 1
        if self._rep_len > 0 and (self._obs_count % self.train_every == 0):
            self._train_step()

        h1_v, h2_v = self.net.step_hidden(
            emb[None, :],
            np.ascontiguousarray(self._h1[voice : voice + 1]),
            np.ascontiguousarray(self._h2[voice : voice + 1]),
        )
        self._h1[voice] = h1_v[0]
        self._h2[voice] = h2_v[0]
        self.hidden_log.append((h2_v[0].copy(), float(dl), float(dr), int(voice)))

    def _train_step(self) -> None:
        n_rep = self._rep_len
        k = min(self.batch_size, n_rep)
        latest = (self._rep_head - 1) % self._rep_cap
        picks = [latest]
        if k > 1 and n_rep > 1:
            if n_rep < self._rep_cap:
                cand_idx = np.arange(n_rep - 1)
            else:
                cand_idx = np.delete(np.arange(self._rep_cap), latest)
            self_flags = self._rep_self[cand_idx]
            w_self = max(0.05, float(self.mu))
            w_ens = max(0.05, float(1.0 - self.mu))
            weights = np.where(self_flags, w_self, w_ens)
            weights /= weights.sum()
            extra = self._rng.choice(cand_idx, size=min(k - 1, cand_idx.size), replace=False, p=weights)
            picks.extend(int(i) for i in extra)

        T = max(self._rep_x[i].shape[0] for i in picks)  # type: ignore[union-attr]
        B = len(picks)
        bx = np.zeros((B, T, IN_DIM))
        by = np.full((B, T), -1, dtype=np.int64)
        for b, idx in enumerate(picks):
            sx = self._rep_x[idx]
            sy = self._rep_y[idx]
            assert sx is not None and sy is not None
            L = sx.shape[0]
            bx[b, :L, :] = sx
            by[b, :L] = sy
        _, grads = self.net.loss_and_grads(bx, by)
        self.net.step_adam(grads)

    def begin_turn(self) -> None:
        own_len = len(self._voice_x[self.idx])
        if own_len > 0:
            if self.n_agents > 1 and self.mu < 1.0:
                ctx_self = self._ctx_array(self.idx, as_self=True)
                ctx_ens = ctx_self.copy()
                ctx_ens[:, -1] = 0.0
                ps = self.net.predict_batch(np.stack([ctx_self, ctx_ens], axis=0))
                self._p = self.mu * ps[0] + (1.0 - self.mu) * ps[1]
            else:
                self._p, _ = self.net.predict(self._ctx_array(self.idx, as_self=True))
        else:
            p_self, _ = self.net.predict(np.zeros((0, IN_DIM)))
            if self.n_agents > 1 and self.mu < 1.0:
                other_ps = [
                    self.net.predict(self._ctx_array(v, as_self=False))[0]
                    for v in range(self.n_agents)
                    if v != self.idx and len(self._voice_x[v]) > 0
                ]
                p_ens = np.mean(other_ps, axis=0) if other_ps else p_self
                self._p = self.mu * p_self + (1.0 - self.mu) * p_ens
            else:
                self._p = p_self
        self._p = self._p / self._p.sum()

    def surprisal(self, dl, dr) -> np.ndarray:
        if self._p is None:
            self.begin_turn()
        return -np.log2(np.clip(self._p[tokenize(dl, dr)], 1e-15, 1.0))

    def curiosity(self, dl: np.ndarray, dr: np.ndarray) -> np.ndarray:
        if self._p is None:
            self.begin_turn()
        bw = self.boredom_weight
        if self.mode == "split":
            g = self._p.reshape(N_PITCH, N_RHYTHM)
            s_p = -np.log2(np.clip(g.sum(axis=1)[pitch_bin(dl)], 1e-15, 1.0))
            s_r = -np.log2(np.clip(g.sum(axis=0)[rhythm_bin(dr)], 1e-15, 1.0))
            r = self.rhythm_share
            return wundt(s_p, (1.0 - r) * self.s_star, self.sigma_s, self.wundt_clip, bw) + wundt(
                s_r, r * self.s_star, self.sigma_s, self.wundt_clip, bw
            )
        # Joint Wundt. Compression progress ("cp") is not implemented for neural agents;
        # make_agent and the lab reject it, so this branch is only reached with mode="wundt".
        return wundt(
            self.surprisal(dl, dr),
            self.s_star,
            self.sigma_s,
            clip_sigmas=self.wundt_clip,
            boredom_weight=bw,
        )

    def propose(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if self._p is None:
            self.begin_turn()
        cdf = np.cumsum(self._p)
        toks = np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1]), VOCAB - 1)
        dl, dr = detokenize(toks)
        jitter = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(-0.35, 0.35, n))
        dl = dl + jitter / PITCH_BINS_PER_OCT
        r_jitter = np.where(rng.random(n) < 0.45, 0.0, rng.uniform(-0.30, 0.30, n))
        dr = dr + r_jitter / RHYTHM_BINS_PER_OCT
        return dl, dr

    def representation_pca(self, n_components: int = 2) -> dict:
        """2D PCA probe over logged hidden states to inspect emergent pitch geometry."""
        if len(self.hidden_log) < max(3, n_components):
            return {
                "coords": np.zeros((len(self.hidden_log), n_components)),
                "explained_variance_ratio": np.zeros(n_components),
                "dl": np.array([x[1] for x in self.hidden_log]),
                "dr": np.array([x[2] for x in self.hidden_log]),
                "voice": np.array([x[3] for x in self.hidden_log], dtype=np.int64),
            }
        H = np.stack([x[0] for x in self.hidden_log], axis=0)
        Hc = H - H.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Hc, full_matrices=False)
        var = S**2
        total = var.sum()
        ratio = var[:n_components] / total if total > 0 else np.zeros(n_components)
        coords = U[:, :n_components] * S[:n_components]
        return {
            "coords": coords,
            "explained_variance_ratio": ratio,
            "dl": np.array([x[1] for x in self.hidden_log]),
            "dr": np.array([x[2] for x in self.hidden_log]),
            "voice": np.array([x[3] for x in self.hidden_log], dtype=np.int64),
        }
