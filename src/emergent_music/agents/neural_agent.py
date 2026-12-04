"""Stage 2 agent: strictly online fast-weight 2-layer GRU micro-agent.

Initialised randomly at ``t = 0`` with zeroed output heads so initial
predictions are exact uniform ``1 / VOCAB`` (zero pre-trained musical priors).
Weights are adapted online within each episode via analytical BPTT + Adam over
an episode-local replay ring buffer of continuous relational note trajectories,
and hidden states are logged for 2D PCA representation geometry probes.
"""

from __future__ import annotations

from collections import deque

import numpy as np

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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _embed_event(dl: float, dr: float, d: float, a: float, is_self: float) -> np.ndarray:
    """Continuous relational feature vector in R^9 (no discrete pitch grid)."""
    dl_c = float(np.clip(dl, -2.0, 2.0))
    dr_c = float(np.clip(dr, -2.5, 2.5))
    return np.array(
        [
            dl_c / 2.0,
            np.sin(np.pi * dl_c),
            np.cos(np.pi * dl_c),
            np.sin(2.0 * np.pi * dl_c),  # continuous octave periodicity (2:1), zero 12-TET prior
            np.cos(2.0 * np.pi * dl_c),
            dr_c / 2.5,
            (float(d) - 0.6) / 0.6,
            2.0 * float(a) - 1.0,
            float(is_self),
        ],
        dtype=np.float64,
    )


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

    @staticmethod
    def _cell_fwd(x: np.ndarray, h_prev: np.ndarray, Wx: np.ndarray, Wh: np.ndarray, b: np.ndarray):
        """One GRU step on batch ``x: (B, D_in)``, ``h_prev: (B, D)``."""
        d = h_prev.shape[1]
        gx = x @ Wx + b
        gh = h_prev @ Wh
        z = _sigmoid(gx[:, :d] + gh[:, :d])
        r = _sigmoid(gx[:, d : 2 * d] + gh[:, d : 2 * d])
        pre_n = gx[:, 2 * d :] + r * gh[:, 2 * d :]
        n = np.tanh(pre_n)
        h = (1.0 - z) * n + z * h_prev
        cache = (x, h_prev, z, r, n, gh[:, 2 * d :], Wh)
        return h, cache

    @staticmethod
    def _cell_bwd(dh: np.ndarray, cache):
        x, h_prev, z, r, n, gh_n, Wh = cache
        d = h_prev.shape[1]
        dz_raw = dh * (h_prev - n) * z * (1.0 - z)
        dn_raw = dh * (1.0 - z) * (1.0 - n * n)
        dr_raw = (dn_raw * gh_n) * r * (1.0 - r)

        dgx = np.concatenate([dz_raw, dr_raw, dn_raw], axis=1)
        dgh = np.concatenate([dz_raw, dr_raw, dn_raw * r], axis=1)

        dWx = x.T @ dgx
        dWh = h_prev.T @ dgh
        db = dgx.sum(axis=0)
        dh_prev = dh * z + dgh @ Wh.T
        return dgx, dWx, dWh, db, dh_prev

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
        h1 = np.zeros((1, self.d))
        h2 = np.zeros((1, self.d))
        for t in range(seq_x.shape[0]):
            h1, _ = self._cell_fwd(seq_x[t : t + 1], h1, self.Wx1, self.Wh1, self.b1)
            h2, _ = self._cell_fwd(h1, h2, self.Wx2, self.Wh2, self.b2)
        return h2[0]

    def predict(self, seq_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(probs_over_vocab, h2_final)`` for a single context ``(T, IN_DIM)``."""
        if seq_x.shape[0] == 0:
            h2 = np.zeros((1, self.d))
        else:
            h2 = self.forward_hidden(seq_x)[None, :]
        return self._head_probs(h2)[0], h2[0]

    def loss_and_grads(self, batch_x: np.ndarray, targets: np.ndarray):
        """BPTT cross-entropy loss (nats) and parameter gradients.

        ``batch_x`` has shape ``(B, T, IN_DIM)``; ``targets`` has shape ``(B, T)``
        of integer token ids in ``[0, VOCAB)`` (or ``-1`` for padded positions).
        """
        B, T, _ = batch_x.shape
        h1 = np.zeros((B, self.d))
        h2 = np.zeros((B, self.d))
        c1_list, c2_list, h2_list = [], [], []
        for t in range(T):
            h1, c1 = self._cell_fwd(batch_x[:, t, :], h1, self.Wx1, self.Wh1, self.b1)
            h2, c2 = self._cell_fwd(h1, h2, self.Wx2, self.Wh2, self.b2)
            c1_list.append(c1)
            c2_list.append(c2)
            h2_list.append(h2)

        grads = [np.zeros_like(p) for p in self.params]
        (dWx1, dWh1, db1, dWx2, dWh2, db2, dWp, dbp, dWr, dbr, dWj) = grads

        valid = (targets >= 0).sum()
        if valid == 0:
            return 0.0, grads
        inv_n = 1.0 / float(valid)
        loss = 0.0
        dh1_next = np.zeros((B, self.d))
        dh2_next = np.zeros((B, self.d))

        for t in range(T - 1, -1, -1):
            tok = targets[:, t]
            mask = tok >= 0
            dh2 = dh2_next.copy()
            if mask.any():
                h_t = h2_list[t]
                P = self._head_probs(h_t)
                idx = np.where(mask)[0]
                tp = tok[idx] // N_RHYTHM
                tr = tok[idx] % N_RHYTHM
                t_mid = tp * N_RHYTHM + tr
                t_lo = np.maximum(0, tp - 1) * N_RHYTHM + tr
                t_hi = np.minimum(N_PITCH - 1, tp + 1) * N_RHYTHM + tr
                step_ce = (
                    0.84 * np.log(np.clip(P[idx, t_mid], 1e-15, 1.0))
                    + 0.08 * np.log(np.clip(P[idx, t_lo], 1e-15, 1.0))
                    + 0.08 * np.log(np.clip(P[idx, t_hi], 1e-15, 1.0))
                )
                loss -= step_ce.sum() * inv_n

                G = np.zeros_like(P)
                G[idx] = P[idx]
                # light Gaussian label smoothing across +-1 pitch bin for continuous generalisation
                np.add.at(G, (idx, t_mid), -0.84)
                np.add.at(G, (idx, t_lo), -0.08)
                np.add.at(G, (idx, t_hi), -0.08)
                G *= inv_n

                G_grid = G.reshape(B, N_PITCH, N_RHYTHM)
                gp = G_grid.sum(axis=2)  # (B, N_PITCH)
                gr = G_grid.sum(axis=1)  # (B, N_RHYTHM)

                dWp += h_t.T @ gp
                dbp += gp.sum(axis=0)
                dWr += h_t.T @ gr
                dbr += gr.sum(axis=0)
                dWj += 0.25 * (h_t.T @ G)
                dh2 += gp @ self.Wp.T + gr @ self.Wr.T + 0.25 * (G @ self.Wj.T)

            dgx2, dwx2, dwh2, d_b2, dh2_next = self._cell_bwd(dh2, c2_list[t])
            dWx2 += dwx2
            dWh2 += dwh2
            db2 += d_b2
            dh1 = dh1_next + dgx2 @ self.Wx2.T

            dgx1, dwx1, dwh1, d_b1, dh1_next = self._cell_bwd(dh1, c1_list[t])
            dWx1 += dwx1
            dWh1 += dwh1
            db1 += d_b1

        return float(loss), grads

    def step_adam(self, grads: list[np.ndarray], clip_norm: float = 2.0) -> None:
        total_norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1.0, clip_norm / max(total_norm, 1e-12))
        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1**self._step
        bc2 = 1.0 - b2**self._step
        for p, g, m, v in zip(self.params, grads, self._m, self._v):
            gs = g * scale
            m *= b1
            m += (1.0 - b1) * gs
            v *= b2
            v += (1.0 - b2) * (gs * gs)
            p -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + eps)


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
        self.rhythm_share = 0.35
        self.batch_size = batch_size
        self._rng = np.random.default_rng(seed)

        self.net = _TwoLayerGRU(d_model=d_model, lr=lr, seed=seed)
        # Per-voice sliding windows of continuous event embeddings and relational tokens
        self._voice_x = [deque(maxlen=context_len) for _ in range(n_agents)]
        self._voice_tok = [deque(maxlen=context_len) for _ in range(n_agents)]
        # Episode-local replay ring buffer of (seq_x, seq_target_tok, is_self)
        self._replay: deque = deque(maxlen=replay_size)
        # Logged hidden representations for PCA topology probing
        # (bounded: keeps the most recent states so long live sessions don't grow without limit)
        self.hidden_log: deque[tuple[np.ndarray, float, float, int]] = deque(maxlen=hidden_log_max)
        self._p: np.ndarray | None = None

    def _ctx_array(self, voice: int, as_self: bool) -> np.ndarray:
        items = list(self._voice_x[voice])
        if not items:
            return np.zeros((0, IN_DIM))
        arr = np.stack(items, axis=0).copy()
        arr[:, -1] = 1.0 if as_self else 0.0
        return arr

    def observe(self, voice: int, dl: float, dr: float, d: float = 0.5, a: float = 0.7) -> None:
        tok = int(tokenize(dl, dr))
        is_self = 1.0 if voice == self.idx else 0.0
        emb = _embed_event(dl, dr, d, a, is_self)

        # If this voice already has context, push a supervised continuation transition
        if len(self._voice_x[voice]) >= 1:
            seq_x = np.stack(list(self._voice_x[voice]), axis=0)
            prev_toks = list(self._voice_tok[voice])
            # Targets are next-step tokens aligned to each prefix step in seq_x
            seq_y = np.array(prev_toks[1:] + [tok], dtype=np.int64)
            self._replay.append((seq_x, seq_y, voice == self.idx))

        self._voice_x[voice].append(emb)
        self._voice_tok[voice].append(tok)
        self._p = None

        # Online fast-weight SGD/Adam update weighted by mu (self vs ensemble)
        if self._replay:
            self._train_step()

        # Log post-observation hidden representation for geometry probes
        _, h_last = self.net.predict(self._ctx_array(voice, voice == self.idx))
        self.hidden_log.append((h_last.copy(), float(dl), float(dr), int(voice)))

    def _train_step(self) -> None:
        n_rep = len(self._replay)
        k = min(self.batch_size, n_rep)
        # Always include the latest experience + random replay samples
        picks = [n_rep - 1]
        if k > 1 and n_rep > 1:
            weights = np.array(
                [max(0.05, self.mu if item[2] else (1.0 - self.mu)) for item in list(self._replay)[:-1]],
                dtype=np.float64,
            )
            weights /= weights.sum()
            extra = self._rng.choice(n_rep - 1, size=min(k - 1, n_rep - 1), replace=False, p=weights)
            picks.extend(int(i) for i in extra)

        T = max(self._replay[i][0].shape[0] for i in picks)
        B = len(picks)
        bx = np.zeros((B, T, IN_DIM))
        by = np.full((B, T), -1, dtype=np.int64)
        for b, idx in enumerate(picks):
            sx, sy, _ = self._replay[idx]
            L = sx.shape[0]
            bx[b, :L, :] = sx
            by[b, :L] = sy
        _, grads = self.net.loss_and_grads(bx, by)
        self.net.step_adam(grads)

    def begin_turn(self) -> None:
        p_self, _ = self.net.predict(self._ctx_array(self.idx, as_self=True))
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
        if self.mode == "split":
            g = self._p.reshape(N_PITCH, N_RHYTHM)
            s_p = -np.log2(np.clip(g.sum(axis=1)[pitch_bin(dl)], 1e-15, 1.0))
            s_r = -np.log2(np.clip(g.sum(axis=0)[rhythm_bin(dr)], 1e-15, 1.0))
            r = self.rhythm_share
            return wundt(s_p, (1.0 - r) * self.s_star, self.sigma_s, self.wundt_clip) + wundt(
                s_r, r * self.s_star, self.sigma_s, self.wundt_clip
            )
        # Joint Wundt. Compression progress ("cp") is not implemented for neural agents;
        # make_agent and the lab reject it, so this branch is only reached with mode="wundt".
        return wundt(self.surprisal(dl, dr), self.s_star, self.sigma_s, clip_sigmas=self.wundt_clip)

    def propose(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        if self._p is None:
            self.begin_turn()
        cdf = np.cumsum(self._p)
        toks = np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1]), VOCAB - 1)
        dl, dr = detokenize(toks)
        jitter = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(-0.35, 0.35, n))
        dl = dl + jitter / PITCH_BINS_PER_OCT
        dr = dr + rng.uniform(-0.35, 0.35, n) / RHYTHM_BINS_PER_OCT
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
