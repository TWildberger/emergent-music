"""Polyphonic additive overtone synthesizer.

Renders exactly the partial model the agents optimise against (spec 3.1):
``f_k = f0 * k**alpha``, amplitude ``a * rho**(k-1)``, per-partial exponential
decay with time constant ``d / sqrt(k)``. Partials at or above Nyquist are
dropped (band-limited by construction, so no aliasing), a short raised-cosine
attack removes onset clicks, and each agent gets a fixed constant-power pan.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit

from .roughness import F_REF


@njit(cache=True, fastmath=True)
def _render(
    out: np.ndarray,
    t0: np.ndarray,
    stop_sample: np.ndarray,
    l: np.ndarray,
    d: np.ndarray,
    a: np.ndarray,
    gain_l: np.ndarray,
    gain_r: np.ndarray,
    sr: float,
    alpha: float,
    K: int,
    rho: float,
    attack: float,
    release: float,
    tail_tcs: float,
    f_ref: float,
) -> None:
    n_total = out.shape[0]
    two_pi = 2.0 * np.pi
    n_att = max(1, int(attack * sr))
    n_rel = max(1, int(release * sr))
    for e in range(t0.shape[0]):
        start = int(t0[e] * sr)
        if start >= n_total:
            continue
        f0 = f_ref * 2.0 ** l[e]
        has_choke = stop_sample[e] < n_total
        choke_len = (stop_sample[e] - start) + n_rel if has_choke else n_total
        for k in range(1, K + 1):
            fk = f0 * k**alpha
            if fk >= 0.45 * sr:
                break
            tau = d[e] / np.sqrt(k)
            amp = a[e] * rho ** (k - 1)
            natural_n = int(tail_tcs * tau * sr)
            choked = has_choke and choke_len < natural_n
            n = min(choke_len if choked else natural_n, n_total - start)
            if n <= 0:
                continue
            rel_start = n - n_rel if choked and n > n_rel else n
            w = two_pi * fk / sr
            decay = np.exp(-1.0 / (tau * sr))
            env = amp
            for i in range(n):
                s = env * np.sin(w * i)
                if i < n_att:
                    s *= 0.5 - 0.5 * np.cos(np.pi * i / n_att)
                if i >= rel_start:
                    s *= 0.5 + 0.5 * np.cos(np.pi * (i - rel_start) / max(1, n - rel_start))
                out[start + i, 0] += gain_l[e] * s
                out[start + i, 1] += gain_r[e] * s
                env *= decay


def agent_pans(n_agents: int, width: float = 0.8) -> np.ndarray:
    """Pan positions in [-width, width], spread evenly across agents."""
    if n_agents == 1:
        return np.zeros(1)
    return np.linspace(-width, width, n_agents)


def _voice_stop_samples(t0: np.ndarray, agent: np.ndarray, sr: int, n_total: int) -> np.ndarray:
    stop_s = np.full(t0.shape[0], n_total, dtype=np.int64)
    for v in np.unique(agent):
        idx = np.where(agent == v)[0]
        idx = idx[np.argsort(t0[idx])]
        if idx.size > 1:
            stop_s[idx[:-1]] = np.minimum((t0[idx[1:]] * sr).astype(np.int64), n_total)
    return stop_s


def render_events(
    t0,
    l,
    d,
    a,
    agent,
    *,
    n_agents: int | None = None,
    alpha: float = 1.0,
    K: int = 8,
    rho: float = 0.75,
    sr: int = 44100,
    attack: float = 0.004,
    release: float = 0.018,
    tail: float = 2.0,
    peak: float = 0.89,
) -> np.ndarray:
    """Render note events to stereo float32 PCM, shape (n_samples, 2)."""
    t0 = np.asarray(t0, dtype=np.float64)
    l = np.asarray(l, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    agent = np.asarray(agent, dtype=np.int64)
    if t0.size == 0:
        return np.zeros((int(tail * sr), 2), dtype=np.float32)
    if n_agents is None:
        n_agents = int(agent.max()) + 1
    n_total = int((t0.max() + tail) * sr)
    stop_s = _voice_stop_samples(t0, agent, sr, n_total)
    theta = (agent_pans(n_agents)[agent] + 1.0) * (np.pi / 4.0)
    out = np.zeros((n_total, 2), dtype=np.float64)
    _render(
        out, t0, stop_s, l, d, a, np.cos(theta), np.sin(theta),
        float(sr), alpha, K, rho, attack, release, 7.0, F_REF,
    )
    m = np.abs(out).max()
    if m > 0:
        out *= peak / m
    return out.astype(np.float32)


def write_wav(path: str | Path, pcm: np.ndarray, sr: int = 44100) -> Path:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), pcm, sr, subtype="PCM_16")
    return path
