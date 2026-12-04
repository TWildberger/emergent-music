"""Acoustic niche partitioning: ERB spectral crowding and onset (hocket) masking.

All functions take exact continuous pitches / times (spec pitfall: never
discretise before the acoustic terms).
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True, inline="always")
def erb(f: float) -> float:
    """Equivalent rectangular bandwidth (Glasberg & Moore) in Hz."""
    return 24.7 * (4.37 * f / 1000.0 + 1.0)


@njit(cache=True, fastmath=True)
def spectral_crowding(
    cand_l: np.ndarray,
    t_now: float,
    win_l: np.ndarray,
    win_t: np.ndarray,
    tau_mem: float,
    sigma_erb: float,
    f_ref: float,
) -> np.ndarray:
    """C_spec: recency-weighted Gaussian overlap (in ERB units) with other voices."""
    out = np.zeros(cand_l.shape[0])
    W = win_l.shape[0]
    if W == 0:
        return out
    wf = np.empty(W)
    ww = np.empty(W)
    for j in range(W):
        wf[j] = f_ref * 2.0 ** win_l[j]
        ww[j] = np.exp(-(t_now - win_t[j]) / tau_mem)
    for c in range(cand_l.shape[0]):
        f0 = f_ref * 2.0 ** cand_l[c]
        s = 0.0
        for j in range(W):
            z = (f0 - wf[j]) / (sigma_erb * erb(0.5 * (f0 + wf[j])))
            if abs(z) < 6.0:
                s += ww[j] * np.exp(-0.5 * z * z)
        out[c] = s
    return out


@njit(cache=True, fastmath=True)
def onset_sync(cand_t: np.ndarray, other_t: np.ndarray, sigma_t: float) -> np.ndarray:
    """C_sync: Gaussian coincidence of candidate onsets with other voices' onsets."""
    out = np.zeros(cand_t.shape[0])
    for c in range(cand_t.shape[0]):
        s = 0.0
        for j in range(other_t.shape[0]):
            z = (cand_t[c] - other_t[j]) / sigma_t
            if abs(z) < 6.0:
                s += np.exp(-0.5 * z * z)
        out[c] = s
    return out


def boundary(cand_l: np.ndarray, k: float = 0.05, center: float = 2.0) -> np.ndarray:
    """C_bound: gentle quadratic pull toward the middle of the audible range."""
    return k * (cand_l - center) ** 2


def tempo_boundary(cand_dt: np.ndarray, k: float = 0.08, center_dt: float = 0.35) -> np.ndarray:
    """Gentle quadratic pull in log-IOI space preventing boundary pinning at DT_MIN/DT_MAX."""
    return k * np.log2(cand_dt / center_dt) ** 2
