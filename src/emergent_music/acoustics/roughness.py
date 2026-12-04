"""Plomp-Levelt / Sethares sensory roughness on exact continuous frequencies.

Nothing in here knows about scales or tunings: the only inputs are partial
frequencies and amplitudes. Consonant intervals fall out as minima of the
resulting dissonance curve for a given overtone structure ``f_k = f0 * k**alpha``.
"""

from __future__ import annotations

import numpy as np
from numba import njit

F_REF = 65.406  # Hz, l = 0 (C2). l is log2(f0 / F_REF) in octaves.

# Past this many critical-band units a partial pair contributes < 2e-5 of peak.
_X_CUTOFF = 3.0


@njit(cache=True, fastmath=True, inline="always")
def pair_roughness(f1: float, a1: float, f2: float, a2: float) -> float:
    """Roughness of two sine partials (Sethares 1993 parameterisation)."""
    fmin = min(f1, f2)
    x = (0.24 / (0.0207 * fmin + 18.96)) * abs(f1 - f2)
    return min(a1, a2) * (np.exp(-3.51 * x) - np.exp(-5.75 * x))


@njit(cache=True)
def partial_table(K: int, alpha: float, rho: float):
    """Per-partial frequency multiplier k**alpha, amplitude rho**(k-1), sqrt(k)."""
    mult = np.empty(K)
    amp = np.empty(K)
    sqk = np.empty(K)
    for k in range(K):
        mult[k] = (k + 1.0) ** alpha
        amp[k] = rho**k
        sqk[k] = np.sqrt(k + 1.0)
    return mult, amp, sqk


@njit(cache=True, fastmath=True)
def spectrum_roughness(freqs: np.ndarray, amps: np.ndarray) -> float:
    """Total pairwise roughness of one set of partials."""
    total = 0.0
    n = freqs.shape[0]
    for p in range(n):
        for q in range(p + 1, n):
            total += pair_roughness(freqs[p], amps[p], freqs[q], amps[q])
    return total


@njit(cache=True, fastmath=True)
def dissonance_curve(
    cents: np.ndarray,
    f0: float = 261.63,
    alpha: float = 1.0,
    K: int = 8,
    rho: float = 0.75,
    cross_only: bool = False,
) -> np.ndarray:
    """Sethares dissonance of two identical-timbre tones ``cents`` apart.

    With ``cross_only`` the (interval-independent-ish) roughness inside each
    tone is dropped, leaving only what the *pairing* contributes -- this is
    what an agent actually controls when it picks a pitch against a sounding note.
    """
    mult, amp, _ = partial_table(K, alpha, rho)
    out = np.empty(cents.shape[0])
    for i in range(cents.shape[0]):
        f1 = f0 * 2.0 ** (cents[i] / 1200.0)
        total = 0.0
        for p in range(K):
            for q in range(K):
                total += pair_roughness(f0 * mult[p], amp[p], f1 * mult[q], amp[q])
        if not cross_only:
            for p in range(K):
                for q in range(p + 1, K):
                    total += pair_roughness(f0 * mult[p], amp[p], f0 * mult[q], amp[q])
                    total += pair_roughness(f1 * mult[p], amp[p], f1 * mult[q], amp[q])
        out[i] = total
    return out


def local_minima(cents: np.ndarray, curve: np.ndarray, min_depth: float = 0.0):
    """Cents positions of strict interior local minima of a sampled curve.

    ``min_depth`` filters by prominence: the minimum must sit at least that far
    below the lower of the two flanking maxima.
    """
    idx = np.where((curve[1:-1] < curve[:-2]) & (curve[1:-1] <= curve[2:]))[0] + 1
    if min_depth <= 0.0:
        return cents[idx]
    keep = []
    for i in idx:
        left = i
        while left > 0 and curve[left - 1] >= curve[left]:
            left -= 1
        right = i
        while right < len(curve) - 1 and curve[right + 1] >= curve[right]:
            right += 1
        if min(curve[left], curve[right]) - curve[i] >= min_depth:
            keep.append(i)
    return cents[np.array(keep, dtype=int)]


@njit(cache=True, fastmath=True)
def candidate_roughness(
    cand_l: np.ndarray,
    cand_d: np.ndarray,
    t_now: float,
    act_l: np.ndarray,
    act_a: np.ndarray,
    act_t0: np.ndarray,
    act_d: np.ndarray,
    alpha: float,
    K: int,
    rho: float,
    M: int,
    f_ref: float,
) -> np.ndarray:
    """Time-averaged roughness of each candidate note against sounding notes.

    Spec 3.2: M-point quadrature over [t_now, t_now + d] with both the
    candidate's and the sounding notes' partial envelopes decaying. The
    candidate is evaluated at unit amplitude, so loudness is neither a cheap
    way to buy "consonance" (silent-collapse pitfall) nor rewarded.
    """
    C = cand_l.shape[0]
    A = act_l.shape[0]
    out = np.zeros(C)
    if A == 0:
        return out
    mult, pamp, sqk = partial_table(K, alpha, rho)

    # flat list of sounding partials that are still audible at t_now
    pf = np.empty(A * K)
    pa = np.empty(A * K)
    pr = np.empty(A * K)
    P = 0
    for j in range(A):
        fj = f_ref * 2.0 ** act_l[j]
        age = t_now - act_t0[j]
        for k in range(K):
            rate = sqk[k] / act_d[j]
            amp = act_a[j] * pamp[k] * np.exp(-age * rate)
            if amp > 2e-3:
                pf[P] = fj * mult[k]
                pa[P] = amp
                pr[P] = rate
                P += 1
    if P == 0:
        return out

    ca = np.empty((M, K))
    am = np.empty((M, P))
    for c in range(C):
        f0 = f_ref * 2.0 ** cand_l[c]
        dc = cand_d[c]
        for m in range(M):
            dt = dc * (m + 0.5) / M
            for k in range(K):
                ca[m, k] = pamp[k] * np.exp(-dt * sqk[k] / dc)
            for q in range(P):
                am[m, q] = pa[q] * np.exp(-dt * pr[q])
        total = 0.0
        for k in range(K):
            fk = f0 * mult[k]
            for q in range(P):
                fo = pf[q]
                fmin = min(fk, fo)
                x = (0.24 / (0.0207 * fmin + 18.96)) * abs(fk - fo)
                if x < _X_CUTOFF:
                    w = 0.0
                    for m in range(M):
                        w += min(ca[m, k], am[m, q])
                    total += w * (np.exp(-3.51 * x) - np.exp(-5.75 * x))
        out[c] = total / M
    return out
