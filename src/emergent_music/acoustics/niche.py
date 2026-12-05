"""Acoustic niche partitioning: overtone-aware ERB crowding, self-habituation,
onset (hocket) masking, and shared echoic pulse entrainment.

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
    alpha: float = 1.0,
    K_crowd: int = 4,
    rho: float = 0.75,
) -> np.ndarray:
    """C_spec: recency-weighted overtone-aware ERB overlap with other voices.

    Accounts for the first ``K_crowd`` partials ``f_0 * k**alpha`` weighted by
    ``rho**(k - 1)``, normalised so ``K_crowd = 1`` matches fundamental-only
    crowding identically while ``K_crowd > 1`` captures upper-partial masking
    and stretched-timbre (``alpha != 1``) register interactions.
    """
    C = cand_l.shape[0]
    out = np.zeros(C)
    W = win_l.shape[0]
    if W == 0 or K_crowd <= 0:
        return out

    mult = np.empty(K_crowd)
    pamp = np.empty(K_crowd)
    norm = 0.0
    for k in range(K_crowd):
        mult[k] = (k + 1.0) ** alpha
        ak = rho**k
        pamp[k] = ak
        norm += ak * ak
    inv_norm = 1.0 / norm

    P = W * K_crowd
    pf = np.empty(P)
    pw = np.empty(P)
    idx = 0
    for j in range(W):
        f_base = f_ref * (2.0 ** win_l[j])
        wj = np.exp(-(t_now - win_t[j]) / tau_mem)
        for k in range(K_crowd):
            pf[idx] = f_base * mult[k]
            pw[idx] = wj * pamp[k]
            idx += 1

    for c in range(C):
        f0 = f_ref * (2.0 ** cand_l[c])
        s = 0.0
        for k in range(K_crowd):
            fk = f0 * mult[k]
            ak = pamp[k]
            for p in range(P):
                fo = pf[p]
                denom = sigma_erb * erb(0.5 * (fk + fo))
                z = (fk - fo) / denom
                if abs(z) < 5.5:
                    s += ak * pw[p] * np.exp(-0.5 * z * z)
        out[c] = s * inv_norm
    return out


@njit(cache=True, fastmath=True)
def self_habituation(
    cand_l: np.ndarray,
    t_now: float,
    self_l: np.ndarray,
    self_t: np.ndarray,
    tau_hab: float,
    sigma_erb_self: float,
    f_ref: float,
) -> np.ndarray:
    """Stimulus-specific adaptation (SSA) on a voice's own recent pitch channel.

    Models slow saturating synaptic fatigue within narrow ``sigma_erb_self``
    channels decaying with time constant ``tau_hab``, prompting melodic rotation
    among remembered consonant scale degrees rather than single-pitch stasis.
    """
    C = cand_l.shape[0]
    out = np.zeros(C)
    W = self_l.shape[0]
    if W == 0:
        return out
    sf = np.empty(W)
    sw = np.empty(W)
    for j in range(W):
        sf[j] = f_ref * (2.0 ** self_l[j])
        sw[j] = np.exp(-(t_now - self_t[j]) / tau_hab)
    for c in range(C):
        f0 = f_ref * (2.0 ** cand_l[c])
        s = 0.0
        for j in range(W):
            z = (f0 - sf[j]) / (sigma_erb_self * erb(0.5 * (f0 + sf[j])))
            if abs(z) < 4.5:
                s += sw[j] * np.exp(-0.5 * z * z)
        out[c] = (1.3 * s) / (2.2 + s)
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


@njit(cache=True, fastmath=True)
def pulse_entrainment(
    cand_t: np.ndarray,
    win_t: np.ndarray,
    tau_pulse: float = 6.0,
    sigma_pulse: float = 0.025,
    eta_sync: float = 0.0,
    t_now: float = -1.0,
) -> np.ndarray:
    """Echoic IOI & continuous neural-oscillator pulse resonance (zero BPM priors).

    Couples a continuous log-period oscillator bank over ``[0.15, 1.20]`` s driven
    by recency-weighted ensemble onsets ``win_t`` with direct phase resonance across
    recent inter-onset intervals ``(1.0, 0.5, 2.0, 1.5, 2.0/3.0)``. When
    ``eta_sync > 0`` (hocket), binary/sub-pulse interlocking is elevated while
    ``onset_sync`` prevents 0-lag collision; when ``eta_sync <= 0``, integer
    pulse alignment dominates.
    """
    C = cand_t.shape[0]
    out = np.zeros(C)
    W = win_t.shape[0]
    if W < 2:
        return out

    t_ref = win_t[W - 1] if t_now < 0.0 else t_now
    M = 48 if W > 48 else W
    start = W - M
    wt = np.empty(M)
    ww = np.empty(M)
    w_sum = 0.0
    for j in range(M):
        tj = win_t[start + j]
        wt[j] = tj
        wj = np.exp(-(t_ref - tj) / tau_pulse)
        ww[j] = wj
        w_sum += wj
    if w_sum <= 1e-12:
        return out
    inv_w = 1.0 / w_sum

    # 1. Continuous log-period oscillator bank (no hardcoded tempo grid)
    B = 36
    p_min = 0.15
    log_step = np.log(1.20 / p_min) / (B - 1)
    periods = np.empty(B)
    re_z = np.empty(B)
    im_z = np.empty(B)
    amp3 = np.empty(B)
    two_pi = 2.0 * np.pi

    best_b = 0
    best_a = -1.0
    for b in range(B):
        pb = p_min * np.exp(b * log_step)
        periods[b] = pb
        inv_p = two_pi / pb
        rc = 0.0
        rs = 0.0
        for j in range(M):
            ang = wt[j] * inv_p
            rc += ww[j] * np.cos(ang)
            rs += ww[j] * np.sin(ang)
        rc *= inv_w
        rs *= inv_w
        re_z[b] = rc
        im_z[b] = rs
        a2 = rc * rc + rs * rs
        a3 = a2 * np.sqrt(a2)
        amp3[b] = a3
        if a3 > best_a:
            best_a = a3
            best_b = b

    p_dom = periods[best_b]
    phi_dom = np.arctan2(im_z[best_b], re_z[best_b])
    coh = np.sqrt(re_z[best_b] * re_z[best_b] + im_z[best_b] * im_z[best_b])

    # 2. Recent ensemble IOIs for direct subdivision/multiple resonance
    K_ioi = 0
    anc = np.empty(32)
    per_arr = np.empty(32)
    per_w = np.empty(32)
    m_lo = M - 8 if M > 8 else 1
    for m in range(m_lo, M):
        tm = wt[m]
        for k in range(m - 1, max(-1, m - 5), -1):
            ioi = tm - wt[k]
            if 0.10 <= ioi <= 1.60 and K_ioi < 32:
                anc[K_ioi] = tm
                per_arr[K_ioi] = ioi
                per_w[K_ioi] = ww[m]
                K_ioi += 1

    ratios = (1.0, 0.5, 2.0, 1.5, 2.0 / 3.0)
    r_weights_hocket = (0.95, 0.85, 0.45, 0.20, 0.20)
    r_weights_groove = (1.00, 0.35, 0.50, 0.20, 0.15)
    inv_sig = 1.0 / sigma_pulse

    for c in range(C):
        tc = cand_t[c]
        acc = 0.0
        w_tot = 1e-9
        for b in range(B):
            ab = amp3[b]
            ang = two_pi * tc / periods[b]
            acc += ab * (re_z[b] * np.cos(ang) + im_z[b] * np.sin(ang))
            w_tot += ab
        bank = acc / w_tot

        dphi = two_pi * tc / p_dom - phi_dom
        c1 = np.cos(dphi)
        c2 = 2.0 * c1 * c1 - 1.0
        vm1 = np.exp(4.5 * (c1 - 1.0))
        vm2 = np.exp(4.5 * (c2 - 1.0))
        if eta_sync > 0.0:
            dom = coh * (0.65 * vm1 + 0.60 * vm2)
        else:
            dom = coh * (0.95 * vm1 + 0.30 * vm2)

        ioi_s = 0.0
        ioi_w = 1e-9
        for p in range(K_ioi):
            dt_p = tc - anc[p]
            if dt_p <= 0.04:
                continue
            P0 = per_arr[p]
            best_r = 0.0
            for r_idx in range(5):
                Pm = P0 * ratios[r_idx]
                if 0.13 <= Pm <= 1.80:
                    n_int = np.floor(dt_p / Pm + 0.5)
                    if n_int >= 1.0:
                        err = abs(dt_p - n_int * Pm) * inv_sig
                        if err < 3.0:
                            rw = r_weights_hocket[r_idx] if eta_sync > 0.0 else r_weights_groove[r_idx]
                            val = rw * np.exp(-0.5 * err * err)
                            if val > best_r:
                                best_r = val
            ioi_s += per_w[p] * best_r
            ioi_w += per_w[p]

        out[c] = 2.0 * bank + 2.6 * dom + 0.7 * (ioi_s / ioi_w)
    return out


def boundary(cand_l: np.ndarray, k: float = 0.05, center: float = 2.0) -> np.ndarray:
    """C_bound: gentle quadratic pull toward the middle of the audible range."""
    return k * (cand_l - center) ** 2


def tempo_boundary(cand_dt: np.ndarray, k: float = 0.08, center_dt: float = 0.35) -> np.ndarray:
    """Gentle quadratic pull in log-IOI space preventing boundary pinning at DT_MIN/DT_MAX."""
    return k * np.log2(cand_dt / center_dt) ** 2
