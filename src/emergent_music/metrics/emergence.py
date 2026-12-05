"""Quantitative emergence metrics (spec section 4).

Everything takes plain arrays (onset ``t``, log-pitch ``l`` in octaves,
``agent`` ids) so it works on any event source, not just the engine.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..agents.base import N_PITCH, pitch_bin

# ---------------------------------------------------------------------------
# 1. Scale crystallisation


def pitch_class_density(
    l, sigma_cents: float = 15.0, n_bins: int = 1200, alpha: float = 1.0
) -> np.ndarray:
    """Circular Gaussian KDE over (pseudo-)octave-folded pitch; sums to 1 over ``n_bins``.

    Bandwidth scales as ``sigma_cents * alpha`` so ``pitch_entropy`` has identical
    angular resolution across stretched and compressed pseudo-octaves ``alpha != 1``.
    """
    l = np.asarray(l, dtype=float)
    period_cents = 1200.0 * alpha
    eff_sigma = sigma_cents * alpha
    hist = np.bincount((np.mod(l / alpha, 1.0) * n_bins).astype(int) % n_bins, minlength=n_bins).astype(float)
    if hist.sum() == 0:
        return np.full(n_bins, 1.0 / n_bins)
    k = np.arange(n_bins)
    dist = np.minimum(k, n_bins - k) * (period_cents / n_bins)
    kern = np.exp(-0.5 * (dist / eff_sigma) ** 2)
    dens = np.fft.irfft(np.fft.rfft(hist) * np.fft.rfft(kern), n_bins)
    dens = np.clip(dens, 0.0, None)
    return dens / dens.sum()


def entropy_bits(p) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def pitch_entropy(
    l, sigma_cents: float = 15.0, n_bins: int = 1200, alpha: float = 1.0
) -> float:
    """H_pitch in bits. Uniform (no scale) = log2(n_bins) = 10.23 for 1200 bins."""
    return entropy_bits(pitch_class_density(l, sigma_cents, n_bins, alpha=alpha))


def scale_degrees(
    l, k: int = 7, sigma_cents: float = 15.0, min_sep_cents: float = 40.0, alpha: float = 1.0
):
    """Top-k peaks of the folded pitch density: [(cents in [0, 1200*alpha), weight)].

    Cents are relative to the arbitrary reference l=0; only the *intervals*
    between degrees are meaningful.
    """
    dens = pitch_class_density(l, sigma_cents, alpha=alpha)
    period_cents = 1200.0 * alpha
    eff_sigma = sigma_cents * alpha
    n = len(dens)
    peaks = np.where((dens > np.roll(dens, 1)) & (dens >= np.roll(dens, -1)))[0]
    peaks = peaks[np.argsort(dens[peaks])[::-1]]
    chosen: list[int] = []
    for p in peaks:
        if all(min(abs(p - q), n - abs(p - q)) * period_cents / n >= min_sep_cents for q in chosen):
            chosen.append(int(p))
        if len(chosen) == k:
            break
    half = int(round(2 * eff_sigma * n / period_cents))
    out = []
    for p in chosen:
        idx = np.arange(p - half, p + half + 1) % n
        out.append((p * period_cents / n, float(dens[idx].sum())))
    return out


def interval_histogram(
    t,
    l,
    agent=None,
    max_gap: float = 0.25,
    bin_cents: float = 10.0,
    span_cents: float = 2400.0,
):
    """Histogram of |pitch interval| between notes of *different* voices whose
    onsets are within ``max_gap`` seconds -- the vertical sonorities used."""
    t, l = np.asarray(t), np.asarray(l)
    order = np.argsort(t)
    t, l = t[order], l[order]
    ag = np.asarray(agent)[order] if agent is not None else None
    vals = []
    for i in range(len(t)):
        j = i + 1
        while j < len(t) and t[j] - t[i] <= max_gap:
            if ag is None or ag[j] != ag[i]:
                vals.append(abs(l[j] - l[i]) * 1200.0)
            j += 1
    edges = np.arange(0.0, span_cents + bin_cents, bin_cents)
    hist, _ = np.histogram(vals, bins=edges)
    return edges[:-1] + bin_cents / 2, hist


def interval_lock(
    t,
    l,
    agent=None,
    alpha: float = 1.0,
    ratios=((1, 1), (3, 2), (4, 3), (5, 4)),
    tol_cents: float = 25.0,
    max_gap: float = 0.5,
) -> float:
    """Fraction of near-simultaneous cross-voice intervals that sit on the
    dissonance minima of an ``f0 * k**alpha`` timbre: ``(p/q)**alpha`` modulo
    the pseudo-octave ``2**alpha``. With alpha=1 these are unison/octave,
    fifth, fourth and major third. Chance level is ``len(ratios) * 2 * tol / (1200 * alpha)``.
    """
    centers, hist = interval_histogram(
        t, l, agent=agent, max_gap=max_gap, bin_cents=5.0, span_cents=4800.0
    )
    if hist.sum() == 0:
        return float("nan")
    period = 1200.0 * alpha
    folded = np.mod(centers, period)
    hit = np.zeros(len(centers), dtype=bool)
    for p_, q_ in ratios:
        target = np.mod(1200.0 * alpha * np.log2(p_ / q_), period)
        dist = np.abs(folded - target)
        hit |= np.minimum(dist, period - dist) <= tol_cents
    return float(hist[hit].sum() / hist.sum())


# ---------------------------------------------------------------------------
# 2. Groove & meter


def _per_voice(t, agent):
    t, agent = np.asarray(t), np.asarray(agent)
    for i in np.unique(agent):
        idx = np.where(agent == i)[0]
        yield int(i), idx[np.argsort(t[idx])]


def ioi_ratio_entropy(t, agent, bin_width: float = 0.25, span: float = 2.5) -> float:
    """Entropy (bits) of within-voice log2 IOI ratios. 0 = perfectly even pulse."""
    ratios = []
    for _, idx in _per_voice(t, agent):
        ioi = np.diff(np.asarray(t)[idx])
        ioi = ioi[ioi > 1e-6]
        if len(ioi) > 1:
            ratios.append(np.log2(ioi[1:] / ioi[:-1]))
    if not ratios:
        return float("nan")
    r = np.clip(np.concatenate(ratios), -span, span)
    hist, _ = np.histogram(r, bins=np.arange(-span - bin_width / 2, span + bin_width, bin_width))
    return entropy_bits(hist / hist.sum())


def pulse_coherence(t, periods=None, m: int = 1, n_null: int = 20, seed: int = 0):
    """Circular phase coherence R_m maximised over pulse period T0.

    Returns ``(R, T0, R_null)`` where ``R_null`` is the same statistic for
    uniformly random onsets of the same count and span (the max over many
    periods is biased upward, so R is only meaningful relative to it).
    """
    t = np.asarray(t, dtype=float)
    if periods is None:
        periods = np.exp(np.linspace(np.log(0.1), np.log(2.0), 400))
    if len(t) < 4:
        return float("nan"), float("nan"), float("nan")

    def best(ts):
        ph = np.exp(2j * np.pi * m * ts[None, :] / periods[:, None])
        r = np.abs(ph.mean(axis=1))
        k = int(r.argmax())
        return float(r[k]), float(periods[k])

    R, T0 = best(t)
    rng = np.random.default_rng(seed)
    lo, hi = t.min(), t.max()
    null = np.mean([best(rng.uniform(lo, hi, len(t)))[0] for _ in range(n_null)])
    return R, T0, float(null)


# ---------------------------------------------------------------------------
# 3. Transfer entropy (leader / follower)


def _contour_symbols(l, thresh: float = 0.25 / 12):
    """Down / same / up melodic contour (same = within a quarter-tone)."""
    dl = np.diff(l)
    return np.where(dl > thresh, 2, np.where(dl < -thresh, 0, 1))


def _plug_in_te(y_next, y_prev, x_prev) -> float:
    n = len(y_next)
    if n == 0:
        return 0.0
    c_xyz = Counter(zip(y_next, y_prev, x_prev))
    c_yz = Counter(zip(y_next, y_prev))
    c_zx = Counter(zip(y_prev, x_prev))
    c_z = Counter(y_prev)
    te = 0.0
    for (yn, yp, xp), c in c_xyz.items():
        te += c / n * np.log2(c * c_z[yp] / (c_zx[(yp, xp)] * c_yz[(yn, yp)]))
    return te


def transfer_entropy_matrix(t, l, agent, n_surrogates: int = 30, seed: int = 0) -> np.ndarray:
    """T[i, j]: surrogate-corrected symbolic transfer entropy i -> j (bits).

    Symbols are each voice's melodic contour. For every note of j we ask
    whether i's most recent contour symbol helps predict j's next symbol
    beyond j's own previous symbol. The mean TE under shuffled source
    symbols is subtracted to remove small-sample bias (so values can be
    slightly negative; ~0 means no detectable influence).
    """
    t, l, agent = np.asarray(t), np.asarray(l), np.asarray(agent)
    ids = np.unique(agent)
    voices = {}
    for i, idx in _per_voice(t, agent):
        if len(idx) >= 3:
            voices[i] = (t[idx][1:], _contour_symbols(l[idx]))
    rng = np.random.default_rng(seed)
    n = int(ids.max()) + 1 if len(ids) else 0
    T = np.zeros((n, n))
    for j, (tj, sj) in voices.items():
        y_next, y_prev, t_next = sj[1:], sj[:-1], tj[1:]
        for i, (ti, si) in voices.items():
            if i == j:
                continue
            k = np.searchsorted(ti, t_next, side="left") - 1
            ok = k >= 0
            if ok.sum() < 8:
                continue
            x = si[k[ok]]
            yn, yp = y_next[ok], y_prev[ok]
            raw = _plug_in_te(yn, yp, x)
            null = np.mean([_plug_in_te(yn, yp, rng.permutation(x)) for _ in range(n_surrogates)])
            T[i, j] = raw - null
    return T


# ---------------------------------------------------------------------------
# 4. Cross-agent motif adoption


def _score_voice_contours(
    voice_bins: list[tuple[int, np.ndarray, np.ndarray]],
    window: float,
    order: int,
    skip_static: bool,
    min_step_bins: int,
    skip_clipped: bool,
) -> tuple[float, int]:
    occ = []
    for i, tt, bins in voice_bins:
        for k in range(len(bins) - order + 1):
            occ.append((float(tt[k + order]), i, tuple(int(b) for b in bins[k : k + order])))
    occ.sort()
    zero_bin = int(pitch_bin(0.0))
    hi_clip = N_PITCH - 1
    introduced: set = set()
    last_time: dict[tuple, dict[int, float]] = {}
    echoed: set = set()
    for tc, v, c in occ:
        if skip_static and max(abs(b - zero_bin) for b in c) < min_step_bins:
            continue
        if skip_clipped and any(b == 0 or b == hi_clip for b in c):
            continue
        introduced.add(c)
        prev = last_time.setdefault(c, {})
        if c not in echoed and any(tc - t_other <= window for v_other, t_other in prev.items() if v_other != v):
            echoed.add(c)
        prev[v] = tc
    if not introduced:
        return 0.0, 0
    return len(echoed) / len(introduced), len(introduced)


def motif_adoption(
    t,
    l,
    agent,
    window: float = 8.0,
    order: int = 3,
    skip_static: bool = True,
    min_step_bins: int = 2,
    skip_clipped: bool = True,
):
    """Fraction of ``order``-interval contours first introduced by one voice
    that another voice echoes within ``window`` seconds.

    Returns ``(rate, n_introduced)``. With ``skip_static`` contours made solely
    of sub-semitone micro-jitter (``|step| < min_step_bins``) do not count as
    motifs; with ``skip_clipped`` contours hitting +-2-octave saturation bins
    (``0`` or ``N_PITCH - 1``) are excluded to avoid random leap-clipping collisions.
    """
    t, l, agent = np.asarray(t), np.asarray(l), np.asarray(agent)
    voice_bins = [
        (i, t[idx], pitch_bin(np.diff(l[idx])))
        for i, idx in _per_voice(t, agent)
        if len(idx) >= order + 1
    ]
    return _score_voice_contours(voice_bins, window, order, skip_static, min_step_bins, skip_clipped)


def motif_adoption_surrogate(
    t,
    l,
    agent,
    window: float = 8.0,
    order: int = 3,
    n_surrogates: int = 12,
    seed: int = 0,
    skip_static: bool = True,
    min_step_bins: int = 2,
    skip_clipped: bool = True,
) -> tuple[float, float, float]:
    """Surrogate-corrected motif adoption ``(raw_rate, null_rate, excess_rate)``.

    Permutes within-voice interval order independently for each voice while
    preserving exact onset times and each voice's marginal step distribution.
    """
    t, l, agent = np.asarray(t), np.asarray(l), np.asarray(agent)
    voice_bins = [
        (i, t[idx], pitch_bin(np.diff(l[idx])))
        for i, idx in _per_voice(t, agent)
        if len(idx) >= order + 1
    ]
    raw_rate, _ = _score_voice_contours(
        voice_bins, window, order, skip_static, min_step_bins, skip_clipped
    )
    if n_surrogates <= 0 or not voice_bins:
        return float(raw_rate), 0.0, float(raw_rate)
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n_surrogates):
        shuf = [(i, tt, rng.permutation(bins)) for i, tt, bins in voice_bins]
        r_null, _ = _score_voice_contours(
            shuf, window, order, skip_static, min_step_bins, skip_clipped
        )
        nulls.append(r_null)
    null_rate = float(np.mean(nulls))
    return float(raw_rate), null_rate, float(raw_rate - null_rate)


# ---------------------------------------------------------------------------
# 5. Voice stratification & macro-level tonal trajectory


def stratification_f(l, agent) -> float:
    """One-way ANOVA F: between-voice over within-voice pitch variance."""
    l, agent = np.asarray(l, dtype=float), np.asarray(agent)
    groups = [l[agent == i] for i in np.unique(agent)]
    groups = [g for g in groups if len(g) > 1]
    k, n = len(groups), sum(len(g) for g in groups)
    if k < 2 or n <= k:
        return float("nan")
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    if ssw <= 0:
        return float("inf")
    return float((ssb / (k - 1)) / (ssw / (n - k)))


def tonal_drift_and_return(
    t, l, alpha: float = 1.0, sigma_cents: float = 20.0
) -> tuple[float, float]:
    """Macro-harmonic motion and A-B-A' return across early/middle/late thirds.

    Returns ``(tonal_drift, phrase_return)`` where ``tonal_drift = 1 - cos(early, mid)``
    measures pitch-class density shift from the first to second third, and
    ``phrase_return = cos(early, late) - cos(early, mid)`` measures recovery toward
    the initial tonal distribution in the final third.
    """
    t, l = np.asarray(t, dtype=float), np.asarray(l, dtype=float)
    if len(t) < 9:
        return 0.0, 0.0
    order = np.argsort(t)
    t, l = t[order], l[order]
    t0, t1 = float(t[0]), float(t[-1])
    span = t1 - t0
    if span <= 1e-9:
        n3 = len(l) // 3
        segs = [l[:n3], l[n3 : 2 * n3], l[2 * n3 :]]
    else:
        b1, b2 = t0 + span / 3.0, t0 + 2.0 * span / 3.0
        segs = [l[t < b1], l[(t >= b1) & (t < b2)], l[t >= b2]]
        if any(len(s) == 0 for s in segs):
            n3 = len(l) // 3
            segs = [l[:n3], l[n3 : 2 * n3], l[2 * n3 :]]

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-15 or nb <= 1e-15:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    p_early = pitch_class_density(segs[0], sigma_cents=sigma_cents, alpha=alpha)
    p_mid = pitch_class_density(segs[1], sigma_cents=sigma_cents, alpha=alpha)
    p_late = pitch_class_density(segs[2], sigma_cents=sigma_cents, alpha=alpha)
    sim_em = _cos(p_early, p_mid)
    sim_el = _cos(p_early, p_late)
    return float(1.0 - sim_em), float(sim_el - sim_em)


# ---------------------------------------------------------------------------
# Summaries


def summarize(t, l, agent, skip: float = 0.0, alpha: float = 1.0) -> dict:
    """All summary metrics for events with onset >= ``skip`` (burn-in)."""
    t, l, agent = np.asarray(t), np.asarray(l), np.asarray(agent)
    m = t >= skip
    t, l, agent = t[m], l[m], agent[m]
    if len(t) < 8:
        return {"n_events": int(len(t))}
    R, T0, R_null = pulse_coherence(t)
    te = transfer_entropy_matrix(t, l, agent)
    rate, n_intro = motif_adoption(t, l, agent)
    _, motif_null, motif_excess = motif_adoption_surrogate(t, l, agent)
    t_drift, p_return = tonal_drift_and_return(t, l, alpha=alpha)
    within = np.concatenate([np.diff(l[idx]) for _, idx in _per_voice(t, agent)] or [np.zeros(0)])
    return {
        "n_events": int(len(t)),
        "h_pitch": pitch_entropy(l, alpha=alpha),
        "h_ioi": ioi_ratio_entropy(t, agent),
        "pulse_R": R,
        "pulse_T0": T0,
        "pulse_R_null": R_null,
        "pulse_excess": float(R - R_null),
        "te_max": float(te.max()) if te.size else 0.0,
        "te_asym": float(np.abs(te - te.T).max()) if te.size else 0.0,
        "motif_adoption": rate,
        "motif_adoption_null": motif_null,
        "motif_adoption_excess": motif_excess,
        "motifs_introduced": n_intro,
        "strat_F": stratification_f(l, agent),
        "interval_lock": interval_lock(t, l, agent=agent, alpha=alpha),
        "step_cents": float(np.median(np.abs(within)) * 1200.0) if len(within) else 0.0,
        "tonal_drift": t_drift,
        "phrase_return": p_return,
        "scale": scale_degrees(l, alpha=alpha),
    }


def windowed(t, l, agent, win: float = 10.0, hop: float = 5.0, alpha: float = 1.0) -> dict:
    """Sliding-window time series of H_pitch and stratification F."""
    t, l, agent = np.asarray(t), np.asarray(l), np.asarray(agent)
    centers, h, f = [], [], []
    if len(t) == 0:
        return {"t": np.empty(0), "h_pitch": np.empty(0), "strat_F": np.empty(0)}
    start = 0.0
    while start + win <= t.max() + 1e-9:
        m = (t >= start) & (t < start + win)
        if m.sum() >= 8:
            centers.append(start + win / 2)
            h.append(pitch_entropy(l[m], alpha=alpha))
            f.append(stratification_f(l[m], agent[m]))
        start += hop
    return {"t": np.array(centers), "h_pitch": np.array(h), "strat_F": np.array(f)}
