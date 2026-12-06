"""Boundary regimes of the (lambda_c, lambda_n, lambda_s) space (Milestone 2).

Each claim is checked on the median over several seeds so the test asserts a
property of the regime, not of one lucky trajectory.
"""

import time

import numpy as np
import pytest

from emergent_music.acoustics.niche import self_habituation, spectral_crowding
from emergent_music.acoustics.roughness import F_REF
from emergent_music.metrics.emergence import (
    interval_histogram,
    interval_lock,
    motif_adoption,
    motif_adoption_surrogate,
    pitch_entropy,
    pulse_coherence,
    stratification_f,
    summarize,
    tonal_drift_and_return,
)
from emergent_music.presets import PRESETS
from emergent_music.simulation.engine import SimConfig, Simulation, simulate
from emergent_music.simulation.sweep import run_point

SEEDS = range(5)
BURN = 20.0


def _runs(**kw):
    out = []
    for seed in SEEDS:
        r = simulate(seed=seed, **kw)
        m = r.t >= BURN
        out.append((r.t[m], r.l[m], r.agent[m]))
    return out


@pytest.fixture(scope="module")
def consonance():
    return _runs(lambda_c=5.0, lambda_n=0.0, lambda_s=0.0)


@pytest.fixture(scope="module")
def noise():
    return _runs(lambda_c=0.0, lambda_n=0.0, lambda_s=5.0, s_star=6.0)


@pytest.fixture(scope="module")
def balanced():
    return _runs(lambda_c=1.0, lambda_n=1.0, lambda_s=1.0)


def _med(runs, fn):
    return float(np.median([fn(t, l, ag) for t, l, ag in runs]))


def test_pure_consonance_locks_to_octaves_and_fifths(consonance, noise):
    h_cons = _med(consonance, lambda t, l, ag: pitch_entropy(l))
    h_noise = _med(noise, lambda t, l, ag: pitch_entropy(l))
    assert h_cons < h_noise - 1.5
    lock = _med(consonance, lambda t, l, ag: interval_lock(t, l, agent=ag))
    # chance is ~0.167 (4 targets x 50 cents / 1200); nobody told the agents what a fifth is
    assert lock > 0.6


def test_pure_high_surprisal_stays_near_uniform(noise):
    h = _med(noise, lambda t, l, ag: pitch_entropy(l))
    assert h > 0.95 * np.log2(1200)
    assert _med(noise, lambda t, l, ag: interval_lock(t, l, agent=ag)) < 0.3


def test_balanced_regime_stratifies_and_shares_motifs(balanced, noise):
    assert _med(balanced, lambda t, l, ag: stratification_f(l, ag)) > 4.0
    h_bal = _med(balanced, lambda t, l, ag: pitch_entropy(l))
    h_noise = _med(noise, lambda t, l, ag: pitch_entropy(l))
    assert h_bal < h_noise - 0.3
    assert _med(balanced, lambda t, l, ag: motif_adoption(t, l, ag)[0]) > 0.0


def test_stretched_timbre_moves_the_lock():
    """H2: with f_k = f0 * k**alpha the ensemble locks to stretched intervals."""
    alpha = float(np.log2(2.1))
    runs = []
    for seed in SEEDS:
        r = simulate(seed=seed, lambda_c=5.0, lambda_n=0.0, lambda_s=0.0, alpha=alpha)
        m = r.t >= BURN
        runs.append((r.t[m], r.l[m], r.agent[m]))
    stretched = float(np.median([interval_lock(t, l, agent=ag, alpha=alpha) for t, l, ag in runs]))
    assert stretched > 0.6


def test_interval_histogram_excludes_same_voice_and_alpha_folds_cleanly():
    """Rapid repeated notes on one voice must not be counted as vertical unisons,
    and stretched octaves must collapse to low entropy under alpha-folded KDE."""
    t = np.array([0.0, 0.05, 0.10, 0.12])
    l = np.array([1.0, 1.0, 1.0, 1.0 + 702.0 / 1200.0])
    ag = np.array([0, 0, 0, 1])
    centers, hist = interval_histogram(t, l, agent=ag, max_gap=0.2)
    assert hist[centers < 50.0].sum() == 0
    assert hist[(centers > 680.0) & (centers < 725.0)].sum() == 3

    alpha = 1.08
    stretched_octaves = np.array([0.2, 0.2 + alpha, 0.2 + 2 * alpha, 0.2 + 3 * alpha] * 25)
    assert pitch_entropy(stretched_octaves, alpha=alpha) < pitch_entropy(stretched_octaves, alpha=1.0) - 1.2


def test_events_respect_bounds_and_never_go_silent():
    r = simulate(seed=3, duration=30.0)
    assert len(r) > 30
    assert r.l.min() >= 0.0 and r.l.max() <= 4.0
    assert r.a.min() >= 0.25 and r.a.max() <= 1.0
    assert r.d.min() >= 0.1 and r.d.max() <= 1.5
    assert r.dt_next.min() >= 0.08 - 1e-12 and r.dt_next.max() <= 2.0 + 1e-12
    assert np.all(np.diff(r.t) >= 0)
    for i in range(r.config.n_agents):
        assert (r.agent == i).sum() > 5


def test_runs_are_reproducible():
    a, b = simulate(seed=7, duration=15.0), simulate(seed=7, duration=15.0)
    assert np.array_equal(a.l, b.l) and np.array_equal(a.t, b.t)


def test_summary_has_all_metrics():
    r = simulate(seed=0, duration=30.0)
    s = summarize(r.t, r.l, r.agent)
    for key in (
        "h_pitch",
        "h_ioi",
        "pulse_R",
        "pulse_excess",
        "te_max",
        "motif_adoption",
        "motif_adoption_null",
        "motif_adoption_excess",
        "strat_F",
        "tonal_drift",
        "phrase_return",
        "scale",
    ):
        assert key in s
    row = run_point({"seed": 0, "duration": 20.0})
    for key in ("pulse_excess", "motif_adoption_null", "motif_adoption_excess", "tonal_drift", "phrase_return"):
        assert key in row and np.isfinite(row[key])


def test_groove_and_hocket_develop_positive_pulse_excess():
    """Shared echoic pulse entrainment yields positive pulse_R - pulse_R_null."""
    for preset_name in ("balanced", "hocket", "stabs", "melodic"):
        excess = []
        for seed in range(3):
            r = simulate(seed=seed, duration=60.0, **PRESETS[preset_name])
            m = r.t >= BURN
            R, _, R_null = pulse_coherence(r.t[m])
            excess.append(R - R_null)
        assert float(np.median(excess)) > 0.04, (preset_name, excess)


def test_surrogate_motif_adoption_and_tonal_return(noise):
    """Random leaps in cacophony must not produce spurious motif_adoption_excess,
    while true cross-voice echoing and A-B-A' tonal return score positively."""
    noise_excess = _med(noise, lambda t, l, ag: motif_adoption_surrogate(t, l, ag)[2])
    assert abs(noise_excess) < 0.08

    # Synthetic cross-voice echo vs clipped +-2.0-octave leaps
    t_clip = np.linspace(0.0, 4.0, 12)
    l_clip = np.array([0.0, 3.0, 0.0, 3.0, 0.0, 3.0, 0.1, 3.1, 0.1, 3.1, 0.1, 3.1])
    ag_clip = np.array([0] * 6 + [1] * 6)
    assert motif_adoption(t_clip, l_clip, ag_clip, skip_clipped=True)[0] == 0.0
    assert motif_adoption(t_clip, l_clip, ag_clip, skip_clipped=False)[0] == 1.0

    # Synthetic A-B-A' tonal trajectory: early ~ 1.0, middle ~ 1.5, late ~ 1.0
    t_aba = np.linspace(0.0, 30.0, 90)
    l_aba = np.concatenate([np.full(30, 1.0), np.full(30, 1.45), np.full(30, 1.0)])
    drift, ret = tonal_drift_and_return(t_aba, l_aba)
    assert drift > 0.5 and ret > 0.5


def test_overtone_crowding_and_self_habituation_physics():
    """Upper-partial crowding shifts with stretched alpha, and self-habituation decays with tau_hab."""
    cand = np.array([2.0, 2.08])
    win_l = np.array([1.0])
    win_t = np.array([0.0])
    c_harm = spectral_crowding(cand, 0.1, win_l, win_t, 1.5, 0.5, F_REF, alpha=1.0, K_crowd=4)
    c_stretch = spectral_crowding(cand, 0.1, win_l, win_t, 1.5, 0.5, F_REF, alpha=1.08, K_crowd=4)
    assert c_harm[0] > c_harm[1]
    assert c_stretch[1] > c_stretch[0]

    h_recent = self_habituation(np.array([2.0, 2.5]), 1.0, np.array([2.0, 2.0]), np.array([0.5, 0.9]), 6.0, 0.15, F_REF)
    h_decayed = self_habituation(np.array([2.0, 2.5]), 30.0, np.array([2.0, 2.0]), np.array([0.5, 0.9]), 6.0, 0.15, F_REF)
    assert h_recent[0] > h_recent[1] + 0.3
    assert h_decayed[0] < h_recent[0] * 0.1


def test_speed_budget():
    """60 s of music, N=4, 64 candidates, in about a second of CPU."""
    simulate(duration=5.0)  # JIT warm-up
    best = np.inf
    for seed in range(3):
        t0 = time.perf_counter()
        Simulation(SimConfig(seed=seed)).run()
        best = min(best, time.perf_counter() - t0)
    assert best < 1.0
