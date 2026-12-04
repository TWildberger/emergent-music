import numpy as np
import pytest

from emergent_music.acoustics.roughness import (
    candidate_roughness,
    dissonance_curve,
    local_minima,
    pair_roughness,
    F_REF,
)
from emergent_music.acoustics.synth import render_events

CENTS = np.arange(0.0, 1400.0, 0.5)
JUST = {"2:1": 1200.0, "3:2": 701.96, "4:3": 498.04, "5:4": 386.31}


def _nearest(minima, target):
    return minima[np.argmin(np.abs(minima - target))]


def test_pair_roughness_shape():
    assert pair_roughness(440.0, 1.0, 440.0, 1.0) == pytest.approx(0.0, abs=1e-12)
    near = pair_roughness(440.0, 1.0, 465.0, 1.0)
    far = pair_roughness(440.0, 1.0, 880.0, 1.0)
    assert near > 10 * far > 0.0


@pytest.mark.parametrize("name,target", JUST.items())
def test_harmonic_minima_are_just_intervals(name, target):
    minima = local_minima(CENTS, dissonance_curve(CENTS, alpha=1.0))
    assert abs(_nearest(minima, target) - target) <= 5.0, (name, minima)


@pytest.mark.parametrize("alpha", [np.log2(2.1), 1.05, 0.95])
def test_stretched_minima_shift_with_alpha(alpha):
    """Partials at f0*k**alpha coincide at ratios (p/q)**alpha, so every
    minimum moves to alpha times its harmonic position (in cents)."""
    minima = local_minima(CENTS, dissonance_curve(CENTS, alpha=alpha))
    for name in ("2:1", "3:2", "4:3"):
        target = JUST[name] * alpha
        if target >= CENTS[-1]:
            continue
        assert abs(_nearest(minima, target) - target) <= 5.0, (name, alpha, minima)
    # ...and the harmonic octave is no longer a minimum
    assert abs(_nearest(minima, 1200.0) - 1200.0) > 10.0


def test_candidate_kernel_matches_curve_ordering():
    """The engine kernel must rank intervals like the static curve does."""
    base = 2.0
    cents = np.array([702.0, 600.0, 1200.0, 1100.0, 386.0, 300.0])
    cand_l = base + cents / 1200.0
    n = len(cents)
    r = candidate_roughness(
        cand_l, np.full(n, 0.8), 0.0,
        np.array([base]), np.array([0.8]), np.array([0.0]), np.array([0.8]),
        1.0, 8, 0.75, 4, F_REF,
    )
    assert r[0] < r[1] and r[2] < r[3] and r[4] < r[5]
    # no sounding notes -> no roughness
    empty = np.empty(0)
    assert not candidate_roughness(
        cand_l, np.full(n, 0.8), 0.0,
        empty, empty, empty, empty, 1.0, 8, 0.75, 4, F_REF,
    ).any()


def test_synth_renders_band_limited_audio():
    sr = 44100
    pcm = render_events([0.0, 0.5], [2.0, 3.9], [0.5, 0.5], [0.8, 0.8], [0, 1], sr=sr)
    assert pcm.dtype == np.float32 and pcm.shape[1] == 2
    assert 0.5 < np.abs(pcm).max() <= 0.9
    # agent 0 panned left, agent 1 right
    first = pcm[: int(0.4 * sr)]
    assert np.abs(first[:, 0]).sum() > np.abs(first[:, 1]).sum()
    # strongest spectral peak of the first note is its fundamental
    spec = np.abs(np.fft.rfft(first.sum(axis=1)))
    f_peak = np.fft.rfftfreq(len(first), 1 / sr)[spec.argmax()]
    assert abs(f_peak - F_REF * 4.0) < 5.0
