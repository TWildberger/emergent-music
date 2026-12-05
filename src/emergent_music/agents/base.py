"""Relational tokenizer and the agent protocol shared by Stage 1 and Stage 2.

A voice's note ``n`` is described *relationally* by

* ``dl = l_n - l_{n-1}``                    (pitch step into the note, octaves)
* ``dr = log2(ioi_after_n / ioi_before_n)`` (how its length compares to the
  previous note's)

so a motif is the same token sequence in any register and at any tempo.
The 50-cent pitch bins exist only inside predictors; acoustics never see them.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

PITCH_BINS_PER_OCT = 24
PITCH_SPAN = 2.0  # dl clipped to [-2, +2] octaves
N_PITCH = int(2 * PITCH_SPAN * PITCH_BINS_PER_OCT) + 1  # 97
RHYTHM_BINS_PER_OCT = 3
RHYTHM_SPAN = 2.5  # dr clipped to [-2.5, +2.5]
N_RHYTHM = 15
VOCAB = N_PITCH * N_RHYTHM

_P_HALF = N_PITCH // 2
_R_HALF = N_RHYTHM // 2


def pitch_bin(dl):
    return np.clip(np.rint(np.asarray(dl) * PITCH_BINS_PER_OCT), -_P_HALF, _P_HALF).astype(np.int64) + _P_HALF


def rhythm_bin(dr):
    return np.clip(np.rint(np.asarray(dr) * RHYTHM_BINS_PER_OCT), -_R_HALF, _R_HALF).astype(np.int64) + _R_HALF


def tokenize(dl, dr):
    """Joint relational token id(s) for pitch step ``dl`` and rhythm ratio ``dr``."""
    return pitch_bin(dl) * N_RHYTHM + rhythm_bin(dr)


def detokenize(token):
    """Bin-centre (dl, dr) for token id(s)."""
    token = np.asarray(token)
    return (
        (token // N_RHYTHM - _P_HALF) / PITCH_BINS_PER_OCT,
        (token % N_RHYTHM - _R_HALF) / RHYTHM_BINS_PER_OCT,
    )


def wundt(
    surprisal,
    s_star: float,
    sigma_s: float,
    clip_sigmas: float | None = None,
    boredom_weight: float = 1.0,
):
    """Inverted-U hedonic value of surprisal (bits), peaking at ``s_star``.

    ``clip_sigmas`` saturates the penalty beyond that many ``sigma_s`` from the
    target. When ``boredom_weight > 1.0``, deep low-surprisal stasis (``z < -1.1``)
    is penalised down to a deeper floor ``-clip_sigmas * boredom_weight`` than
    novel intervals while preserving the reward plateau of multi-note motifs.
    """
    z = (np.asarray(surprisal) - s_star) / sigma_s
    if clip_sigmas is not None:
        lo = -clip_sigmas * max(1.0, boredom_weight)
        z = np.clip(z, lo, clip_sigmas)
    return -0.5 * z * z


class Agent(Protocol):
    """What the engine needs from a predictor-bearing agent."""

    def observe(self, voice: int, dl: float, dr: float, d: float, a: float) -> None:
        """Learn from a completed note of any voice (including one's own)."""

    def begin_turn(self) -> None:
        """Called once before scoring candidates for this agent's next note."""

    def curiosity(self, dl: np.ndarray, dr: np.ndarray) -> np.ndarray:
        """Curiosity reward for each candidate continuation of own voice."""

    def propose(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``n`` continuous (dl, dr) continuations from the predictor."""
