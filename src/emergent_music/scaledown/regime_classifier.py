"""Zero-prior dynamical regime classifier using ScaleDown ``POST /classify``.

Classifies emergent ensemble behavior strictly from dimensionless acoustic and
information-theoretic summary statistics — without exposing coupling weights,
preset names, or Western music-theory priors to the classifier.
"""

from __future__ import annotations

import math
from typing import Any

from .client import ScaleDownClient

REGIME_NAMES: tuple[str, ...] = (
    "consonant_drone",
    "interlocking_hocket",
    "imitative_polyphony",
    "uncorrelated_cacophony",
    "frozen_stratification",
)

REGIME_RUBRICS: dict[str, str] = {
    "consonant_drone": (
        "Sustained harmonic/timbral fusion: high vertical interval lock on roughness minima "
        "(lock_alpha >= 0.45 vs 0.167 uniform chance), strongly crystallized low pitch entropy "
        "(h_pitch < 7.8 bits vs 10.23-bit uniform baseline), small within-voice melodic steps "
        "(step_cents < 85 cents), low voice register separation (strat_F < 25), and low cross-voice "
        "motif adoption (< 0.25). Voices merge onto shared consonant intervals or pedal tones."
    ),
    "interlocking_hocket": (
        "Phase-locked rhythmic alternation across partitioned registers: strong common pulse excess "
        "above random-onset null (pulse_excess >= 0.08) paired with regular IOI ratio entropy "
        "(h_ioi < 2.85 bits), distinct spectral voice partitioning (strat_F >= 12), and moderate-to-high "
        "consonance alignment (lock_alpha >= 0.28) with active alternating note onsets."
    ),
    "imitative_polyphony": (
        "Dialogic melodic counterpoint and contour echoing: active melodic step sizes (step_cents "
        "between 50 and 380 cents), structured non-uniform pitch entropy (h_pitch 7.0 to 9.4 bits), "
        "elevated cross-voice motif adoption (motif_adoption >= 0.25 or motif_adoption_excess > 0.05) "
        "and/or positive directional symbolic transfer entropy (te_max >= 0.03 bits), moderate register "
        "overlap (strat_F < 65), and above-chance consonance lock (lock_alpha >= 0.24)."
    ),
    "uncorrelated_cacophony": (
        "Disordered high-entropy exploration near chance baselines: pitch entropy near the 10.23-bit "
        "uniform ceiling (h_pitch >= 9.0 bits), vertical interval lock near or below the 0.167 chance "
        "baseline (lock_alpha < 0.24), negligible pulse excess above random null (pulse_excess < 0.05) "
        "with irregular IOI entropy (h_ioi >= 2.8 bits), low register stratification (strat_F < 15), "
        "and wide erratic pitch leaps (step_cents > 200 cents)."
    ),
    "frozen_stratification": (
        "Rigid spectral niche lock without melodic motion or rhythmic hocket: extreme between-voice over "
        "within-voice pitch variance (strat_F >= 80, often > 150), near-zero within-voice melodic step size "
        "(step_cents < 35 cents), low pitch entropy (h_pitch < 8.2 bits), weak pulse excess (< 0.08), "
        "and negligible cross-voice motif adoption (< 0.15). Each voice stays pinned inside a narrow "
        "isolated frequency band."
    ),
}

REGIME_LABELS: list[dict[str, str]] = [
    {"name": name, "rubric": rubric} for name, rubric in REGIME_RUBRICS.items()
]


def _num(val: Any, default: float | None = None) -> float | None:
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return default


def extract_dimensionless_metrics(row: dict[str, Any]) -> dict[str, float | None]:
    """Extract dimensionless emergence statistics with safe fallbacks across schema versions."""
    alpha = _num(row.get("alpha"), 1.0) or 1.0
    chance_lock = min(0.5, (4.0 * 2.0 * 25.0) / (1200.0 * max(alpha, 0.5)))

    h_pitch = _num(row.get("h_pitch"))
    h_ioi = _num(row.get("h_ioi"))

    pulse_r = _num(row.get("pulse_R"))
    pulse_null = _num(row.get("pulse_R_null"))
    if pulse_null is None:
        pulse_null = _num(row.get("pulse_null"))
    pulse_excess = _num(row.get("pulse_excess"))
    if pulse_excess is None and pulse_r is not None and pulse_null is not None:
        pulse_excess = pulse_r - pulse_null

    lock_alpha = _num(row.get("lock_alpha"))
    if lock_alpha is None:
        lock_alpha = _num(row.get("interval_lock"))
    if lock_alpha is None:
        lock_alpha = _num(row.get("lock"))

    strat_f = _num(row.get("strat_F"))
    if strat_f is None and isinstance(row.get("strat_F"), (int, float)) and math.isinf(row["strat_F"]):
        strat_f = 500.0

    motif = _num(row.get("motif_adoption"))
    if motif is None:
        motif = _num(row.get("adoption"))
    motif_excess = _num(row.get("motif_adoption_excess"))

    step_cents = _num(row.get("step_cents"))
    te_max = _num(row.get("te_max"))
    te_asym = _num(row.get("te_asym"))
    tonal_drift = _num(row.get("tonal_drift"))
    phrase_return = _num(row.get("phrase_return"))

    return {
        "chance_lock": chance_lock,
        "h_pitch": h_pitch,
        "h_ioi": h_ioi,
        "pulse_R": pulse_r,
        "pulse_R_null": pulse_null,
        "pulse_excess": pulse_excess,
        "lock_alpha": lock_alpha,
        "strat_F": strat_f,
        "motif_adoption": motif,
        "motif_adoption_excess": motif_excess,
        "step_cents": step_cents,
        "te_max": te_max,
        "te_asym": te_asym,
        "tonal_drift": tonal_drift,
        "phrase_return": phrase_return,
    }


def format_telemetry_chunk(row: dict[str, Any]) -> str:
    """Serialize a simulation summary dict into a blind physical/statistical telemetry paragraph.

    Intentionally omits control parameters (``lambda_c``, ``lambda_n``, ``lambda_s``, ``preset``)
    so ``POST /classify`` judges strictly what emerged in the acoustic output relative to
    theoretical chance baselines.
    """
    m = extract_dimensionless_metrics(row)
    parts: list[str] = ["Observed ensemble emergence telemetry (post burn-in):"]

    hp = m["h_pitch"]
    if hp is not None:
        delta_hp = 10.23 - hp
        qual_hp = (
            "strongly crystallized" if hp < 7.6 else "moderately structured" if hp < 9.0 else "near-uniform unquantized"
        )
        parts.append(
            f"Pitch-class entropy h_pitch={hp:.2f} bits vs 10.23-bit uniform chance ceiling "
            f"(reduction={delta_hp:+.2f} bits, {qual_hp})."
        )

    lk = m["lock_alpha"]
    cl = m["chance_lock"] or 0.167
    if lk is not None:
        ratio = lk / max(cl, 1e-6)
        qual_lk = (
            "strong consonance lock" if lk >= 0.45 else "moderate consonance alignment" if lk >= 0.26 else "near-chance vertical intervals"
        )
        parts.append(
            f"Timbre roughness-minima alignment lock_alpha={lk:.3f} vs {cl:.3f} random chance baseline "
            f"({ratio:.2f}x chance, {qual_lk})."
        )

    pe = m["pulse_excess"]
    hi = m["h_ioi"]
    if pe is not None or hi is not None:
        seg = []
        if pe is not None:
            qual_pe = "strong phase-locked pulse" if pe >= 0.08 else "mild pulse" if pe >= 0.04 else "no common pulse above random null"
            seg.append(f"pulse_excess={pe:+.3f} ({qual_pe})")
        if hi is not None:
            qual_hi = "regular rhythmic subdivisions" if hi < 2.8 else "aperiodic/irregular IOI timing"
            seg.append(f"IOI ratio entropy h_ioi={hi:.2f} bits ({qual_hi})")
        parts.append("Rhythm & groove: " + "; ".join(seg) + ".")

    sf = m["strat_F"]
    sc = m["step_cents"]
    if sf is not None or sc is not None:
        seg = []
        if sf is not None:
            qual_sf = (
                "extreme frozen band isolation"
                if sf >= 80.0
                else "clear spectral voice partitioning"
                if sf >= 12.0
                else "overlapping shared pitch range"
            )
            seg.append(f"voice stratification ANOVA strat_F={sf:.1f} ({qual_sf})")
        if sc is not None:
            qual_sc = (
                "near-static/pedal pitch"
                if sc < 35.0
                else "melodic stepwise/contour motion"
                if sc <= 360.0
                else "wide erratic pitch leaps"
            )
            seg.append(f"median melodic step_cents={sc:.1f} cents ({qual_sc})")
        parts.append("Register & voice motion: " + "; ".join(seg) + ".")

    ma = m["motif_adoption"]
    mae = m["motif_adoption_excess"]
    te = m["te_max"]
    if ma is not None or mae is not None or te is not None:
        seg = []
        if ma is not None:
            seg.append(f"cross-voice motif_adoption={ma:.3f}")
        if mae is not None:
            seg.append(f"motif_adoption_excess={mae:+.3f}")
        if te is not None:
            seg.append(f"max directional transfer entropy te_max={te:.4f} bits")
        parts.append("Cross-voice information flow: " + ", ".join(seg) + ".")

    extra_seg = []
    if m["tonal_drift"] is not None:
        extra_seg.append(f"tonal_drift={m['tonal_drift']:.3f}")
    if m["phrase_return"] is not None:
        extra_seg.append(f"phrase_return={m['phrase_return']:.3f}")
    if extra_seg:
        parts.append("Long-horizon stability: " + ", ".join(extra_seg) + ".")

    return " ".join(parts)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _ramp(x: float | None, lo: float, hi: float, default: float = 0.5) -> float:
    """Linearly map ``[lo, hi] -> [0, 1]`` (supports inverted ``lo > hi``)."""
    if x is None or not math.isfinite(x):
        return default
    if abs(hi - lo) < 1e-12:
        return 1.0 if x >= hi else 0.0
    return _clamp01((x - lo) / (hi - lo))


def classify_regime_heuristic(row: dict[str, Any]) -> dict[str, Any]:
    """Calibrated deterministic rubric scorer matching ``REGIME_RUBRICS`` when offline."""
    m = extract_dimensionless_metrics(row)
    hp = m["h_pitch"]
    hi = m["h_ioi"]
    pe = m["pulse_excess"]
    lk = m["lock_alpha"]
    sf = m["strat_F"]
    ma = m["motif_adoption"]
    mae = m["motif_adoption_excess"]
    sc = m["step_cents"]
    te = m["te_max"]

    # Normalized feature activations in [0, 1]
    cryst = _ramp(hp, 9.6, 6.8, default=0.4)
    high_ent = _ramp(hp, 8.6, 10.0, default=0.3)
    lock_hi = _ramp(lk, 0.22, 0.58, default=0.3)
    lock_lo = _ramp(lk, 0.28, 0.14, default=0.3)
    pulse_hi = _ramp(pe, 0.03, 0.14, default=0.25)
    pulse_lo = _ramp(pe, 0.08, 0.00, default=0.5)
    ioi_reg = _ramp(hi, 3.3, 2.0, default=0.4)
    ioi_irreg = _ramp(hi, 2.5, 3.6, default=0.4)

    strat_hi = _ramp(sf, 45.0, 130.0, default=0.15)
    strat_mid = _ramp(sf, 8.0, 40.0, default=0.3) * _ramp(sf, 160.0, 65.0, default=0.8)
    strat_lo = _ramp(sf, 30.0, 4.0, default=0.5)

    step_tiny = _ramp(sc, 55.0, 12.0, default=0.25)
    step_melodic = _ramp(sc, 30.0, 95.0, default=0.4) * _ramp(sc, 440.0, 260.0, default=0.7)
    step_wild = _ramp(sc, 160.0, 420.0, default=0.25)

    motif_sig = _ramp(mae, 0.0, 0.14, default=_ramp(ma, 0.16, 0.42, default=0.2))
    te_sig = _ramp(te, 0.01, 0.06, default=0.2)
    dialogic = max(motif_sig, 0.75 * motif_sig + 0.35 * te_sig)

    logits = {
        "consonant_drone": (
            2.4 * lock_hi
            + 1.6 * cryst
            + 1.2 * _ramp(sc, 120.0, 20.0, default=0.4)
            + 1.0 * strat_lo
            - 1.1 * dialogic
            - 0.9 * strat_hi
        ),
        "interlocking_hocket": (
            2.4 * pulse_hi
            + 1.3 * ioi_reg
            + 1.4 * max(strat_mid, _ramp(sf, 10.0, 55.0, default=0.25))
            + 0.8 * _ramp(lk, 0.20, 0.45, default=0.3)
            + 0.5 * _ramp(sc, 20.0, 110.0, default=0.4)
            - 0.8 * step_tiny * strat_hi
        ),
        "imitative_polyphony": (
            2.3 * dialogic
            + 1.6 * step_melodic
            + 0.9 * _ramp(lk, 0.20, 0.45, default=0.35)
            + 0.7 * strat_lo
            + 0.5 * _ramp(hp, 9.6, 7.6, default=0.4)
            - 1.2 * step_tiny
            - 1.0 * strat_hi
        ),
        "uncorrelated_cacophony": (
            2.3 * high_ent
            + 1.8 * lock_lo
            + 1.1 * pulse_lo
            + 0.9 * ioi_irreg
            + 0.9 * step_wild
            + 0.5 * strat_lo
            - 1.2 * lock_hi
        ),
        "frozen_stratification": (
            2.7 * strat_hi
            + 2.0 * step_tiny
            + 0.9 * cryst
            + 0.8 * pulse_lo
            + 0.7 * (1.0 - dialogic)
            - 1.2 * step_melodic
        ),
    }

    temp = 0.65
    max_z = max(logits.values())
    exps = {k: math.exp((v - max_z) / temp) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    scores = {k: round(exps[k] / total, 4) for k in REGIME_NAMES}
    best_label = max(REGIME_NAMES, key=lambda k: scores[k])
    return {
        "label": best_label,
        "scores": scores,
        "source": "heuristic_fallback",
    }


async def classify_regimes(
    rows: list[dict[str, Any]],
    client: ScaleDownClient | None = None,
) -> list[dict[str, Any]]:
    """Classify simulation summary rows into the 5 dynamical regimes.

    Uses ``POST /classify`` in 50-chunk batches (``multi_label=True``) when an
    authenticated ``ScaleDownClient`` is available, falling back seamlessly to
    ``classify_regime_heuristic`` when offline, sandboxed, or if the API fails.
    """
    if not rows:
        return []

    if client is not None and client.is_available:
        chunks = [
            {"id": str(i), "text": format_telemetry_chunk(row)}
            for i, row in enumerate(rows)
        ]
        res = await client.classify(
            None,
            labels=REGIME_LABELS,
            chunks=chunks,
            multi_label=True,
        )
        if res.get("ok") and isinstance(res.get("results"), list) and len(res["results"]) == len(rows):
            out: list[dict[str, Any]] = []
            for i, item in enumerate(res["results"]):
                raw_scores = item.get("scores") if isinstance(item.get("scores"), dict) else {}
                scores = {
                    name: round(float(raw_scores.get(name, 0.0)), 4)
                    for name in REGIME_NAMES
                }
                if sum(scores.values()) <= 0.0:
                    out.append(classify_regime_heuristic(rows[i]))
                    continue
                top = item.get("top_label")
                if top not in REGIME_NAMES:
                    top = max(REGIME_NAMES, key=lambda k: scores[k])
                out.append(
                    {
                        "label": top,
                        "scores": scores,
                        "source": "scaledown_classify",
                    }
                )
            return out

    return [classify_regime_heuristic(r) for r in rows]
