"""ScaleDown Constrained Decoding Model (CDM) integration for emergent-music.

Provides outer-loop scientific discovery and live physics steering while
strictly preserving zero musical priors inside the tabula-rasa micro-agents:
- ``ScaleDownClient``: hardened async client (``smart_compress``, ``classify``, ``toolcall_quorum``)
- ``classify_regimes`` / ``REGIME_LABELS``: blind 5-regime dynamical classifier
- ``ActiveExplorer``: autonomous phase-boundary bisection & counterfactual explorer
- ``LabDirector``: natural-language physics patchbay for the live WebAudio Lab
"""

from .active_explorer import ActiveExplorer, build_explorer_tools, render_phase_simplex_map
from .client import (
    SD_BLOCK_SENTINEL,
    ScaleDownClient,
    canonical_sort_tools,
    count_tokens_local,
    dedup_compressed,
    get_scaledown_api_key,
    normalize_action_signature,
    permute_tools_cyclic,
    prechunk_for_compress,
)
from .lab_director import (
    DIRECTOR_LIVE_BOUNDS,
    DIRECTOR_LIVE_CHOICES,
    DIRECTOR_RESET_BOUNDS,
    DIRECTOR_RESET_CHOICES,
    INTENT_LABELS,
    LabDirector,
    parse_directive_offline,
    sanitize_directive,
)
from .regime_classifier import (
    REGIME_LABELS,
    REGIME_NAMES,
    REGIME_RUBRICS,
    classify_regime_heuristic,
    classify_regimes,
    extract_dimensionless_metrics,
    format_telemetry_chunk,
)

__all__ = [
    "ActiveExplorer",
    "DIRECTOR_LIVE_BOUNDS",
    "DIRECTOR_LIVE_CHOICES",
    "DIRECTOR_RESET_BOUNDS",
    "DIRECTOR_RESET_CHOICES",
    "INTENT_LABELS",
    "LabDirector",
    "REGIME_LABELS",
    "REGIME_NAMES",
    "REGIME_RUBRICS",
    "SD_BLOCK_SENTINEL",
    "ScaleDownClient",
    "build_explorer_tools",
    "canonical_sort_tools",
    "classify_regime_heuristic",
    "classify_regimes",
    "count_tokens_local",
    "dedup_compressed",
    "extract_dimensionless_metrics",
    "format_telemetry_chunk",
    "get_scaledown_api_key",
    "normalize_action_signature",
    "parse_directive_offline",
    "permute_tools_cyclic",
    "prechunk_for_compress",
    "render_phase_simplex_map",
    "sanitize_directive",
]
