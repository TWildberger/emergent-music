"""Natural-Language Physics Patchbay (``LabDirector``) for the Live WebAudio Lab.

Uses ScaleDown ``POST /classify`` (intent triage) + ``toolcall-1`` (strictly
JSON-Schema-bounded to continuous physics ranges) to translate natural-language
experimental hypotheses into continuous environment patches, timed parameter
ramps, or A/B ensemble resets — with deterministic offline fallback.

Epistemic Ground Rule: ``LabDirector`` steers ONLY macroeconomic environment
couplings (``alpha``, ``lambda_c``, ``lambda_n``, ``lambda_s``, ``eta_sync``,
``s_star``, etc.) and never emits notes, scales, or rhythms.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .client import ScaleDownClient

# Must match `emergent_music.lab.server` parameter bounds 1-to-1
DIRECTOR_LIVE_BOUNDS: dict[str, tuple[float, float]] = {
    "lambda_c": (0.0, 10.0),
    "lambda_n": (0.0, 10.0),
    "lambda_s": (0.0, 10.0),
    "s_star": (0.0, 9.0),
    "sigma_s": (0.2, 4.0),
    "eta_sync": (-0.5, 1.0),
    "alpha": (0.85, 1.25),
    "rho": (0.25, 0.95),
    "t_choice": (0.05, 3.0),
    "mu": (0.0, 1.0),
    "rhythm_share": (0.0, 1.0),
    "self_weight": (0.0, 1.0),
    "explore_frac": (0.0, 0.5),
}
DIRECTOR_LIVE_CHOICES: dict[str, tuple[str, ...]] = {
    "curiosity": ("wundt", "split", "cp"),
}
DIRECTOR_RESET_BOUNDS: dict[str, tuple[int, int]] = {
    "n_agents": (2, 8),
    "seed": (0, 2**31 - 1),
}
DIRECTOR_RESET_CHOICES: dict[str, tuple[str, ...]] = {
    "agent_kind": ("markov", "neural"),
}
RAMP_DURATION_BOUNDS: tuple[float, float] = (0.5, 120.0)

INTENT_LABELS: list[dict[str, str]] = [
    {
        "name": "immediate_patch",
        "rubric": (
            "Immediate adjustment of live continuous acoustic coupling weights, curiosity "
            "targets, or overtone stretch without a timed transition duration or ensemble restart."
        ),
    },
    {
        "name": "timed_ramp",
        "rubric": (
            "Gradual morph, glide, sweep, or timed interpolation of one or more continuous "
            "physics parameters over a specified or implied time window (e.g. 'over 10s', 'slowly morph')."
        ),
    },
    {
        "name": "counterfactual_reset",
        "rubric": (
            "Fresh ensemble restart, A/B counterfactual reset, changing agent count (n_agents), "
            "switching agent architecture ('markov' vs 'neural'), or re-seeding from tabula rasa."
        ),
    },
]


def _build_director_tools() -> list[dict[str, Any]]:
    live_props: dict[str, Any] = {
        k: {"type": "number", "minimum": lo, "maximum": hi}
        for k, (lo, hi) in DIRECTOR_LIVE_BOUNDS.items()
    }
    for k, choices in DIRECTOR_LIVE_CHOICES.items():
        live_props[k] = {"type": "string", "enum": list(choices)}

    reset_props: dict[str, Any] = {
        "n_agents": {"type": "integer", "minimum": 2, "maximum": 8},
        "seed": {"type": "integer", "minimum": 0, "maximum": 2**31 - 1},
        "agent_kind": {"type": "string", "enum": ["markov", "neural"]},
        **live_props,
    }

    return [
        {
            "type": "function",
            "function": {
                "name": "emit_physics_directive",
                "description": (
                    "Emit bounded physical coupling adjustments, smooth parameter ramps, or an "
                    "ensemble reset in response to the experimenter's prompt."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "immediate": {
                            "type": "object",
                            "description": "Live parameters to apply instantaneously.",
                            "properties": live_props,
                        },
                        "ramps": {
                            "type": "array",
                            "maxItems": 8,
                            "description": "Continuous parameters to interpolate linearly over duration_s seconds.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "param": {
                                        "type": "string",
                                        "enum": sorted(DIRECTOR_LIVE_BOUNDS.keys()),
                                    },
                                    "target": {"type": "number"},
                                    "duration_s": {
                                        "type": "number",
                                        "minimum": RAMP_DURATION_BOUNDS[0],
                                        "maximum": RAMP_DURATION_BOUNDS[1],
                                    },
                                },
                                "required": ["param", "target", "duration_s"],
                            },
                        },
                        "reset": {
                            "type": "object",
                            "description": "Optional fresh ensemble reset parameters (only when restarting or changing n_agents/agent_kind).",
                            "properties": reset_props,
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Concise psychoacoustic & dynamical-systems explanation of the parameter patch.",
                        },
                    },
                    "required": ["rationale"],
                },
            },
        }
    ]


DIRECTOR_TOOLS = _build_director_tools()

DIRECTOR_SYSTEM_PROMPT = (
    "You are the Physics Patchbay Director for the Emergent Music Lab — a tabula-rasa "
    "multi-agent simulation with zero hard-coded scales or rhythms.\n"
    "Translate the user's natural-language experiment into `emit_physics_directive`:\n"
    "- `alpha` in [0.85, 1.25]: overtone stretch f_k = f_0 * k^alpha (1.0 = harmonic strings, "
    "1.08 = inharmonic Javanese bell, 0.93 = compressed sub-harmonic).\n"
    "- `lambda_c` in [0, 10]: Plomp-Levelt sensory consonance weight.\n"
    "- `lambda_n` in [0, 10]: spectral/temporal niche partitioning weight.\n"
    "- `lambda_s` in [0, 10]: Wundt predictive curiosity weight (`s_star` in [0, 9] bits).\n"
    "- `eta_sync` in [-0.5, 1.0]: +1 repels onsets into interlocking hocket; -0.5 synchronizes chord stabs.\n"
    "- Use `ramps` when the user asks to morph, glide, sweep, or transition over time.\n"
    "- Use `reset` ONLY when changing `n_agents`, `agent_kind` ('markov'|'neural'), or restarting from scratch."
)


def _clamp_float(val: Any, lo: float, hi: float) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return round(float(min(max(val, lo), hi)), 4)
    return None


def _clamp_int(val: Any, lo: int, hi: int) -> int | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return int(min(max(round(val), lo), hi))
    return None


def sanitize_directive(
    raw: dict[str, Any],
    *,
    intent: str = "immediate_patch",
    source: str = "offline_fallback",
) -> dict[str, Any]:
    """Strictly clamp and validate all fields of a physics directive to safe ``LIVE``/``RESET`` bounds."""
    clean_imm: dict[str, Any] = {}
    raw_imm = raw.get("immediate")
    if isinstance(raw_imm, dict):
        for k, v in raw_imm.items():
            if k in DIRECTOR_LIVE_BOUNDS:
                cv = _clamp_float(v, *DIRECTOR_LIVE_BOUNDS[k])
                if cv is not None:
                    clean_imm[k] = cv
            elif k in DIRECTOR_LIVE_CHOICES and v in DIRECTOR_LIVE_CHOICES[k]:
                clean_imm[k] = v

    clean_ramps: list[dict[str, Any]] = []
    seen_ramp_params: set[str] = set()
    raw_ramps = raw.get("ramps")
    if isinstance(raw_ramps, list):
        for item in raw_ramps:
            if not isinstance(item, dict):
                continue
            p = item.get("param")
            if p not in DIRECTOR_LIVE_BOUNDS or p in seen_ramp_params:
                continue
            tgt = _clamp_float(item.get("target"), *DIRECTOR_LIVE_BOUNDS[p])
            dur = _clamp_float(item.get("duration_s"), *RAMP_DURATION_BOUNDS)
            if tgt is not None and dur is not None:
                clean_ramps.append({"param": p, "target": tgt, "duration_s": dur})
                seen_ramp_params.add(p)
                # Avoid simultaneous immediate jump + ramp on the exact same parameter
                clean_imm.pop(p, None)

    clean_reset: dict[str, Any] | None = None
    raw_reset = raw.get("reset")
    if isinstance(raw_reset, dict) and raw_reset:
        tmp_reset: dict[str, Any] = {}
        for k, v in raw_reset.items():
            if k in DIRECTOR_RESET_BOUNDS:
                ci = _clamp_int(v, *DIRECTOR_RESET_BOUNDS[k])
                if ci is not None:
                    tmp_reset[k] = ci
            elif k in DIRECTOR_RESET_CHOICES and v in DIRECTOR_RESET_CHOICES[k]:
                tmp_reset[k] = v
            elif k in DIRECTOR_LIVE_BOUNDS:
                cv = _clamp_float(v, *DIRECTOR_LIVE_BOUNDS[k])
                if cv is not None:
                    tmp_reset[k] = cv
            elif k in DIRECTOR_LIVE_CHOICES and v in DIRECTOR_LIVE_CHOICES[k]:
                tmp_reset[k] = v
        if tmp_reset:
            clean_reset = tmp_reset

    rationale = str(raw.get("rationale") or "").strip()
    if not rationale:
        rationale = "Applied bounded psychoacoustic coupling adjustment."

    valid_intent = intent if intent in ("immediate_patch", "timed_ramp", "counterfactual_reset") else "immediate_patch"
    return {
        "intent": valid_intent,
        "source": source,
        "immediate": clean_imm,
        "ramps": clean_ramps,
        "reset": clean_reset,
        "rationale": rationale,
    }


_DURATION_RE = re.compile(r"(?:over|in|across|for)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)\b", re.IGNORECASE)
_AGENTS_RE = re.compile(r"\b(\d+)\s*(?:agents?|voices?)\b", re.IGNORECASE)
_KV_RE = re.compile(
    r"\b(alpha|lambda_c|lambda_n|lambda_s|eta_sync|s_star|sigma_s|t_choice|mu|rhythm_share|self_weight|explore_frac|n_agents)"
    r"\s*(?:=|:|to)\s*(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_directive_offline(prompt: str, current_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministic keyword/regex physics patchbay parser for offline or sandboxed use."""
    text = (prompt or "").strip()
    low = text.lower()
    cfg = current_config or {}

    dur_match = _DURATION_RE.search(low)
    has_morph_verb = any(w in low for w in ("morph", "ramp", "glide", "gradual", "slowly", "sweep", "fade", "transition"))
    ramp_duration = float(dur_match.group(1)) if dur_match else (8.0 if has_morph_verb else None)

    wants_reset = any(
        w in low for w in ("reset", "restart", "new ensemble", "fresh", "a/b", "counterfactual", "tabula rasa")
    )

    live_targets: dict[str, Any] = {}
    reset_targets: dict[str, Any] = {}
    notes: list[str] = []

    # 1. Domain/archetype physics translations
    if any(w in low for w in ("bell", "javanese", "gamelan", "inharmonic", "stretched")):
        live_targets.update({"alpha": 1.08, "lambda_c": 5.0, "lambda_n": 0.6, "lambda_s": 1.0})
        notes.append("stretching overtones to α=1.08 (inharmonic bell minima) with strong consonance coupling")
    elif any(w in low for w in ("harmonic string", "pure harmonic", "un-stretch", "harmonic timbre")):
        live_targets["alpha"] = 1.0
        notes.append("restoring harmonic overtone series α=1.0")
    elif "compressed" in low or "subharmonic" in low or "sub-harmonic" in low:
        live_targets["alpha"] = 0.93
        notes.append("compressing overtone spacing to α=0.93")

    if any(w in low for w in ("hocket", "interlock", "alternat")):
        live_targets.update({"lambda_c": 2.4, "lambda_n": 3.8, "lambda_s": 1.2, "eta_sync": 0.95})
        notes.append("raising niche partitioning (λn=3.8) and onset repulsion (ηsync=+0.95) for rhythmic hocket")
    elif any(w in low for w in ("stab", "synchron", "chordal", "unison rhythm")):
        live_targets.update({"lambda_c": 4.2, "lambda_n": 2.0, "lambda_s": 1.0, "eta_sync": -0.45})
        notes.append("setting negative ηsync=-0.45 to synchronize simultaneous chordal stabs")

    if any(w in low for w in ("drone", "pedal", "consonant fusion")):
        live_targets.update({"lambda_c": 6.0, "lambda_n": 0.1, "lambda_s": 0.2, "t_choice": 0.25})
        notes.append("maximizing Plomp-Levelt roughness minimization (λc=6.0) with low curiosity for drone fusion")
    elif any(w in low for w in ("cacophon", "chaos", "chaotic", "disordered")):
        live_targets.update({"lambda_c": 0.0, "lambda_n": 0.0, "lambda_s": 5.5, "s_star": 6.0, "t_choice": 1.2})
        notes.append("zeroing consonance/niche pressures and driving high-surprisal exploration (λs=5.5, S*=6.0)")
    elif any(w in low for w in ("polyphon", "counterpoint", "melodic", "imitat")):
        live_targets.update({"lambda_c": 3.2, "lambda_n": 1.2, "lambda_s": 3.4, "s_star": 3.8, "curiosity": "split"})
        notes.append("balancing consonance (λc=3.2) and split-channel Wundt curiosity (λs=3.4) for imitative counterpoint")
    elif any(w in low for w in ("stratif", "frozen", "isolated band")):
        live_targets.update({"lambda_c": 1.5, "lambda_n": 7.0, "lambda_s": 0.1, "t_choice": 0.15})
        notes.append("enforcing strong spectral niche repulsion (λn=7.0) with low choice temperature")

    # 2. Agent architecture & ensemble size triggers
    if "neural" in low or "gru" in low:
        reset_targets["agent_kind"] = "neural"
        wants_reset = True
        notes.append("reinitializing with Stage-2 online Neural GRU predictors")
    elif "markov" in low:
        reset_targets["agent_kind"] = "markov"
        wants_reset = True
        notes.append("reinitializing with Stage-1 Markov context-tree predictors")

    m_ag = _AGENTS_RE.search(low)
    if m_ag:
        reset_targets["n_agents"] = int(m_ag.group(1))
        wants_reset = True
        notes.append(f"setting ensemble size N={reset_targets['n_agents']}")

    if "compression progress" in low or re.search(r"\bcp\b", low):
        live_targets["curiosity"] = "cp"
    elif "wundt" in low and "split" not in low:
        live_targets["curiosity"] = "wundt"

    # 3. Explicit key=value overrides in prompt (highest priority)
    for m_kv in _KV_RE.finditer(low):
        key = m_kv.group(1).lower()
        val = float(m_kv.group(2))
        if key == "n_agents":
            reset_targets["n_agents"] = int(round(val))
            wants_reset = True
        else:
            live_targets[key] = val
            notes.append(f"setting {key}={val:g}")

    # Default gentle nudge if prompt had no recognized keywords
    if not live_targets and not reset_targets:
        cur_lc = float(cfg.get("lambda_c", 1.0))
        live_targets = {"lambda_c": min(10.0, cur_lc + 1.5), "lambda_s": 2.5}
        notes.append("nudging consonance and predictive curiosity couplings")

    immediate: dict[str, Any] = {}
    ramps: list[dict[str, Any]] = []
    if ramp_duration is not None:
        for k, v in live_targets.items():
            if k in DIRECTOR_LIVE_BOUNDS and isinstance(v, (int, float)):
                ramps.append({"param": k, "target": float(v), "duration_s": ramp_duration})
            else:
                immediate[k] = v
        intent = "timed_ramp"
    else:
        immediate = dict(live_targets)
        intent = "counterfactual_reset" if wants_reset else "immediate_patch"

    reset_payload: dict[str, Any] | None = None
    if wants_reset:
        intent = "counterfactual_reset"
        reset_payload = {**reset_targets}
        if not ramps:
            reset_payload.update(immediate)
            immediate = {}

    rationale = "Physics Patchbay: " + "; ".join(notes) + (
        f" (smoothly interpolated over {ramp_duration:g}s)." if ramp_duration is not None else "."
    )
    return sanitize_directive(
        {
            "immediate": immediate,
            "ramps": ramps,
            "reset": reset_payload,
            "rationale": rationale,
        },
        intent=intent,
        source="offline_fallback",
    )


class LabDirector:
    """Two-stage ScaleDown CDM Physics Patchbay (``/classify`` -> ``toolcall-1``)."""

    def __init__(self, client: ScaleDownClient | None = None, *, offline: bool = False) -> None:
        self.client = None if offline else client
        self.offline = offline

    async def direct(
        self,
        prompt: str,
        current_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Translate ``prompt`` into a bounded physics directive dict."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return sanitize_directive(
                {"immediate": {}, "ramps": [], "reset": None, "rationale": "Empty prompt — ensemble physics unchanged."},
                intent="immediate_patch",
                source="offline_fallback",
            )

        client = self.client
        if self.offline or client is None or not client.is_available:
            return parse_directive_offline(clean_prompt, current_config=current_config)

        # Stage 1: Intent triage via POST /classify
        cls_res = await client.classify(clean_prompt, labels=INTENT_LABELS, multi_label=False)
        intent = str(cls_res.get("top_label") or "immediate_patch")
        if intent not in ("immediate_patch", "timed_ramp", "counterfactual_reset"):
            intent = "immediate_patch"

        # Stage 2: Schema-constrained parameter generation via toolcall-1
        cfg_summary = {
            k: current_config[k]
            for k in list(DIRECTOR_LIVE_BOUNDS) + list(DIRECTOR_LIVE_CHOICES) + ["n_agents", "agent_kind"]
            if current_config and k in current_config
        }
        user_msg = (
            f"Experimenter request: {clean_prompt}\n"
            f"Classified intent: {intent}\n"
            f"Current ensemble physics: {cfg_summary}"
        )
        tc_res = await client.toolcall_quorum(
            [
                {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            DIRECTOR_TOOLS,
            k=1,
            temperature=0.0,
            finish_name="emit_physics_directive",
            force_finish=True,
        )
        if not tc_res.get("ok") or not isinstance(tc_res.get("args"), dict):
            return parse_directive_offline(clean_prompt, current_config=current_config)

        sanitized = sanitize_directive(tc_res["args"], intent=intent, source="scaledown_cdm")
        # If toolcall-1 emitted an empty patch despite a valid prompt, merge offline fallback targets
        if not sanitized["immediate"] and not sanitized["ramps"] and sanitized["reset"] is None:
            fb = parse_directive_offline(clean_prompt, current_config=current_config)
            fb["rationale"] = sanitized["rationale"] or fb["rationale"]
            return fb
        return sanitized
