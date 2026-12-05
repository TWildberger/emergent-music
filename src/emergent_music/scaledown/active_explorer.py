"""Autonomous outer-loop phase-boundary explorer powered by ScaleDown CDMs.

Orchestrates:
- ``toolcall-1`` with ``S3`` Asymmetric Prefix-CoT (``observations_so_far``,
  ``hypothesis_next`` on non-``finish`` tools only), step-0 ``finish`` masking,
  and ``Dedup-Maj@k`` quorum voting.
- ``POST /classify`` (via ``classify_regimes``) for blind soft-regime labeling.
- ``smart_compress(rate=0.5)`` on cumulative ``.jsonl`` sweep telemetry once
  accumulated step logs exceed ``2,000`` characters.
- Seamless offline active-bisection fallback when running without network/keys.

ScaleDown never generates musical notes or enters the micro-agent loop; it acts
strictly as an outer-loop scientific experimenter over ``SimConfig`` physics.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..simulation.sweep import run_grid
from .client import ScaleDownClient, count_tokens_local
from .regime_classifier import REGIME_NAMES, classify_regimes

EXPLORER_COT_PROPERTIES: dict[str, Any] = {
    "observations_so_far": {
        "type": "string",
        "description": (
            "Concise summary of regimes, metric gradients, and point IDs observed in "
            "previous steps (write 'initial step — no points sampled yet' on step 0)."
        ),
    },
    "hypothesis_next": {
        "type": "string",
        "description": (
            "Specific physical hypothesis to test with this tool call (e.g. locating a "
            "phase transition threshold or testing alpha stretch counterfactual H2)."
        ),
    },
}


def build_explorer_tools(*, include_finish: bool = True) -> list[dict[str, Any]]:
    """Construct OpenAI tool schemas for ``toolcall-1`` following ``S3`` Asymmetric CoT.

    Non-``finish`` tools require ``observations_so_far`` and ``hypothesis_next`` first,
    whereas ``finish`` contains ONLY ``findings_summary`` and ``critical_boundaries``
    to prevent intra-schema slot cannibalization.
    """
    non_finish = [
        {
            "type": "function",
            "function": {
                "name": "probe_coupling_slice",
                "description": (
                    "Sample 1 to 6 coupling points (lambda_c, lambda_n, lambda_s, eta_sync) across "
                    "the physical parameter space, run multi-seed tabula-rasa simulations, and "
                    "classify their emergent dynamical regimes."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        **EXPLORER_COT_PROPERTIES,
                        "points": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 6,
                            "description": "Up to 6 parameter points to simulate and classify.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "lambda_c": {
                                        "type": "number",
                                        "minimum": 0.0,
                                        "maximum": 10.0,
                                        "description": "Sensory consonance (roughness minimization) weight [0, 10].",
                                    },
                                    "lambda_n": {
                                        "type": "number",
                                        "minimum": 0.0,
                                        "maximum": 10.0,
                                        "description": "Spectral & temporal niche partitioning weight [0, 10].",
                                    },
                                    "lambda_s": {
                                        "type": "number",
                                        "minimum": 0.0,
                                        "maximum": 10.0,
                                        "description": "Predictive surprisal (Wundt curiosity) weight [0, 10].",
                                    },
                                    "eta_sync": {
                                        "type": "number",
                                        "minimum": -0.5,
                                        "maximum": 1.0,
                                        "description": "Temporal onset coupling: +1 repels onsets (hocket), -0.5 synchronizes stabs.",
                                    },
                                },
                                "required": ["lambda_c", "lambda_n", "lambda_s"],
                            },
                        },
                    },
                    "required": ["observations_so_far", "hypothesis_next", "points"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "zoom_phase_boundary",
                "description": (
                    "Bisect between two previously sampled point IDs (e.g. 'P00' and 'P02') that "
                    "landed in different emergent regimes to pinpoint the critical transition boundary."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        **EXPLORER_COT_PROPERTIES,
                        "point_a_id": {
                            "type": "string",
                            "description": "ID of first sampled point (e.g. 'P00').",
                        },
                        "point_b_id": {
                            "type": "string",
                            "description": "ID of second sampled point in a contrasting regime (e.g. 'P01').",
                        },
                        "n_midpoints": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 4,
                            "description": "Number of interior interpolation points to evaluate (1..4).",
                        },
                    },
                    "required": ["observations_so_far", "hypothesis_next", "point_a_id", "point_b_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "test_alpha_counterfactual",
                "description": (
                    "Evaluate inharmonic overtone stretch values alpha (f_k = f_0 * k^alpha, e.g. "
                    "[0.94, 1.0, 1.06, 1.12]) at a chosen coupling point to test Hypothesis H2 "
                    "(whether interval_lock tracks stretched roughness minima vs standard 1.0 harmonics)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        **EXPLORER_COT_PROPERTIES,
                        "lambda_c": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                        "lambda_n": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                        "lambda_s": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                        "alphas": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 6,
                            "items": {"type": "number", "minimum": 0.85, "maximum": 1.25},
                            "description": "Stretch exponents alpha in [0.85, 1.25], e.g. [0.94, 1.0, 1.06, 1.12].",
                        },
                    },
                    "required": ["observations_so_far", "hypothesis_next", "lambda_c", "lambda_n", "lambda_s", "alphas"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compare_agent_architectures",
                "description": (
                    "Compare Stage-1 'markov' context-tree agents vs Stage-2 'neural' online GRU "
                    "agents at identical physical coupling weights to test Hypothesis H3."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        **EXPLORER_COT_PROPERTIES,
                        "lambda_c": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                        "lambda_n": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                        "lambda_s": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                        "eta_sync": {"type": "number", "minimum": -0.5, "maximum": 1.0},
                    },
                    "required": ["observations_so_far", "hypothesis_next", "lambda_c", "lambda_n", "lambda_s"],
                },
            },
        },
    ]

    if not include_finish:
        return non_finish

    finish_tool = {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Conclude the phase-space exploration with a rigorous synthesis of discovered "
                "dynamical regimes, phase transition boundaries, and H2/H3 hypothesis tests."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "findings_summary": {
                        "type": "string",
                        "description": (
                            "Comprehensive scientific synthesis citing point IDs, regime transitions, "
                            "dimensionless metric shifts, H2 alpha counterfactual results, and H3 architecture comparisons."
                        ),
                    },
                    "critical_boundaries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of pinpointed critical phase-boundary coordinates and regime crossovers."
                        ),
                    },
                },
                "required": ["findings_summary", "critical_boundaries"],
            },
        },
    }
    return non_finish + [finish_tool]


def _clamp(val: Any, lo: float, hi: float, default: float) -> float:
    if isinstance(val, (int, float)) and math.isfinite(val):
        return round(float(min(max(val, lo), hi)), 4)
    return default


def _safe_run_grid(points: list[dict[str, Any]], workers: int | None = None) -> list[dict[str, Any]]:
    """Run parameter grid safely, falling back to single-process execution in restricted sandboxes."""
    if not points:
        return []
    eff_workers = workers
    if eff_workers is None and len(points) <= 6 and all(float(p.get("duration", 60.0)) <= 12.0 for p in points):
        eff_workers = 1
    try:
        return run_grid(points, workers=eff_workers)
    except (PermissionError, OSError):
        return run_grid(points, workers=1)


def _aggregate_seed_rows(raw_rows: list[dict[str, Any]], coord_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Collapse multi-seed simulation outputs into median summary rows per coordinate."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = tuple(row.get(k) for k in coord_keys)
        grouped.setdefault(key, []).append(row)

    metric_keys = (
        "n_events",
        "h_pitch",
        "h_ioi",
        "pulse_R",
        "pulse_T0",
        "pulse_R_null",
        "pulse_excess",
        "te_max",
        "te_asym",
        "motif_adoption",
        "motif_adoption_excess",
        "motifs_introduced",
        "strat_F",
        "lock_alpha",
        "lock_harmonic",
        "step_cents",
        "surprisal",
        "mean_ioi",
        "tonal_drift",
        "phrase_return",
    )

    agg_list: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        merged: dict[str, Any] = {k: v for k, v in zip(coord_keys, key)}
        merged["n_seeds"] = len(rows)
        for mk in metric_keys:
            vals = [
                float(r[mk])
                for r in rows
                if mk in r and isinstance(r[mk], (int, float)) and math.isfinite(r[mk])
            ]
            if vals:
                merged[mk] = round(float(np.median(vals)), 4)
        if "pulse_excess" not in merged and "pulse_R" in merged and "pulse_R_null" in merged:
            merged["pulse_excess"] = round(float(merged["pulse_R"] - merged["pulse_R_null"]), 4)
        agg_list.append(merged)
    return agg_list


def _offline_extractive_compact(text: str, max_chars: int = 1100) -> str:
    """Deterministic fallback compactor preserving JSONL telemetry keys when offline."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or len(text) <= max_chars:
        return text
    kept: list[str] = []
    budget = 0
    # Prioritize lines carrying boundary, counterfactual, architecture, or point summaries
    priority = [
        ln for ln in lines if any(tag in ln for tag in ('"event": "boundary"', '"event": "alpha_h2"', '"event": "arch_h3"', '"point_id":'))
    ]
    for ln in priority:
        short_ln = ln[:220]
        if budget + len(short_ln) + 1 > max_chars:
            break
        kept.append(short_ln)
        budget += len(short_ln) + 1
    return "\n".join(kept) if kept else text[:max_chars]


EXPLORER_SYSTEM_PROMPT = (
    "You are an autonomous dynamical-systems physicist mapping phase transitions in a de novo "
    "multi-agent acoustic simulation (zero musical priors; agents optimize Plomp-Levelt sensory "
    "roughness lambda_c, spectral/temporal niche partitioning lambda_n & eta_sync, and predictive "
    "surprisal lambda_s).\n"
    "Respond ONLY with tool calls, one per step:\n"
    "1. Sample contrasting regions of (lambda_c, lambda_n, lambda_s, eta_sync) with `probe_coupling_slice`.\n"
    "2. Bisect between points in different regimes using `zoom_phase_boundary` to pinpoint critical boundaries.\n"
    "3. Test inharmonic overtone stretching (`alpha` != 1.0) with `test_alpha_counterfactual` (Hypothesis H2).\n"
    "4. Compare 'markov' vs 'neural' agents with `compare_agent_architectures` (Hypothesis H3).\n"
    "5. Never repeat an identical tool call. Once boundaries and hypotheses are verified, call `finish`."
)


class ActiveExplorer:
    """Outer-loop ScaleDown CDM scientific explorer for emergent acoustic regimes."""

    def __init__(
        self,
        client: ScaleDownClient | None = None,
        *,
        duration: float = 18.0,
        n_seeds: int = 2,
        n_agents: int = 4,
        quorum_k: int = 3,
        offline: bool = False,
        compress_threshold_chars: int = 2000,
        workers: int | None = None,
        out_dir: str | Path | None = None,
    ) -> None:
        self.client = None if offline else client
        self.offline = offline or (self.client is None) or (not self.client.is_available)
        self.duration = float(duration)
        self.n_seeds = max(1, int(n_seeds))
        self.n_agents = int(n_agents)
        self.quorum_k = max(1, int(quorum_k))
        self.compress_threshold_chars = int(compress_threshold_chars)
        self.workers = workers
        self.out_dir = Path(out_dir) if out_dir is not None else None

        self.discovered_points: list[dict[str, Any]] = []
        self._points_by_id: dict[str, dict[str, Any]] = {}
        self.bisected_boundaries: list[dict[str, Any]] = []
        self.alpha_counterfactuals: list[dict[str, Any]] = []
        self.architecture_comparisons: list[dict[str, Any]] = []

        self.telemetry_jsonl_lines: list[str] = []
        self._uncompacted_lines: list[str] = []
        self._compacted_digest: str = ""
        self.compression_events: list[dict[str, Any]] = []
        self.classify_batches: list[dict[str, Any]] = []
        self.step_traces: list[dict[str, Any]] = []
        self.seen_action_keys: set[str] = set()
        self.final_report: dict[str, Any] = {}

    # -- Telemetry & Smart Compaction ----------------------------------------

    def _append_telemetry_row(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, sort_keys=True)
        self.telemetry_jsonl_lines.append(line)
        self._uncompacted_lines.append(line)
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / "telemetry.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def _build_visited_index(self) -> str:
        if not self.discovered_points:
            return "Visited points: none yet."
        entries = [
            f"{p['point_id']}(lc={p['lambda_c']:.2f},ln={p['lambda_n']:.2f},ls={p['lambda_s']:.2f},"
            f"eta={p['eta_sync']:.2f},a={p['alpha']:.2f})->{p['regime']}"
            for p in self.discovered_points
        ]
        return "Visited coordinate index (" + str(len(entries)) + " pts): " + "; ".join(entries)

    async def _maybe_compact_telemetry(self, step: int) -> dict[str, Any] | None:
        """Compact accumulated JSONL telemetry via ``smart_compress(rate=0.5)`` when > threshold."""
        source_block = (
            (self._compacted_digest + "\n" if self._compacted_digest else "")
            + "\n".join(self._uncompacted_lines)
        ).strip()
        if len(source_block) <= self.compress_threshold_chars:
            return None

        comp_prompt = (
            "Preserve emergent regime classifications, critical phase boundary coordinates, "
            "H2 alpha lock_alpha vs lock_harmonic numbers, and H3 markov vs neural deltas."
        )
        raw_tok = count_tokens_local(source_block)
        if self.client is not None and self.client.is_available:
            comp_res = await self.client.smart_compress(
                source_block,
                comp_prompt,
                rate=0.5,
                target_chunk_chars=750,
            )
            compacted_text = str(comp_res.get("final_text") or source_block)
            comp_tok = int(comp_res.get("compressed_tokens") or count_tokens_local(compacted_text))
            savings_pct = float(comp_res.get("savings_pct") or 0.0)
            mode = "scaledown_smart_compress"
            guard_accepted = bool(comp_res.get("guard_accepted"))
            wall_ms = float(comp_res.get("wall_ms") or 0.0)
        else:
            compacted_text = _offline_extractive_compact(source_block, max_chars=max(600, int(len(source_block) * 0.52)))
            comp_tok = min(raw_tok, count_tokens_local(compacted_text))
            savings_pct = round(100.0 * (1.0 - comp_tok / max(1, raw_tok)), 2)
            mode = "offline_extractive_fallback"
            guard_accepted = len(compacted_text) < len(source_block)
            wall_ms = 0.0

        self._compacted_digest = compacted_text
        self._uncompacted_lines = []
        ev = {
            "step": step,
            "mode": mode,
            "guard_accepted": guard_accepted,
            "raw_chars": len(source_block),
            "compressed_chars": len(compacted_text),
            "raw_tokens": raw_tok,
            "compressed_tokens": comp_tok,
            "savings_pct": max(0.0, savings_pct),
            "wall_ms": wall_ms,
        }
        self.compression_events.append(ev)
        return ev

    # -- Tool Implementations ------------------------------------------------

    async def _register_and_classify(
        self,
        agg_rows: list[dict[str, Any]],
        *,
        step: int,
        origin_tool: str,
    ) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        cls_list = await classify_regimes(agg_rows, client=self.client)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.classify_batches.append(
            {
                "step": step,
                "origin_tool": origin_tool,
                "n_rows": len(agg_rows),
                "source": cls_list[0]["source"] if cls_list else "none",
                "wall_ms": wall_ms,
            }
        )

        registered: list[dict[str, Any]] = []
        for row, cls_info in zip(agg_rows, cls_list):
            pid = f"P{len(self.discovered_points):02d}"
            entry = {
                "point_id": pid,
                "step": step,
                "origin_tool": origin_tool,
                **row,
                "regime": cls_info["label"],
                "regime_scores": cls_info["scores"],
                "classification_source": cls_info["source"],
            }
            self.discovered_points.append(entry)
            self._points_by_id[pid] = entry
            self._append_telemetry_row({"event": "point", **entry})
            registered.append(entry)
        return registered

    async def _exec_probe_coupling_slice(self, args: dict[str, Any], step: int) -> str:
        raw_pts = args.get("points") if isinstance(args.get("points"), list) else []
        if not raw_pts:
            raw_pts = [
                {"lambda_c": 5.0, "lambda_n": 0.2, "lambda_s": 0.2, "eta_sync": 0.0},
                {"lambda_c": 0.2, "lambda_n": 0.2, "lambda_s": 5.0, "eta_sync": 0.2},
                {"lambda_c": 2.0, "lambda_n": 4.0, "lambda_s": 1.0, "eta_sync": 0.9},
            ]
        sim_pts: list[dict[str, Any]] = []
        for spec in raw_pts[:6]:
            if not isinstance(spec, dict):
                continue
            lc = _clamp(spec.get("lambda_c"), 0.0, 10.0, 1.0)
            ln = _clamp(spec.get("lambda_n"), 0.0, 10.0, 1.0)
            ls = _clamp(spec.get("lambda_s"), 0.0, 10.0, 1.0)
            eta = _clamp(spec.get("eta_sync"), -0.5, 1.0, 0.5)
            for seed in range(self.n_seeds):
                sim_pts.append(
                    {
                        "n_agents": self.n_agents,
                        "duration": self.duration,
                        "seed": seed,
                        "lambda_c": lc,
                        "lambda_n": ln,
                        "lambda_s": ls,
                        "eta_sync": eta,
                        "alpha": 1.0,
                        "agent_kind": "markov",
                    }
                )

        raw_rows = _safe_run_grid(sim_pts, workers=self.workers)
        agg = _aggregate_seed_rows(raw_rows, ("lambda_c", "lambda_n", "lambda_s", "eta_sync", "alpha", "agent_kind"))
        entries = await self._register_and_classify(agg, step=step, origin_tool="probe_coupling_slice")

        lines = [f"Probed {len(entries)} coupling coordinates ({self.n_seeds} seeds x {self.duration:.0f}s each):"]
        for e in entries:
            top_p = e["regime_scores"].get(e["regime"], 0.0)
            lines.append(
                f"- {e['point_id']} (lc={e['lambda_c']:.2f}, ln={e['lambda_n']:.2f}, ls={e['lambda_s']:.2f}, "
                f"eta={e['eta_sync']:.2f}) -> regime={e['regime']} (p={top_p:.2f}) | "
                f"h_pitch={e.get('h_pitch', float('nan')):.2f}, lock_alpha={e.get('lock_alpha', float('nan')):.3f}, "
                f"pulse_excess={e.get('pulse_excess', float('nan')):+.3f}, strat_F={e.get('strat_F', float('nan')):.1f}, "
                f"motif={e.get('motif_adoption', float('nan')):.3f}"
            )
        # Highlight contrasting pairs ready for bisection
        contrasts: list[str] = []
        for i in range(len(self.discovered_points)):
            for j in range(i + 1, len(self.discovered_points)):
                pa, pb = self.discovered_points[i], self.discovered_points[j]
                if pa["regime"] != pb["regime"] and pa["alpha"] == 1.0 and pb["alpha"] == 1.0:
                    contrasts.append(f"{pa['point_id']}({pa['regime']}) <-> {pb['point_id']}({pb['regime']})")
                    if len(contrasts) >= 4:
                        break
            if len(contrasts) >= 4:
                break
        if contrasts:
            lines.append("Candidate phase boundaries to bisect: " + ", ".join(contrasts))
        return "\n".join(lines)

    def _resolve_pair_for_bisection(self, aid: str, bid: str) -> tuple[dict[str, Any], dict[str, Any]]:
        pa = self._points_by_id.get(aid)
        pb = self._points_by_id.get(bid)
        if pa is not None and pb is not None and pa["point_id"] != pb["point_id"]:
            return pa, pb
        # Fallback: pick the two discovered points in distinct regimes with widest metric contrast
        already = {(b["point_a_id"], b["point_b_id"]) for b in self.bisected_boundaries}
        for i, x in enumerate(self.discovered_points):
            for y in self.discovered_points[i + 1 :]:
                if x["regime"] != y["regime"] and (x["point_id"], y["point_id"]) not in already:
                    return x, y
        if len(self.discovered_points) >= 2:
            return self.discovered_points[0], self.discovered_points[-1]
        return (
            {"point_id": "P_SYN_A", "lambda_c": 5.0, "lambda_n": 0.2, "lambda_s": 0.2, "eta_sync": 0.0, "regime": "consonant_drone"},
            {"point_id": "P_SYN_B", "lambda_c": 0.2, "lambda_n": 0.2, "lambda_s": 5.0, "eta_sync": 0.2, "regime": "uncorrelated_cacophony"},
        )

    async def _exec_zoom_phase_boundary(self, args: dict[str, Any], step: int) -> str:
        aid = str(args.get("point_a_id") or "").strip()
        bid = str(args.get("point_b_id") or "").strip()
        n_mid = int(_clamp(args.get("n_midpoints"), 1, 4, 3))
        pa, pb = self._resolve_pair_for_bisection(aid, bid)

        fracs = [float(k) / float(n_mid + 1) for k in range(1, n_mid + 1)]
        sim_pts: list[dict[str, Any]] = []
        for f in fracs:
            lc = round((1.0 - f) * float(pa["lambda_c"]) + f * float(pb["lambda_c"]), 4)
            ln = round((1.0 - f) * float(pa["lambda_n"]) + f * float(pb["lambda_n"]), 4)
            ls = round((1.0 - f) * float(pa["lambda_s"]) + f * float(pb["lambda_s"]), 4)
            eta = round((1.0 - f) * float(pa.get("eta_sync", 0.5)) + f * float(pb.get("eta_sync", 0.5)), 4)
            for seed in range(self.n_seeds):
                sim_pts.append(
                    {
                        "n_agents": self.n_agents,
                        "duration": self.duration,
                        "seed": seed,
                        "lambda_c": lc,
                        "lambda_n": ln,
                        "lambda_s": ls,
                        "eta_sync": eta,
                        "alpha": 1.0,
                        "agent_kind": "markov",
                    }
                )

        raw_rows = _safe_run_grid(sim_pts, workers=self.workers)
        agg = _aggregate_seed_rows(raw_rows, ("lambda_c", "lambda_n", "lambda_s", "eta_sync", "alpha", "agent_kind"))
        mids = await self._register_and_classify(agg, step=step, origin_tool="zoom_phase_boundary")

        chain = [pa, *mids, pb]
        crossover_idx = 0
        max_jsd = -1.0
        for idx in range(len(chain) - 1):
            u, v = chain[idx], chain[idx + 1]
            su = u.get("regime_scores") or {}
            sv = v.get("regime_scores") or {}
            l1_jump = sum(abs(float(su.get(r, 0.0)) - float(sv.get(r, 0.0))) for r in REGIME_NAMES)
            if u.get("regime") != v.get("regime"):
                l1_jump += 1.0
            if l1_jump > max_jsd:
                max_jsd = l1_jump
                crossover_idx = idx

        u_star, v_star = chain[crossover_idx], chain[crossover_idx + 1]
        crit = {
            "point_a_id": pa["point_id"],
            "point_b_id": pb["point_id"],
            "regime_a": pa.get("regime"),
            "regime_b": pb.get("regime"),
            "crossover_between": [u_star["point_id"], v_star["point_id"]],
            "critical_lambda_c": round(0.5 * (float(u_star["lambda_c"]) + float(v_star["lambda_c"])), 4),
            "critical_lambda_n": round(0.5 * (float(u_star["lambda_n"]) + float(v_star["lambda_n"])), 4),
            "critical_lambda_s": round(0.5 * (float(u_star["lambda_s"]) + float(v_star["lambda_s"])), 4),
            "critical_eta_sync": round(0.5 * (float(u_star.get("eta_sync", 0.5)) + float(v_star.get("eta_sync", 0.5))), 4),
            "midpoint_ids": [m["point_id"] for m in mids],
        }
        self.bisected_boundaries.append(crit)
        self._append_telemetry_row({"event": "boundary", "step": step, **crit})

        lines = [
            f"Bisected boundary {pa['point_id']}({pa.get('regime')}) -> {pb['point_id']}({pb.get('regime')}) across {len(mids)} midpoints:",
        ]
        for m in mids:
            lines.append(
                f"- {m['point_id']} (lc={m['lambda_c']:.2f}, ln={m['lambda_n']:.2f}, ls={m['lambda_s']:.2f}, eta={m['eta_sync']:.2f}) "
                f"-> {m['regime']} | h_pitch={m.get('h_pitch', float('nan')):.2f}, lock_alpha={m.get('lock_alpha', float('nan')):.3f}"
            )
        lines.append(
            f"Critical crossover pinpointed at (lc={crit['critical_lambda_c']:.2f}, ln={crit['critical_lambda_n']:.2f}, "
            f"ls={crit['critical_lambda_s']:.2f}, eta={crit['critical_eta_sync']:.2f}) between "
            f"{u_star['point_id']}({u_star.get('regime')}) and {v_star['point_id']}({v_star.get('regime')})."
        )
        return "\n".join(lines)

    async def _exec_test_alpha_counterfactual(self, args: dict[str, Any], step: int) -> str:
        lc = _clamp(args.get("lambda_c"), 0.0, 10.0, 5.0)
        ln = _clamp(args.get("lambda_n"), 0.0, 10.0, 0.5)
        ls = _clamp(args.get("lambda_s"), 0.0, 10.0, 0.8)
        raw_alphas = args.get("alphas") if isinstance(args.get("alphas"), list) else [0.94, 1.0, 1.06, 1.12]
        alphas = sorted({_clamp(a, 0.85, 1.25, 1.0) for a in raw_alphas[:6]})
        if len(alphas) < 2:
            alphas = [0.94, 1.0, 1.08, 1.14]

        sim_pts: list[dict[str, Any]] = []
        for a in alphas:
            for seed in range(self.n_seeds):
                sim_pts.append(
                    {
                        "n_agents": self.n_agents,
                        "duration": self.duration,
                        "seed": seed,
                        "lambda_c": lc,
                        "lambda_n": ln,
                        "lambda_s": ls,
                        "eta_sync": 0.3,
                        "alpha": a,
                        "agent_kind": "markov",
                    }
                )
        raw_rows = _safe_run_grid(sim_pts, workers=self.workers)
        agg = _aggregate_seed_rows(raw_rows, ("lambda_c", "lambda_n", "lambda_s", "eta_sync", "alpha", "agent_kind"))
        entries = await self._register_and_classify(agg, step=step, origin_tool="test_alpha_counterfactual")

        curve = [
            {
                "point_id": e["point_id"],
                "alpha": e["alpha"],
                "lock_alpha": e.get("lock_alpha"),
                "lock_harmonic": e.get("lock_harmonic"),
                "h_pitch": e.get("h_pitch"),
                "regime": e["regime"],
            }
            for e in entries
        ]
        non_unit = [
            (c["lock_alpha"] - c["lock_harmonic"])
            for c in curve
            if abs(float(c["alpha"]) - 1.0) >= 0.03
            and isinstance(c.get("lock_alpha"), (int, float))
            and isinstance(c.get("lock_harmonic"), (int, float))
        ]
        mean_adv = round(float(np.mean(non_unit)), 4) if non_unit else 0.0
        rec = {
            "step": step,
            "lambda_c": lc,
            "lambda_n": ln,
            "lambda_s": ls,
            "mean_stretched_advantage_non_unit": mean_adv,
            "curve": curve,
        }
        self.alpha_counterfactuals.append(rec)
        self._append_telemetry_row({"event": "alpha_h2", **rec})

        lines = [
            f"H2 Inharmonic Counterfactual Sweep at (lc={lc:.2f}, ln={ln:.2f}, ls={ls:.2f}):",
        ]
        for c in curve:
            la = c["lock_alpha"] if c["lock_alpha"] is not None else float("nan")
            lh = c["lock_harmonic"] if c["lock_harmonic"] is not None else float("nan")
            lines.append(
                f"- {c['point_id']} alpha={c['alpha']:.3f}: lock_alpha={la:.3f} vs lock_harmonic={lh:.3f} "
                f"(delta={la - lh:+.3f}), h_pitch={c.get('h_pitch', float('nan')):.2f} -> {c['regime']}"
            )
        lines.append(f"Mean (lock_alpha - lock_harmonic) at alpha != 1.0: {mean_adv:+.3f} (chance ≈ 0.167).")
        return "\n".join(lines)

    async def _exec_compare_agent_architectures(self, args: dict[str, Any], step: int) -> str:
        lc = _clamp(args.get("lambda_c"), 0.0, 10.0, 3.0)
        ln = _clamp(args.get("lambda_n"), 0.0, 10.0, 1.2)
        ls = _clamp(args.get("lambda_s"), 0.0, 10.0, 3.0)
        eta = _clamp(args.get("eta_sync"), -0.5, 1.0, 0.5)

        kinds = ["markov", "neural"]
        sim_pts: list[dict[str, Any]] = []
        for kind in kinds:
            for seed in range(self.n_seeds):
                sim_pts.append(
                    {
                        "n_agents": self.n_agents,
                        "duration": self.duration,
                        "seed": seed,
                        "lambda_c": lc,
                        "lambda_n": ln,
                        "lambda_s": ls,
                        "eta_sync": eta,
                        "alpha": 1.0,
                        "agent_kind": kind,
                    }
                )
        try:
            raw_rows = _safe_run_grid(sim_pts, workers=1)
        except Exception:
            # Graceful fallback if optional torch dependency is absent
            markov_pts = [p for p in sim_pts if p["agent_kind"] == "markov"]
            raw_rows = _safe_run_grid(markov_pts, workers=1)

        agg = _aggregate_seed_rows(raw_rows, ("lambda_c", "lambda_n", "lambda_s", "eta_sync", "alpha", "agent_kind"))
        entries = await self._register_and_classify(agg, step=step, origin_tool="compare_agent_architectures")
        by_kind = {e["agent_kind"]: e for e in entries}
        rec = {
            "step": step,
            "lambda_c": lc,
            "lambda_n": ln,
            "lambda_s": ls,
            "eta_sync": eta,
            "results": {
                k: {
                    "point_id": v["point_id"],
                    "regime": v["regime"],
                    "h_pitch": v.get("h_pitch"),
                    "lock_alpha": v.get("lock_alpha"),
                    "motif_adoption": v.get("motif_adoption"),
                    "pulse_excess": v.get("pulse_excess"),
                    "surprisal": v.get("surprisal"),
                }
                for k, v in by_kind.items()
            },
        }
        self.architecture_comparisons.append(rec)
        self._append_telemetry_row({"event": "arch_h3", **rec})

        lines = [f"H3 Agent Architecture Comparison at (lc={lc:.2f}, ln={ln:.2f}, ls={ls:.2f}, eta={eta:.2f}):"]
        for k, v in by_kind.items():
            lines.append(
                f"- {v['point_id']} [{k}]: regime={v['regime']} | h_pitch={v.get('h_pitch', float('nan')):.2f}, "
                f"lock_alpha={v.get('lock_alpha', float('nan')):.3f}, motif={v.get('motif_adoption', float('nan')):.3f}, "
                f"pulse_excess={v.get('pulse_excess', float('nan')):+.3f}, surprisal={v.get('surprisal', float('nan')):.2f}"
            )
        return "\n".join(lines)

    # -- Offline Deterministic Discovery Policy ------------------------------

    def _offline_choose_action(self, step: int, max_steps: int) -> dict[str, Any]:
        """Autonomous active-bisection controller when running without live CDM access."""
        if step == max_steps - 1:
            boundaries_desc = [
                f"{b['regime_a']} <-> {b['regime_b']} near (lc={b['critical_lambda_c']:.2f}, "
                f"ln={b['critical_lambda_n']:.2f}, ls={b['critical_lambda_s']:.2f})"
                for b in self.bisected_boundaries
            ]
            h2_summary = (
                f"H2 mean (lock_alpha - lock_harmonic) at alpha != 1.0 = "
                f"{self.alpha_counterfactuals[0]['mean_stretched_advantage_non_unit']:+.3f}"
                if self.alpha_counterfactuals
                else "H2 counterfactual not yet sampled"
            )
            return {
                "tool_name": "finish",
                "tool_call_id": f"offline_call_{step}",
                "args": {
                    "findings_summary": (
                        f"Explored {len(self.discovered_points)} parameter coordinates across {step} active steps, "
                        f"identifying {len({p['regime'] for p in self.discovered_points})} distinct dynamical regimes "
                        f"and bisecting {len(self.bisected_boundaries)} phase boundaries. {h2_summary}."
                    ),
                    "critical_boundaries": boundaries_desc or ["Simplex interior transitions sampled"],
                },
                "source": "offline_bisection_controller",
            }

        if step == 0:
            return {
                "tool_name": "probe_coupling_slice",
                "tool_call_id": "offline_call_0",
                "args": {
                    "observations_so_far": "initial step — no points sampled yet",
                    "hypothesis_next": "Sample simplex corners (consonance, curiosity, niche+hocket, balanced polyphony, frozen niche).",
                    "points": [
                        {"lambda_c": 5.5, "lambda_n": 0.0, "lambda_s": 0.0, "eta_sync": 0.0},
                        {"lambda_c": 0.0, "lambda_n": 0.0, "lambda_s": 5.5, "eta_sync": 0.2},
                        {"lambda_c": 2.2, "lambda_n": 4.2, "lambda_s": 1.0, "eta_sync": 0.95},
                        {"lambda_c": 3.2, "lambda_n": 1.0, "lambda_s": 3.2, "eta_sync": 0.4},
                        {"lambda_c": 1.5, "lambda_n": 6.5, "lambda_s": 0.1, "eta_sync": 0.0},
                    ],
                },
                "source": "offline_bisection_controller",
            }

        if not self.alpha_counterfactuals and (step == max_steps - 2 or step == 2):
            return {
                "tool_name": "test_alpha_counterfactual",
                "tool_call_id": f"offline_call_{step}",
                "args": {
                    "observations_so_far": f"Sampled {len(self.discovered_points)} points across regimes.",
                    "hypothesis_next": "Verify H2: stretched timbres f0*k^alpha shift consonance lock to (p/q)^alpha minima.",
                    "lambda_c": 5.0,
                    "lambda_n": 0.4,
                    "lambda_s": 0.8,
                    "alphas": [0.94, 1.0, 1.06, 1.12],
                },
                "source": "offline_bisection_controller",
            }

        if not self.architecture_comparisons and step >= 3 and step < max_steps - 1:
            return {
                "tool_name": "compare_agent_architectures",
                "tool_call_id": f"offline_call_{step}",
                "args": {
                    "observations_so_far": f"Sampled {len(self.discovered_points)} points and {len(self.bisected_boundaries)} boundaries.",
                    "hypothesis_next": "Test H3 by comparing Stage-1 Markov context tree vs Stage-2 Neural GRU agents.",
                    "lambda_c": 3.0,
                    "lambda_n": 1.2,
                    "lambda_s": 3.0,
                    "eta_sync": 0.5,
                },
                "source": "offline_bisection_controller",
            }

        pa, pb = self._resolve_pair_for_bisection("", "")
        return {
            "tool_name": "zoom_phase_boundary",
            "tool_call_id": f"offline_call_{step}",
            "args": {
                "observations_so_far": f"Contrasting regimes found at {pa['point_id']}({pa.get('regime')}) and {pb['point_id']}({pb.get('regime')}).",
                "hypothesis_next": "Bisect between contrasting regimes to isolate critical coupling threshold.",
                "point_a_id": pa["point_id"],
                "point_b_id": pb["point_id"],
                "n_midpoints": 3,
            },
            "source": "offline_bisection_controller",
        }

    # -- Main Outer Exploration Loop -----------------------------------------

    def _rebuild_working_messages(
        self,
        recent_turns: list[tuple[dict[str, Any], dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Assemble context messages incorporating ``smart_compress`` digest + coordinate index."""
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": EXPLORER_SYSTEM_PROMPT},
        ]
        user_header = (
            "Map the emergent dynamical regimes of the multi-agent acoustic system, bisect "
            "critical phase boundaries between distinct regimes, verify H2 (`test_alpha_counterfactual`), "
            "and test H3 (`compare_agent_architectures`), then call `finish`."
        )
        if self._compacted_digest:
            user_header += (
                "\n\n### Compacted Prior Telemetry Digest (ScaleDown smart_compress)\n"
                + self._compacted_digest
                + "\n\n### "
                + self._build_visited_index()
            )
        msgs.append({"role": "user", "content": user_header})
        for asst_msg, tool_msg in recent_turns:
            msgs.append(asst_msg)
            msgs.append(tool_msg)
        return msgs

    async def run(self, max_steps: int = 5) -> dict[str, Any]:
        """Run ``max_steps`` of autonomous phase-space exploration."""
        t_start = time.perf_counter()
        max_steps = max(2, int(max_steps))
        recent_turns: list[tuple[dict[str, Any], dict[str, Any]]] = []

        for step in range(max_steps):
            force_finish = step == max_steps - 1
            mask_finish = (step == 0) and not force_finish
            working_messages = self._rebuild_working_messages(recent_turns)
            tools = build_explorer_tools(include_finish=not mask_finish)

            use_live_cdm = (not self.offline) and (self.client is not None) and self.client.is_available
            quorum_meta: dict[str, Any] | None = None

            if use_live_cdm and self.client is not None:
                qres = await self.client.toolcall_quorum(
                    working_messages,
                    tools,
                    k=1 if force_finish else self.quorum_k,
                    temperature=0.6,
                    mask_finish=mask_finish,
                    seen_action_keys=self.seen_action_keys,
                    force_finish=force_finish,
                )
                quorum_meta = {
                    "ok": qres["ok"],
                    "tool_name": qres["tool_name"],
                    "action_key": qres.get("action_key"),
                    "is_novel": qres.get("is_novel"),
                    "vote_count": qres.get("vote_count"),
                    "k": qres.get("k"),
                    "wall_ms": qres.get("wall_ms"),
                    "prompt_tokens": qres.get("prompt_tokens"),
                    "rollouts": qres.get("rollouts"),
                }
                if qres["ok"]:
                    chosen_name = qres["tool_name"]
                    chosen_args = qres["args"]
                    call_id = qres["tool_call_id"]
                    action_key = qres["action_key"]
                    decision_source = "scaledown_toolcall_quorum"
                else:
                    # Seamless fallback if network/key fails mid-run
                    fb = self._offline_choose_action(step, max_steps)
                    chosen_name = fb["tool_name"]
                    chosen_args = fb["args"]
                    call_id = fb["tool_call_id"]
                    action_key = f"{chosen_name}({json.dumps(chosen_args, sort_keys=True)})"
                    decision_source = "offline_fallback_after_cdm_error"
            else:
                fb = self._offline_choose_action(step, max_steps)
                chosen_name = fb["tool_name"]
                chosen_args = fb["args"]
                call_id = fb["tool_call_id"]
                action_key = f"{chosen_name}({json.dumps(chosen_args, sort_keys=True)})"
                decision_source = fb["source"]

            self.seen_action_keys.add(action_key)

            if chosen_name == "finish":
                self.final_report = {
                    "findings_summary": str(chosen_args.get("findings_summary") or ""),
                    "critical_boundaries": list(chosen_args.get("critical_boundaries") or []),
                }
                self.step_traces.append(
                    {
                        "step": step,
                        "decision_source": decision_source,
                        "tool_name": "finish",
                        "args": chosen_args,
                        "quorum": quorum_meta,
                    }
                )
                break

            if chosen_name == "probe_coupling_slice":
                tool_out = await self._exec_probe_coupling_slice(chosen_args, step=step)
            elif chosen_name == "zoom_phase_boundary":
                tool_out = await self._exec_zoom_phase_boundary(chosen_args, step=step)
            elif chosen_name == "test_alpha_counterfactual":
                tool_out = await self._exec_test_alpha_counterfactual(chosen_args, step=step)
            elif chosen_name == "compare_agent_architectures":
                tool_out = await self._exec_compare_agent_architectures(chosen_args, step=step)
            else:
                tool_out = f"Unrecognized tool {chosen_name!r}; choose a valid exploration tool."

            asst_msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": chosen_name,
                            "arguments": json.dumps(chosen_args),
                        },
                    }
                ],
            }
            tool_msg = {
                "role": "tool",
                "tool_call_id": call_id,
                "content": tool_out,
            }
            recent_turns.append((asst_msg, tool_msg))

            comp_ev = await self._maybe_compact_telemetry(step=step)
            if comp_ev is not None and len(recent_turns) > 1:
                # Retain only the newest raw turn once older telemetry is folded into compacted digest
                recent_turns = recent_turns[-1:]

            self.step_traces.append(
                {
                    "step": step,
                    "decision_source": decision_source,
                    "tool_name": chosen_name,
                    "args": chosen_args,
                    "output_preview": tool_out[:600],
                    "output_chars": len(tool_out),
                    "quorum": quorum_meta,
                    "compaction_triggered": comp_ev,
                }
            )

        if not self.final_report:
            fb_fin = self._offline_choose_action(max_steps - 1, max_steps)
            self.final_report = fb_fin["args"]

        total_wall_s = round(time.perf_counter() - t_start, 2)
        summary = self.build_trace_payload(total_wall_s=total_wall_s)
        if self.out_dir is not None:
            self.save_outputs(self.out_dir, trace_payload=summary)
        return summary

    def build_trace_payload(self, *, total_wall_s: float = 0.0) -> dict[str, Any]:
        total_raw_tok = sum(e["raw_tokens"] for e in self.compression_events)
        total_comp_tok = sum(e["compressed_tokens"] for e in self.compression_events)
        overall_savings_pct = (
            round(100.0 * (1.0 - total_comp_tok / max(1, total_raw_tok)), 2)
            if self.compression_events
            else 0.0
        )
        return {
            "mode": "offline" if self.offline else "scaledown_live",
            "total_wall_s": total_wall_s,
            "config": {
                "duration": self.duration,
                "n_seeds": self.n_seeds,
                "n_agents": self.n_agents,
                "quorum_k": self.quorum_k,
                "compress_threshold_chars": self.compress_threshold_chars,
            },
            "steps": self.step_traces,
            "classify_batches": self.classify_batches,
            "compression_events": self.compression_events,
            "compression_summary": {
                "events_count": len(self.compression_events),
                "total_raw_tokens": total_raw_tok,
                "total_compressed_tokens": total_comp_tok,
                "overall_savings_pct": overall_savings_pct,
            },
            "cdm_call_log": copy.deepcopy(self.client.call_log) if self.client is not None else [],
            "regimes_discovered": sorted({p["regime"] for p in self.discovered_points}),
            "n_points_discovered": len(self.discovered_points),
            "n_boundaries_bisected": len(self.bisected_boundaries),
            "final_report": self.final_report,
        }

    def save_outputs(
        self,
        out_dir: str | Path,
        *,
        trace_payload: dict[str, Any] | None = None,
    ) -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        trace = trace_payload or self.build_trace_payload()

        trace_path = out / "explorer_trace.json"
        points_path = out / "discovered_points.json"
        fig_path = out / "phase_simplex_map.png"

        trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
        points_payload = {
            "discovered_points": self.discovered_points,
            "bisected_boundaries": self.bisected_boundaries,
            "alpha_counterfactuals": self.alpha_counterfactuals,
            "architecture_comparisons": self.architecture_comparisons,
        }
        points_path.write_text(json.dumps(points_payload, indent=2), encoding="utf-8")
        render_phase_simplex_map(
            self.discovered_points,
            self.bisected_boundaries,
            self.alpha_counterfactuals,
            fig_path,
        )
        return {
            "explorer_trace": trace_path,
            "discovered_points": points_path,
            "phase_simplex_map": fig_path,
        }


# ---------------------------------------------------------------------------
# Publication-Grade Phase Simplex & Counterfactual Visualization
# ---------------------------------------------------------------------------

_REGIME_PALETTE: dict[str, str] = {
    "consonant_drone": "#4da3ff",
    "interlocking_hocket": "#f2b34a",
    "imitative_polyphony": "#6fd08c",
    "uncorrelated_cacophony": "#ef6f6c",
    "frozen_stratification": "#b58df1",
}


def _simplex_xy(lc: float, ln: float, ls: float) -> tuple[float, float]:
    """Project ``(lambda_c, lambda_n, lambda_s)`` onto an equilateral 2-simplex."""
    s = lc + ln + ls
    if s <= 1e-9:
        w_c, w_n, w_s = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    else:
        w_c, w_n, w_s = lc / s, ln / s, ls / s
    # Vertices: Consonance (0, 0), Niche (1, 0), Curiosity (0.5, sqrt(3)/2)
    x = w_n + 0.5 * w_s
    y = (math.sqrt(3.0) / 2.0) * w_s
    return x, y


def render_phase_simplex_map(
    discovered_points: list[dict[str, Any]],
    bisected_boundaries: list[dict[str, Any]],
    alpha_counterfactuals: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Render 3-panel publication figure: Coupling Simplex + Soft Regime Probs + H2 Curve."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=160)
    fig.patch.set_facecolor("#0e1014")
    for ax in axes:
        ax.set_facecolor("#161a21")
        for sp in ax.spines.values():
            sp.set_color("#2c3442")
        ax.tick_params(colors="#b8c0cf", labelsize=8.5)

    # --- Panel A: Barycentric Coupling Simplex + Bisected Phase Boundaries ---
    ax0 = axes[0]
    tri_x = [0.0, 1.0, 0.5, 0.0]
    tri_y = [0.0, 0.0, math.sqrt(3.0) / 2.0, 0.0]
    ax0.plot(tri_x, tri_y, color="#556075", lw=1.4, zorder=1)
    ax0.text(0.0, -0.06, "Consonance ($\\lambda_c$)", color="#e7eaf0", ha="left", va="top", fontsize=9, fontweight="bold")
    ax0.text(1.0, -0.06, "Niche ($\\lambda_n$)", color="#e7eaf0", ha="right", va="top", fontsize=9, fontweight="bold")
    ax0.text(0.5, math.sqrt(3.0) / 2.0 + 0.04, "Curiosity ($\\lambda_s$)", color="#e7eaf0", ha="center", va="bottom", fontsize=9, fontweight="bold")

    unit_pts = [p for p in discovered_points if abs(float(p.get("alpha", 1.0)) - 1.0) < 1e-4] or discovered_points
    pts_by_id = {p["point_id"]: p for p in discovered_points}

    for b in bisected_boundaries:
        pa = pts_by_id.get(b.get("point_a_id", ""))
        pb = pts_by_id.get(b.get("point_b_id", ""))
        if pa and pb:
            xa, ya = _simplex_xy(float(pa["lambda_c"]), float(pa["lambda_n"]), float(pa["lambda_s"]))
            xb, yb = _simplex_xy(float(pb["lambda_c"]), float(pb["lambda_n"]), float(pb["lambda_s"]))
            ax0.plot([xa, xb], [ya, yb], linestyle="--", color="#8b94a5", lw=1.0, alpha=0.7, zorder=2)
        xc, yc = _simplex_xy(
            float(b["critical_lambda_c"]),
            float(b["critical_lambda_n"]),
            float(b["critical_lambda_s"]),
        )
        ax0.scatter([xc], [yc], marker="*", s=165, color="#ffffff", edgecolors="#f2b34a", linewidths=1.2, zorder=5)

    seen_regimes: set[str] = set()
    for p in unit_pts:
        reg = str(p.get("regime") or "uncorrelated_cacophony")
        col = _REGIME_PALETTE.get(reg, "#cccccc")
        scores = p.get("regime_scores") or {}
        tot = sum(float(v) for v in scores.values()) or 1.0
        conf = float(scores.get(reg, 0.5)) / max(1.0, tot)
        x, y = _simplex_xy(float(p.get("lambda_c", 1.0)), float(p.get("lambda_n", 1.0)), float(p.get("lambda_s", 1.0)))
        lbl = reg.replace("_", " ") if reg not in seen_regimes else None
        seen_regimes.add(reg)
        ax0.scatter(
            [x],
            [y],
            s=65 + 75 * min(1.0, conf),
            color=col,
            alpha=0.88,
            edgecolors="#0e1014",
            linewidths=0.9,
            label=lbl,
            zorder=4,
        )
        ax0.annotate(
            p["point_id"],
            (x, y),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7,
            color="#cfd6e4",
        )

    ax0.set_xlim(-0.12, 1.12)
    ax0.set_ylim(-0.14, 1.02)
    ax0.set_xticks([])
    ax0.set_yticks([])
    ax0.set_title("A. Discovered Phase Simplex & Bisected Boundaries", color="#e7eaf0", fontsize=10.5, pad=10)
    if seen_regimes:
        leg = ax0.legend(loc="upper left", fontsize=7.5, framealpha=0.25, facecolor="#0e1014", edgecolor="#2c3442")
        for txt in leg.get_texts():
            txt.set_color("#e7eaf0")

    # --- Panel B: Soft `/classify` Regime Probabilities Across Sampled Points ---
    ax1 = axes[1]
    show_pts = unit_pts[:14]
    if show_pts:
        y_pos = np.arange(len(show_pts))
        left = np.zeros(len(show_pts))
        norm_mat: dict[str, np.ndarray] = {r: np.zeros(len(show_pts)) for r in REGIME_NAMES}
        for idx, p in enumerate(show_pts):
            sc = p.get("regime_scores") or {}
            denom = sum(max(0.0, float(sc.get(r, 0.0))) for r in REGIME_NAMES) or 1.0
            for r in REGIME_NAMES:
                norm_mat[r][idx] = max(0.0, float(sc.get(r, 0.0))) / denom

        for r in REGIME_NAMES:
            vals = norm_mat[r]
            ax1.barh(
                y_pos,
                vals,
                left=left,
                height=0.68,
                color=_REGIME_PALETTE[r],
                alpha=0.9,
                label=r.replace("_", " "),
            )
            left += vals
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([f"{p['point_id']} ({p.get('agent_kind', 'm')[0]})" for p in show_pts], fontsize=7.5)
        ax1.invert_yaxis()
        ax1.set_xlim(0.0, 1.0)
        ax1.set_xlabel("Normalized Soft Regime Probability", color="#b8c0cf", fontsize=8.5)
    else:
        ax1.text(0.5, 0.5, "No points sampled", color="#8b94a5", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("B. Blind `/classify` Soft Regime Posteriors", color="#e7eaf0", fontsize=10.5, pad=10)

    # --- Panel C: H2 Inharmonic Overtone Stretch Counterfactual ---
    ax2 = axes[2]
    if alpha_counterfactuals and alpha_counterfactuals[0].get("curve"):
        curve = sorted(alpha_counterfactuals[0]["curve"], key=lambda item: float(item["alpha"]))
        xs = [float(c["alpha"]) for c in curve]
        y_la = [float(c["lock_alpha"]) if c.get("lock_alpha") is not None else float("nan") for c in curve]
        y_lh = [float(c["lock_harmonic"]) if c.get("lock_harmonic") is not None else float("nan") for c in curve]
        chance = [min(0.5, 200.0 / (1200.0 * a)) for a in xs]
        ax2.plot(xs, y_la, "o-", color="#f2b34a", lw=2.0, markersize=6, label="lock_alpha ((p/q)^α minima)")
        ax2.plot(xs, y_lh, "s--", color="#4da3ff", lw=1.8, markersize=5.5, label="lock_harmonic (fixed α=1.0)")
        ax2.plot(xs, chance, ":", color="#8b94a5", lw=1.3, label="Random chance baseline")
        ax2.axvline(1.0, color="#3a4354", lw=1.0, linestyle="-.")
        ax2.set_xlabel("Overtone Stretch Exponent $\\alpha$ ($f_k = f_0 k^\\alpha$)", color="#b8c0cf", fontsize=8.5)
        ax2.set_ylabel("Cross-Voice Interval Lock Fraction", color="#b8c0cf", fontsize=8.5)
        ax2.set_ylim(0.0, min(1.0, max([v for v in y_la + y_lh if math.isfinite(v)] + [0.65]) * 1.15))
        leg2 = ax2.legend(loc="best", fontsize=7.5, framealpha=0.25, facecolor="#0e1014", edgecolor="#2c3442")
        for txt in leg2.get_texts():
            txt.set_color("#e7eaf0")
    else:
        ax2.text(
            0.5,
            0.5,
            "H2 α-counterfactual curve\n(run with >= 3 steps to populate)",
            color="#8b94a5",
            ha="center",
            va="center",
            transform=ax2.transAxes,
            fontsize=9,
        )
    ax2.set_title("C. H2 Inharmonic Timbre Counterfactual", color="#e7eaf0", fontsize=10.5, pad=10)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_path
