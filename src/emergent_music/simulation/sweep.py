"""Parallel parameter-grid runner for phase diagrams."""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..metrics.emergence import interval_lock, summarize
from .engine import SimConfig, Simulation


def run_point(params: dict) -> dict:
    """One episode -> flat dict of its parameters and summary metrics."""
    params = dict(params)
    burn = params.pop("_burn", None)
    cfg = SimConfig(**params)
    r = Simulation(cfg).run()
    burn = cfg.duration / 3 if burn is None else burn
    s = summarize(r.t, r.l, r.agent, skip=burn, alpha=cfg.alpha)
    s.pop("scale", None)
    for k in (
        "pulse_excess",
        "motif_adoption_null",
        "motif_adoption_excess",
        "tonal_drift",
        "phrase_return",
    ):
        s.setdefault(k, float("nan"))
    m = r.t >= burn
    # lock measured against *this* timbre's minima and against harmonic ones
    s["lock_alpha"] = s.pop("interval_lock", float("nan"))
    s["lock_harmonic"] = (
        interval_lock(r.t[m], r.l[m], agent=r.agent[m], alpha=1.0) if m.sum() > 8 else float("nan")
    )
    s["surprisal"] = float(np.nanmedian(r.surprisal[m])) if m.sum() else float("nan")
    s["mean_ioi"] = float(r.dt_next[m].mean()) if m.sum() else float("nan")
    return {**params, **s}


def grid(axes: dict[str, list], seeds=(0, 1, 2), base: dict | None = None) -> list[dict]:
    """Cartesian product of ``axes`` x seeds, as parameter dicts."""
    keys = list(axes)
    pts = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        for seed in seeds:
            pts.append({**(base or {}), **dict(zip(keys, combo)), "seed": seed})
    return pts


def run_grid(points: list[dict], workers: int | None = None, chunksize: int = 4) -> list[dict]:
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        return [run_point(dict(p)) for p in points]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(run_point, [dict(p) for p in points], chunksize=chunksize))


def aggregate(rows: list[dict], keys: list[str], metric: str, fn=np.nanmedian) -> dict[tuple, float]:
    """Collapse seeds: {(key values...): fn(metric over seeds)}."""
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r.get(metric, float("nan")))
    return {k: float(fn(np.array(v, dtype=float))) for k, v in groups.items()}
