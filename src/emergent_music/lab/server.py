"""Interactive emergence lab: FastAPI + WebSocket.

Each browser connection owns one live Simulation. The server steps it in
real time (a little ahead of the wall clock) and streams note events; the
browser synthesises them with WebAudio and draws them. Slider changes are
applied to the running ensemble without restarting it.

    uv run python -m emergent_music.lab.server        # http://127.0.0.1:8765
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from ..metrics.emergence import (
    interval_lock, motif_adoption, pitch_entropy, pulse_coherence, stratification_f,
)
from ..presets import PRESETS
from ..simulation.engine import SimConfig, Simulation

STATIC = Path(__file__).parent / "static"
LOOKAHEAD = 0.30  # seconds the simulation runs ahead of the wall clock
METRIC_EVERY = 2.0
METRIC_WINDOW = 30.0

# name -> (lo, hi): parameters that may change while the ensemble plays
LIVE = {
    "lambda_c": (0.0, 10.0), "lambda_n": (0.0, 10.0), "lambda_s": (0.0, 10.0),
    "s_star": (0.0, 9.0), "sigma_s": (0.2, 4.0), "eta_sync": (-0.5, 1.0),
    "alpha": (0.85, 1.25), "t_choice": (0.05, 3.0), "mu": (0.0, 1.0),
    "rhythm_share": (0.0, 1.0), "self_weight": (0.0, 1.0), "explore_frac": (0.0, 0.5),
}
LIVE_CHOICES = {"curiosity": ("wundt", "split", "cp")}
# parameters that need a fresh ensemble
RESET = {"n_agents": (2, 8), "seed": (0, 2**31 - 1)}
RESET_CHOICES = {"agent_kind": ("markov", "neural")}

app = FastAPI(title="Emergent Music Lab")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/presets")
def presets():
    return {"presets": PRESETS, "defaults": SimConfig().to_dict(), "live": LIVE}


def _clean(params: dict, allow_reset: bool) -> dict:
    out = {}
    for k, v in (params or {}).items():
        if k in LIVE and isinstance(v, (int, float)) and math.isfinite(v):
            lo, hi = LIVE[k]
            out[k] = float(min(max(v, lo), hi))
        elif k in LIVE_CHOICES and v in LIVE_CHOICES[k]:
            out[k] = v
        elif allow_reset and k in RESET and isinstance(v, (int, float)) and math.isfinite(v):
            lo, hi = RESET[k]
            out[k] = int(min(max(v, lo), hi))
        elif allow_reset and k in RESET_CHOICES and v in RESET_CHOICES[k]:
            out[k] = v
    return out


def _finite(x):
    return float(x) if x is not None and math.isfinite(x) else None


def live_metrics_from_snapshot(r, sim_time: float, alpha: float) -> dict:
    m = r.t >= sim_time - METRIC_WINDOW
    t, l, ag = r.t[m], r.l[m], r.agent[m]
    if len(t) < 12:
        return {"type": "metrics", "n": int(len(t))}
    R, T0, R_null = pulse_coherence(t, n_null=6)
    return {
        "type": "metrics",
        "n": int(len(t)),
        "h_pitch": _finite(pitch_entropy(l, alpha=alpha)),
        "lock": _finite(interval_lock(t, l, agent=ag, alpha=alpha)),
        "strat_F": _finite(stratification_f(l, ag)),
        "adoption": _finite(motif_adoption(t, l, ag)[0]),
        "pulse_R": _finite(R), "pulse_T0": _finite(T0), "pulse_null": _finite(R_null),
        "surprisal": _finite(float(np.nanmean(r.surprisal[m])) if np.isfinite(r.surprisal[m]).any() else None),
    }


class Session:
    def __init__(self):
        self.new(SimConfig(duration=math.inf))
        self.paused = False

    def new(self, cfg: SimConfig):
        self.sim = Simulation(cfg)
        self.clock = 0.0  # simulated seconds the wall clock has released

    def handle(self, msg: dict) -> dict | None:
        kind = msg.get("type")
        if kind == "set":
            for k, v in _clean(msg.get("params"), allow_reset=False).items():
                if k == "curiosity" and v == "cp" and self.sim.cfg.agent_kind == "neural":
                    continue  # compression progress exists only for Markov agents
                setattr(self.sim.cfg, k, v)
        elif kind == "reset":
            base = self.sim.cfg.to_dict()
            if msg.get("preset") in PRESETS:
                keep = {k: base[k] for k in ("n_agents", "seed")}
                base = {**SimConfig().to_dict(), **keep, **PRESETS[msg["preset"]]}
            base.update(_clean(msg.get("params"), allow_reset=True))
            base["duration"] = math.inf
            if base.get("agent_kind") == "neural" and base.get("curiosity") == "cp":
                base["curiosity"] = "split"
            self.new(SimConfig(**base))
            return {"type": "reset", "config": self._config()}
        elif kind == "pause":
            self.paused = bool(msg.get("paused"))
        return None

    def _config(self) -> dict:
        c = self.sim.cfg.to_dict()
        c.pop("duration")
        return c


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    s = Session()
    await sock.send_json({"type": "reset", "config": s._config()})

    async def reader():
        while True:
            reply = s.handle(await sock.receive_json())
            if reply:
                await sock.send_json(reply)

    task = asyncio.create_task(reader())
    loop = asyncio.get_running_loop()
    last, next_metric = loop.time(), METRIC_EVERY
    try:
        while not task.done():
            now = loop.time()
            if not s.paused:
                s.clock += min(now - last, 0.5)  # never try to catch up a long stall
            last = now
            batch = []
            while s.sim.peek_time() < s.clock + LOOKAHEAD and len(batch) < 256:
                batch.append(s.sim.step())
            if batch:
                await sock.send_json({"type": "events", "clock": s.clock, "alpha": s.sim.cfg.alpha, "events": [
                    {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in e.items()}
                    for e in batch
                ]})
            if s.clock >= next_metric:
                next_metric = s.clock + METRIC_EVERY
                snap, snap_t, snap_alpha = s.sim.result(), s.sim.time, s.sim.cfg.alpha
                await sock.send_json(await asyncio.to_thread(live_metrics_from_snapshot, snap, snap_t, snap_alpha))
            await asyncio.sleep(0.03)
        task.result()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        task.cancel()


def main():
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")


if __name__ == "__main__":
    main()
