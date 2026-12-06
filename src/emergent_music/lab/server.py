"""Interactive emergence lab: FastAPI + WebSocket + ScaleDown Patchbay + Hardware MIDI.

Each browser connection owns one live Simulation. The server steps it in
real time (a little ahead of the wall clock), streams note events to the
browser (WebAudio + Canvas), and optionally schedules continuous 14-bit
microtonal Pitch Bend + Note + Expressive CC + 24-PPQN Clock packets onto
outboard USB / MOTU MIDI Express synthesizers via macOS CoreMIDI.

    uv run python -m emergent_music.lab.server        # http://127.0.0.1:8765
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from ..acoustics.midi import (
    OutboardMidiEngine,
    calibrate_timbre_from_audio,
    events_to_midi_bytes,
    fold_pulse_to_bpm,
)
from ..metrics.emergence import (
    interval_lock, motif_adoption, pitch_entropy, pulse_coherence, stratification_f,
)
from ..presets import PRESETS
from ..scaledown.client import ScaleDownClient
from ..scaledown.lab_director import LabDirector, sanitize_directive
from ..simulation.engine import SimConfig, Simulation

STATIC = Path(__file__).parent / "static"
LOOKAHEAD = 0.30  # seconds the simulation runs ahead of the wall clock
METRIC_EVERY = 2.0
METRIC_WINDOW = 30.0
SYNC_EVERY = 0.12

# name -> (lo, hi): parameters that may change while the ensemble plays
LIVE = {
    "lambda_c": (0.0, 10.0), "lambda_n": (0.0, 10.0), "lambda_s": (0.0, 10.0),
    "s_star": (0.0, 9.0), "sigma_s": (0.2, 4.0), "eta_sync": (-0.5, 1.0),
    "alpha": (0.85, 1.25), "rho": (0.25, 0.95), "t_choice": (0.05, 3.0), "mu": (0.0, 1.0),
    "rhythm_share": (0.0, 1.0), "self_weight": (0.0, 1.0), "explore_frac": (0.0, 0.5),
}
LIVE_CHOICES = {"curiosity": ("wundt", "split", "cp")}
# parameters that need a fresh ensemble
RESET = {"n_agents": (2, 8), "seed": (0, 2**31 - 1)}
RESET_CHOICES = {"agent_kind": ("markov", "neural")}

app = FastAPI(title="Emergent Music Lab")
_DEFAULT_DIRECTOR: LabDirector | None = None
_DEFAULT_MIDI: OutboardMidiEngine | None = None


def get_director() -> LabDirector:
    global _DEFAULT_DIRECTOR
    override = getattr(app.state, "director", None)
    if override is not None:
        return override
    if _DEFAULT_DIRECTOR is None:
        _DEFAULT_DIRECTOR = LabDirector(ScaleDownClient())
    return _DEFAULT_DIRECTOR


def get_midi_engine() -> OutboardMidiEngine:
    global _DEFAULT_MIDI
    override = getattr(app.state, "midi_engine", None)
    if override is not None:
        return override
    if _DEFAULT_MIDI is None:
        _DEFAULT_MIDI = OutboardMidiEngine()
    return _DEFAULT_MIDI


class DirectorRequest(BaseModel):
    prompt: str
    current_config: dict[str, Any] | None = None


class MidiConfigRequest(BaseModel):
    patch: dict[str, Any]
    n_agents: int = 4


class MidiTestNoteRequest(BaseModel):
    port_id: str
    channel: int = 0
    midi_note: int = 48
    velocity: int = 100
    duration_s: float = 0.85


class MidiCalibrateRequest(BaseModel):
    pcm: list[float]
    sr: float = 44100.0
    expected_f0: float | None = None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/presets")
def presets():
    return {"presets": PRESETS, "defaults": SimConfig().to_dict(), "live": LIVE}


@app.post("/api/director")
async def api_director(req: DirectorRequest):
    cfg = req.current_config if isinstance(req.current_config, dict) else SimConfig().to_dict()
    return await get_director().direct(req.prompt, current_config=cfg)


@app.get("/api/midi")
def api_midi_status(n_agents: int = Query(default=4, ge=1, le=16)):
    return get_midi_engine().status(n_agents=n_agents)


@app.post("/api/midi/config")
def api_midi_config(req: MidiConfigRequest):
    return get_midi_engine().update_config(req.patch, n_agents=max(1, min(16, req.n_agents)))


@app.post("/api/midi/rpn_sync")
def api_midi_rpn_sync(n_agents: int = Query(default=4, ge=1, le=16)):
    sent = get_midi_engine().sync_rpn_bend_range(n_agents=n_agents)
    return {"ok": True, "messages_sent": sent, "status": get_midi_engine().status(n_agents=n_agents)}


@app.post("/api/midi/test_note")
def api_midi_test_note(req: MidiTestNoteRequest):
    ok = get_midi_engine().send_test_note(
        port_id=req.port_id,
        channel=req.channel,
        midi_note=req.midi_note,
        velocity=req.velocity,
        duration_s=req.duration_s,
    )
    return {"ok": ok, "midi_note": req.midi_note, "freq_hz": round(440.0 * 2.0 ** ((req.midi_note - 69) / 12.0), 3)}


@app.post("/api/midi/panic")
def api_midi_panic(n_agents: int = Query(default=4, ge=1, le=16)):
    get_midi_engine().panic()
    return {"ok": True, "status": get_midi_engine().status(n_agents=n_agents)}


@app.post("/api/midi/calibrate")
def api_midi_calibrate(req: MidiCalibrateRequest):
    try:
        arr = np.asarray(req.pcm, dtype=np.float64)
        return calibrate_timbre_from_audio(arr, sr=req.sr, expected_f0=req.expected_f0)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/midi/export")
def api_midi_export(seconds: float = Query(default=60.0, ge=5.0, le=600.0)):
    sess: Session | None = getattr(app.state, "latest_session", None)
    midi = get_midi_engine()
    if sess is None:
        sim = Simulation(SimConfig(duration=min(seconds, 30.0)))
        r = sim.run()
        t_cut = 0.0
    else:
        r = sess.sim.result()
        t_cut = max(0.0, float(sess.clock) - float(seconds))

    m = (r.t >= t_cut) & (r.t <= (float(sess.clock) if sess is not None else math.inf))
    t_sel = r.t[m] - (r.t[m][0] if m.any() else 0.0)
    s_sel = r.surprisal[m] if len(r.surprisal) == len(r.t) else None
    bpm = midi.clock_bpm or 120.0
    raw = events_to_midi_bytes(
        t_sel,
        r.l[m],
        r.d[m],
        r.a[m],
        r.agent[m],
        surprisal=s_sel,
        alpha=r.config.alpha,
        bend_range_semitones=midi.cfg.bend_range_semitones,
        quantize_12tet=midi.cfg.quantize_12tet,
        gate_scale=midi.cfg.gate_scale,
        bpm=bpm,
    )
    return Response(
        content=raw,
        media_type="audio/midi",
        headers={"Content-Disposition": 'attachment; filename="emergent_session.mid"'},
    )


def _clean(params: dict, allow_reset: bool) -> dict:
    out = {}
    for k, v in (params or {}).items():
        if k in LIVE and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            lo, hi = LIVE[k]
            out[k] = float(min(max(v, lo), hi))
        elif k in LIVE_CHOICES and v in LIVE_CHOICES[k]:
            out[k] = v
        elif allow_reset and k in RESET and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            lo, hi = RESET[k]
            out[k] = int(min(max(round(v), lo), hi))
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
        "pulse_bpm": _finite(fold_pulse_to_bpm(T0)),
        "surprisal": _finite(float(np.nanmean(r.surprisal[m])) if np.isfinite(r.surprisal[m]).any() else None),
    }


class Session:
    def __init__(self):
        self.ramps: dict[str, dict[str, float]] = {}
        self.last_pulse_t0: float | None = None
        self.new(SimConfig(duration=math.inf))
        self.paused = False

    def new(self, cfg: SimConfig):
        self.sim = Simulation(cfg)
        self.clock = 0.0  # simulated seconds the wall clock has released
        self.ramps = {}
        self.last_pulse_t0 = None

    def handle(self, msg: dict) -> dict | None:
        kind = msg.get("type")
        midi = get_midi_engine()
        if kind == "set":
            for k, v in _clean(msg.get("params"), allow_reset=False).items():
                if k == "curiosity" and v == "cp" and self.sim.cfg.agent_kind == "neural":
                    continue  # compression progress exists only for Markov agents
                setattr(self.sim.cfg, k, v)
                self.ramps.pop(k, None)
        elif kind == "reset":
            if midi.cfg.enabled:
                midi.panic()
            base = self.sim.cfg.to_dict()
            if msg.get("preset") in PRESETS:
                keep = {k: base[k] for k in ("n_agents", "seed")}
                base = {**SimConfig().to_dict(), **keep, **PRESETS[msg["preset"]]}
            base.update(_clean(msg.get("params"), allow_reset=True))
            base["duration"] = math.inf
            if base.get("agent_kind") == "neural" and base.get("curiosity") == "cp":
                base["curiosity"] = "split"
            self.new(SimConfig(**base))
            return {"type": "reset", "config": self._config(), "midi": midi.status(self.sim.cfg.n_agents)}
        elif kind == "pause":
            self.paused = bool(msg.get("paused"))
            if self.paused and midi.cfg.enabled:
                midi.panic()
        elif kind == "midi_config":
            st = midi.update_config(msg.get("patch") or {}, n_agents=self.sim.cfg.n_agents)
            return {"type": "midi_status", "midi": st}
        elif kind == "midi_panic":
            midi.panic()
            return {"type": "midi_status", "midi": midi.status(self.sim.cfg.n_agents)}
        return None

    def apply_directive(self, directive: dict[str, Any]) -> list[dict[str, Any]]:
        clean = sanitize_directive(
            directive,
            intent=str(directive.get("intent") or "immediate_patch"),
            source=str(directive.get("source") or "offline_fallback"),
        )
        replies: list[dict[str, Any]] = []

        if clean["reset"]:
            if get_midi_engine().cfg.enabled:
                get_midi_engine().panic()
            base = self.sim.cfg.to_dict()
            base.update(_clean(clean["reset"], allow_reset=True))
            base["duration"] = math.inf
            self.new(SimConfig(**base))
            replies.append({"type": "reset", "config": self._config()})

        for k, v in _clean(clean["immediate"], allow_reset=False).items():
            setattr(self.sim.cfg, k, v)
            self.ramps.pop(k, None)

        for item in clean["ramps"]:
            p = item["param"]
            if p not in LIVE:
                continue
            lo, hi = LIVE[p]
            tgt = float(min(max(float(item["target"]), lo), hi))
            dur = max(0.05, float(item["duration_s"]))
            self.ramps[p] = {
                "start": float(getattr(self.sim.cfg, p)),
                "target": tgt,
                "t0": self.clock,
                "duration_s": dur,
            }

        replies.append({"type": "director", "directive": clean, "config": self._config()})
        replies.append({"type": "config_sync", "config": self._config(), "active_ramps": list(self.ramps.keys())})
        return replies

    def advance_ramps(self) -> bool:
        if not self.ramps:
            return False
        for p, spec in list(self.ramps.items()):
            elapsed = max(0.0, self.clock - spec["t0"])
            dur = max(1e-6, spec["duration_s"])
            lo, hi = LIVE[p]
            if elapsed >= dur:
                setattr(self.sim.cfg, p, float(min(max(spec["target"], lo), hi)))
                del self.ramps[p]
            else:
                frac = elapsed / dur
                val = spec["start"] + frac * (spec["target"] - spec["start"])
                setattr(self.sim.cfg, p, float(min(max(val, lo), hi)))
        return True

    def _config(self) -> dict:
        c = self.sim.cfg.to_dict()
        c.pop("duration")
        return c


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    s = Session()
    app.state.latest_session = s
    midi = get_midi_engine()
    await sock.send_json({"type": "reset", "config": s._config(), "midi": midi.status(s.sim.cfg.n_agents)})

    async def reader():
        while True:
            msg = await sock.receive_json()
            if msg.get("type") == "direct":
                directive = await get_director().direct(
                    str(msg.get("prompt") or ""),
                    current_config=s._config(),
                )
                for rep in s.apply_directive(directive):
                    await sock.send_json(rep)
            else:
                reply = s.handle(msg)
                if reply:
                    await sock.send_json(reply)

    task = asyncio.create_task(reader())
    loop = asyncio.get_running_loop()
    last, next_metric, last_sync = loop.time(), METRIC_EVERY, 0.0
    try:
        while not task.done():
            now = loop.time()
            had_ramps = bool(s.ramps)
            if not s.paused:
                s.clock += min(now - last, 0.5)  # never try to catch up a long stall
                if s.advance_ramps() and (now - last_sync >= SYNC_EVERY or (had_ramps and not s.ramps)):
                    last_sync = now
                    await sock.send_json(
                        {"type": "config_sync", "config": s._config(), "active_ramps": list(s.ramps.keys())}
                    )
            last = now
            batch = []
            while s.sim.peek_time() < s.clock + LOOKAHEAD and len(batch) < 256:
                batch.append(s.sim.step())
            if batch:
                midi_packets = [
                    midi.schedule_event(
                        e, sim_clock=s.clock, alpha=s.sim.cfg.alpha, n_agents=s.sim.cfg.n_agents
                    )
                    for e in batch
                ]
                await sock.send_json({
                    "type": "events",
                    "clock": s.clock,
                    "alpha": s.sim.cfg.alpha,
                    "events": [
                        {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in e.items()}
                        for e in batch
                    ],
                    "midi_packets": [p for p in midi_packets if p is not None],
                    "midi_sent": int(getattr(midi.driver, "sent_packets", 0)),
                })
            midi.tick_housekeeping(paused=s.paused, pulse_t0=s.last_pulse_t0, lookahead_s=0.08)
            if s.clock >= next_metric:
                next_metric = s.clock + METRIC_EVERY
                snap, snap_t, snap_alpha = s.sim.result(), s.sim.time, s.sim.cfg.alpha
                m_msg = await asyncio.to_thread(live_metrics_from_snapshot, snap, snap_t, snap_alpha)
                if m_msg.get("pulse_T0"):
                    s.last_pulse_t0 = float(m_msg["pulse_T0"])
                m_msg["midi_clock_bpm"] = round(midi.clock_bpm, 1) if midi.clock_bpm else None
                m_msg["midi_sent"] = int(getattr(midi.driver, "sent_packets", 0))
                await sock.send_json(m_msg)
            await asyncio.sleep(0.03)
        task.result()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if midi.cfg.enabled:
            midi.panic()
        task.cancel()


def main():
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")


if __name__ == "__main__":
    main()
