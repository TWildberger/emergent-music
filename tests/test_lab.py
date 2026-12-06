import pytest
from fastapi.testclient import TestClient

from emergent_music.lab.server import Session, app
from emergent_music.scaledown.lab_director import LabDirector


def _until(ws, kind, limit=200):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind!r} message")


def test_index_and_presets():
    c = TestClient(app)
    html = c.get("/").text
    assert "Emergent Music Lab" in html
    assert "Physics Patchbay" in html
    body = c.get("/api/presets").json()
    assert "drone" in body["presets"] and "lambda_c" in body["live"]


def test_stream_hot_swap_and_reset():
    with TestClient(app).websocket_connect("/ws") as ws:
        first = ws.receive_json()
        assert first["type"] == "reset" and first["config"]["n_agents"] == 4
        ev = _until(ws, "events")
        e = ev["events"][0]
        assert {"t", "l", "d", "a", "agent", "dt"} <= set(e) and 0.0 <= e["l"] <= 4.0

        # live change: applied without a restart, clamped to the allowed range
        ws.send_json({"type": "set", "params": {"alpha": 1.08, "lambda_c": 999, "n_agents": 7, "bogus": 1}})
        assert _until(ws, "events")["alpha"] in (1.0, 1.08)
        for _ in range(20):
            if _until(ws, "events")["alpha"] == 1.08:
                break
        else:
            raise AssertionError("alpha never hot-swapped")

        ws.send_json({"type": "reset", "preset": "drone", "params": {"n_agents": 6, "seed": 5}})
        cfg = _until(ws, "reset")["config"]
        assert cfg["n_agents"] == 6 and cfg["lambda_n"] == 0.0 and cfg["lambda_c"] == 5.0
        assert max(x["agent"] for _ in range(8) for x in _until(ws, "events")["events"]) <= 5

        ws.send_json({"type": "reset", "params": {"agent_kind": "neural", "n_agents": 3, "seed": 2}})
        cfg_n = _until(ws, "reset")["config"]
        assert cfg_n["agent_kind"] == "neural" and cfg_n["n_agents"] == 3
        ev_n = _until(ws, "events")
        assert len(ev_n["events"]) >= 1

        # compression progress is Markov-only: ignored live on a neural ensemble...
        ws.send_json({"type": "set", "params": {"curiosity": "cp"}})
        ws.send_json({"type": "reset", "params": {"seed": 3}})
        assert _until(ws, "reset")["config"]["curiosity"] != "cp"
        # ...and coerced when switching a cp Markov ensemble to neural
        ws.send_json({"type": "reset", "params": {"agent_kind": "markov", "curiosity": "cp"}})
        assert _until(ws, "reset")["config"]["curiosity"] == "cp"
        ws.send_json({"type": "reset", "params": {"agent_kind": "neural"}})
        assert _until(ws, "reset")["config"]["curiosity"] == "split"
        assert len(_until(ws, "events")["events"]) >= 1


def test_session_ramp_interpolation_and_manual_override():
    s = Session()
    assert s.sim.cfg.alpha == pytest.approx(1.0)
    replies = s.apply_directive(
        {
            "intent": "timed_ramp",
            "source": "offline_fallback",
            "immediate": {"curiosity": "cp"},
            "ramps": [
                {"param": "alpha", "target": 1.10, "duration_s": 4.0},
                {"param": "lambda_c", "target": 5.0, "duration_s": 4.0},
            ],
            "reset": None,
            "rationale": "Interpolate to stretched consonance.",
        }
    )
    assert replies[0]["type"] == "director"
    assert replies[1]["type"] == "config_sync"
    assert set(replies[1]["active_ramps"]) == {"alpha", "lambda_c"}
    assert s.sim.cfg.curiosity == "cp"

    # Halfway through 4.0s ramp
    s.clock = 2.0
    assert s.advance_ramps() is True
    assert s.sim.cfg.alpha == pytest.approx(1.05)
    assert s.sim.cfg.lambda_c == pytest.approx(3.0)

    # Manual slider `set` on lambda_c cancels only lambda_c's ramp while alpha continues
    s.handle({"type": "set", "params": {"lambda_c": 2.0}})
    assert "lambda_c" not in s.ramps and "alpha" in s.ramps

    # Complete ramp at 4.0s
    s.clock = 4.2
    assert s.advance_ramps() is True
    assert s.sim.cfg.alpha == pytest.approx(1.10)
    assert s.sim.cfg.lambda_c == pytest.approx(2.0)
    assert s.ramps == {}


def test_api_director_and_ws_direct_patchbay():
    prev_director = getattr(app.state, "director", None)
    app.state.director = LabDirector(offline=True)
    try:
        c = TestClient(app)
        resp = c.post(
            "/api/director",
            json={"prompt": "Morph to Javanese bell over 10s", "current_config": {"alpha": 1.0, "lambda_c": 1.0}},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == "timed_ramp"
        assert any(r["param"] == "alpha" and r["target"] == pytest.approx(1.08) for r in body["ramps"])
        assert body["rationale"]

        with c.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["type"] == "reset"

            # Immediate hocket patch via natural language over WS
            ws.send_json({"type": "direct", "prompt": "Shift into tight interlocking hocket"})
            dir_msg = _until(ws, "director")
            assert dir_msg["directive"]["immediate"]["eta_sync"] == pytest.approx(0.95)
            sync_msg = _until(ws, "config_sync")
            assert sync_msg["config"]["eta_sync"] == pytest.approx(0.95)

            # Fast 0.5s morph ramp over WS: verify live config_sync / events advance alpha toward 1.08
            ws.send_json({"type": "direct", "prompt": "Morph to Javanese bell over 0.5s"})
            _until(ws, "director")
            seen_alphas = set()
            for _ in range(40):
                ev = _until(ws, "events")
                seen_alphas.add(round(ev["alpha"], 4))
                if abs(ev["alpha"] - 1.08) < 1e-4:
                    break
            assert any(a > 1.0 for a in seen_alphas)
    finally:
        app.state.director = prev_director
