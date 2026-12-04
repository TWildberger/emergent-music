from fastapi.testclient import TestClient

from emergent_music.lab.server import app


def _until(ws, kind, limit=200):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind!r} message")


def test_index_and_presets():
    c = TestClient(app)
    assert "Emergent Music Lab" in c.get("/").text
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
