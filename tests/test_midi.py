from __future__ import annotations

import struct
import numpy as np
from fastapi.testclient import TestClient

from emergent_music.acoustics.midi import (
    OutboardMidiEngine,
    bend_bytes,
    calibrate_timbre_from_audio,
    events_to_midi_bytes,
    fold_pulse_to_bpm,
    pitch_to_midi_bend,
    rpn_pitch_bend_range_messages,
    write_midi,
)
from emergent_music.lab.server import app


class FakeMotuDriver:
    """Deterministic multi-port hardware driver simulating a MOTU MIDI Express + USB synth."""

    def __init__(self) -> None:
        self.available = True
        self.error = None
        self.log: list[tuple[str, bytes, float]] = []

    @property
    def sent_packets(self) -> int:
        return len(self.log)

    def refresh_ports(self) -> list[dict]:
        return [
            {
                "id": "hw:motu_1",
                "name": "MOTU MIDI Express XT — Port 1",
                "manufacturer": "MOTU",
                "model": "MIDI Express XT",
                "is_virtual": False,
                "is_motu": True,
                "offline": False,
            },
            {
                "id": "hw:motu_2",
                "name": "MOTU MIDI Express XT — Port 2",
                "manufacturer": "MOTU",
                "model": "MIDI Express XT",
                "is_virtual": False,
                "is_motu": True,
                "offline": False,
            },
            {
                "id": "hw:usb_synth",
                "name": "Prophet-6 USB MIDI",
                "manufacturer": "Sequential",
                "model": "Prophet-6",
                "is_virtual": False,
                "is_motu": False,
                "offline": False,
            },
        ]

    def send_bytes(self, port_id: str, data: bytes, delay_s: float = 0.0) -> bool:
        self.log.append((port_id, bytes(data), float(delay_s)))
        return True


def test_continuous_pitch_to_14bit_bend_and_quantize_ablation():
    # Exact Just Fifth above C2 (701.955 cents): nearest 12-TET is G2 (MIDI 43 = 700c), +1.955c bend
    l_fifth = np.log2(1.5)
    note, bend_14, cents = pitch_to_midi_bend(l_fifth, bend_range_semitones=2.0)
    assert note == 43
    assert abs(cents - 1.955) < 0.01
    # +1.955c out of 200c = +0.009775 * 8191 ≈ +80 LSBs above 8192
    assert 8265 <= bend_14 <= 8280
    raw = bend_bytes(2, bend_14)
    assert raw[0] == 0xE2
    reconstructed = raw[1] | (raw[2] << 7)
    assert reconstructed == bend_14

    # 12-TET ablation snaps bend to exact center 8192
    q_note, q_bend, q_cents = pitch_to_midi_bend(l_fifth, bend_range_semitones=2.0, quantize_12tet=True)
    assert q_note == 43 and q_bend == 8192 and q_cents == 0.0

    # RPN (0, 0) Pitch Bend Sensitivity message sequence (6 CC packets)
    rpn = rpn_pitch_bend_range_messages(channel=3, semitones=48.0)
    assert len(rpn) == 6
    assert rpn[0] == bytes((0xB3, 101, 0))
    assert rpn[2] == bytes((0xB3, 6, 48))
    assert rpn[5] == bytes((0xB3, 100, 127))


def test_outboard_engine_monophonic_choke_cc_ordering_and_clock():
    drv = FakeMotuDriver()
    eng = OutboardMidiEngine(driver=drv)
    eng.update_config(
        {
            "enabled": True,
            "bend_range_semitones": 2.0,
            "clock_enabled": True,
            "routes": [
                {"port_id": "hw:motu_1", "channel": 0, "enabled": True},
                {"port_id": "hw:motu_2", "channel": 1, "enabled": True},
            ],
        },
        n_agents=2,
    )

    # First note on Agent 0 (MOTU Port 1, Ch 1): Pitch Bend + CCs must precede Note-On
    eng.schedule_event(
        {"t": 1.10, "l": 1.03, "d": 0.8, "a": 0.85, "agent": 0, "dt": 0.5, "s": 3.2},
        sim_clock=1.00,
        alpha=1.08,
        n_agents=2,
        now_mono=10.0,
    )
    statuses = [pkt[0] & 0xF0 for _, pkt, _ in drv.log]
    delays = [d for _, _, d in drv.log]
    assert statuses[0] == 0xE0  # Pitch Bend first
    assert 0xB0 in statuses[:-1]  # Expressive CCs before Note-On
    assert statuses[-1] == 0x90  # Note-On last
    assert delays[-1] > delays[0]  # 0.8ms DIN-MIDI guard delay before Note-On

    # Rapid second note on Agent 0 BEFORE first gate finishes -> must choke previous note first!
    drv.log.clear()
    eng.schedule_event(
        {"t": 1.25, "l": 1.40, "d": 0.6, "a": 0.75, "agent": 0, "dt": 0.4, "s": 2.1},
        sim_clock=1.20,
        alpha=1.08,
        n_agents=2,
        now_mono=10.2,
    )
    assert (drv.log[0][1][0] & 0xF0) == 0x80  # Choke Note-Off for previous note fires first!
    assert drv.log[0][2] < drv.log[1][2]  # Choke happens strictly before new Pitch Bend!

    # Emergent 24-PPQN MIDI Clock from pulse_T0 = 0.25s -> 240 BPM folded into 120 BPM
    assert fold_pulse_to_bpm(0.25) == 120.0
    drv.log.clear()
    eng.tick_housekeeping(paused=False, pulse_t0=0.25, lookahead_s=0.10, now_mono=10.3)
    raw_msgs = [pkt for _, pkt, _ in drv.log]
    assert b"\xFA" in raw_msgs  # MIDI Start emitted
    assert b"\xF8" in raw_msgs  # 24-PPQN Timing Clock ticks emitted

    # Panic sends Note-Off + CC123 All Notes Off + MIDI Stop (0xFC)
    drv.log.clear()
    eng.panic()
    panic_msgs = [pkt for _, pkt, _ in drv.log]
    assert b"\xFC" in panic_msgs
    assert any(len(m) == 3 and (m[0] & 0xF0) == 0xB0 and m[1] == 123 for m in panic_msgs)


def test_smf_midi_file_export_structure(tmp_path):
    t = np.array([0.0, 0.22, 0.45, 0.70])
    l = np.array([0.5, 1.085, 0.52, 1.67])
    d = np.array([0.4, 0.6, 0.5, 0.8])
    a = np.array([0.7, 0.9, 0.6, 0.85])
    ag = np.array([0, 1, 0, 1])
    s = np.array([2.5, 3.8, 1.9, 4.1])

    out = write_midi(tmp_path / "test_out.mid", t, l, d, a, ag, surprisal=s, alpha=1.08)
    raw = out.read_bytes()
    assert raw[:4] == b"MThd"
    hdr_len, fmt, n_tracks, tpb = struct.unpack(">IHHH", raw[4:14])
    assert hdr_len == 6 and fmt == 1 and n_tracks == 3 and tpb == 480
    assert raw.count(b"MTrk") == 3


def test_hardware_audio_spectral_calibrator_recovers_alpha_and_rho():
    sr = 44100.0
    dur = 1.0
    ts = np.arange(int(sr * dur)) / sr
    rng = np.random.default_rng(42)

    for true_alpha, true_rho, f0 in [(1.00, 0.74, 130.813), (1.09, 0.66, 130.813)]:
        sig = np.zeros_like(ts)
        for k in range(1, 8):
            fk = f0 * (k**true_alpha)
            ak = (true_rho ** (k - 1)) * np.exp(-ts / (0.8 / np.sqrt(k)))
            sig += ak * np.sin(2.0 * np.pi * fk * ts)
        sig += rng.normal(0.0, 0.003, size=ts.size)

        fit = calibrate_timbre_from_audio(sig, sr=sr, expected_f0=130.813)
        assert abs(fit["f0_hz"] - f0) < 0.6
        assert abs(fit["alpha"] - true_alpha) < 0.012
        assert abs(fit["rho"] - true_rho) < 0.06
        assert fit["n_partials_detected"] >= 6


def test_lab_server_midi_endpoints_and_export():
    drv = FakeMotuDriver()
    app.state.midi_engine = OutboardMidiEngine(driver=drv)
    try:
        c = TestClient(app)
        st = c.get("/api/midi?n_agents=4").json()
        assert st["coremidi_available"] is True
        assert any(p["is_motu"] for p in st["ports"])

        upd = c.post(
            "/api/midi/config",
            json={"n_agents": 4, "patch": {"enabled": True, "bend_range_semitones": 12.0}},
        ).json()
        assert upd["config"]["enabled"] is True
        assert upd["config"]["bend_range_semitones"] == 12.0

        rpn = c.post("/api/midi/rpn_sync?n_agents=4").json()
        assert rpn["ok"] is True and rpn["messages_sent"] > 0

        ping = c.post(
            "/api/midi/test_note",
            json={"port_id": "hw:motu_1", "channel": 0, "midi_note": 48},
        ).json()
        assert ping["ok"] is True and abs(ping["freq_hz"] - 130.813) < 0.01

        mid_resp = c.get("/api/midi/export?seconds=15")
        assert mid_resp.status_code == 200
        assert mid_resp.content[:4] == b"MThd"

        # Synth calibration endpoint
        ts = np.arange(22050) / 44100.0
        bell_pcm = sum((0.7 ** (k - 1)) * np.sin(2 * np.pi * 130.813 * (k**1.07) * ts) for k in range(1, 7))
        cal = c.post(
            "/api/midi/calibrate",
            json={"pcm": bell_pcm.tolist(), "sr": 44100.0, "expected_f0": 130.813},
        ).json()
        assert abs(cal["alpha"] - 1.07) < 0.012
    finally:
        app.state.midi_engine = None
