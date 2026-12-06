"""Hardware MIDI output (macOS CoreMIDI), SMF (.mid) export, and synth audio calibration.

Preserves continuous microtonal pitch (Zero Musical Priors) on outboard hardware:
each monophonic agent ``i`` maps to its own MIDI channel / hardware port (e.g. USB
synths or individual ports of a MOTU MIDI Express interface) and emits 14-bit
Pitch Bend + Expressive CCs immediately before Note-On, scheduled with kernel-level
``mach_absolute_time`` timestamps via macOS ``CoreMIDI.framework``.
"""

from __future__ import annotations

import ctypes
import math
import platform
import struct
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .roughness import F_REF

# C2 = 65.40639 Hz corresponds to MIDI note 36 (since 440 * 2**((36-69)/12) = 65.40639)
MIDI_REF_NOTE = 36.0
VIRTUAL_PORT_ID = "virtual:emergent_music_out"
_K_CF_STRING_ENCODING_UTF8 = 0x08000100


@dataclass
class VoiceRoute:
    """Routing for one monophonic agent to an outboard synth port & channel."""

    port_id: str = VIRTUAL_PORT_ID
    channel: int = 0  # 0-indexed (0..15 -> MIDI Ch 1..16)
    enabled: bool = True
    transpose: int = 0  # semitones (-36..+36)


@dataclass
class MidiRigConfig:
    """Live configuration for hardware MIDI routing, CCs, and emergent clock."""

    enabled: bool = False
    mute_internal_audio: bool = False
    bend_range_semitones: float = 2.0  # ±2 (standard), ±12, ±24, ±48 (MPE)
    quantize_12tet: bool = False  # True = snap to 12-TET (hardware ablation mode)
    gate_scale: float = 0.85  # gate duration = clip(d * gate_scale, 0.05, 4.0)
    # Expressive CCs (set to -1 to disable any individual CC lane)
    cc_surprisal: int = 74  # Brightness / Filter Cutoff (or 1 = Mod Wheel)
    cc_decay: int = 72  # Sound Controller 3: Release Time
    cc_alpha: int = 71  # Harmonic Content / FM Timbre Index
    # Emergent MIDI Clock (24 PPQN derived from ensemble's detected pulse_T0)
    clock_enabled: bool = False
    clock_port_ids: list[str] = field(default_factory=list)
    routes: list[VoiceRoute] = field(default_factory=list)

    def ensure_routes(self, n_agents: int, default_port: str = VIRTUAL_PORT_ID) -> None:
        while len(self.routes) < n_agents:
            idx = len(self.routes)
            self.routes.append(VoiceRoute(port_id=default_port, channel=idx % 16, enabled=True))
        if len(self.routes) > n_agents:
            self.routes = self.routes[:n_agents]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pure Continuous Pitch & Expressive CC Math
# ---------------------------------------------------------------------------


def pitch_to_midi_bend(
    l: float,
    *,
    bend_range_semitones: float = 2.0,
    transpose: int = 0,
    quantize_12tet: bool = False,
) -> tuple[int, int, float]:
    """Convert log-octave ``l`` above C2 into ``(midi_note, bend_14bit, cents_offset)``.

    ``bend_14bit`` is in ``[0, 16383]`` with center ``8192`` (``0.0`` cents).
    """
    m_exact = MIDI_REF_NOTE + 12.0 * float(l) + float(transpose)
    note = int(np.clip(round(m_exact), 0, 127))
    if quantize_12tet:
        return note, 8192, 0.0
    delta_semi = m_exact - float(note)
    cents = delta_semi * 100.0
    rng = max(float(bend_range_semitones), 0.01)
    norm = float(np.clip(delta_semi / rng, -1.0, 1.0))
    bend_14 = int(np.clip(round(8192.0 + norm * 8191.0), 0, 16383))
    return note, bend_14, cents


def bend_bytes(channel: int, bend_14bit: int) -> bytes:
    ch = int(channel) & 0x0F
    b = int(np.clip(bend_14bit, 0, 16383))
    return bytes((0xE0 | ch, b & 0x7F, (b >> 7) & 0x7F))


def note_on_bytes(channel: int, note: int, velocity: int) -> bytes:
    return bytes((0x90 | (int(channel) & 0x0F), int(note) & 0x7F, max(1, min(127, int(velocity)))))


def note_off_bytes(channel: int, note: int) -> bytes:
    return bytes((0x80 | (int(channel) & 0x0F), int(note) & 0x7F, 0))


def cc_bytes(channel: int, cc_num: int, value: int) -> bytes:
    return bytes((0xB0 | (int(channel) & 0x0F), int(cc_num) & 0x7F, max(0, min(127, int(value)))))


def rpn_pitch_bend_range_messages(channel: int, semitones: float) -> list[bytes]:
    """Standard MIDI RPN (0, 0) Pitch Bend Sensitivity messages for ``channel``."""
    semi_int = max(0, min(127, int(math.floor(semitones))))
    cents_int = max(0, min(127, int(round((semitones - semi_int) * 100.0))))
    return [
        cc_bytes(channel, 101, 0),
        cc_bytes(channel, 100, 0),
        cc_bytes(channel, 6, semi_int),
        cc_bytes(channel, 38, cents_int),
        cc_bytes(channel, 101, 127),
        cc_bytes(channel, 100, 127),
    ]


def amplitude_to_velocity(a: float) -> int:
    return int(np.clip(round(20.0 + 107.0 * (float(a) - 0.20) / 0.80), 1, 127))


def decay_to_cc(d: float) -> int:
    return int(np.clip(round(127.0 * (float(d) - 0.10) / 1.40), 0, 127))


def surprisal_to_cc(s: float | None) -> int | None:
    if s is None or not math.isfinite(float(s)):
        return None
    return int(np.clip(round(127.0 * float(s) / 7.5), 0, 127))


def alpha_to_cc(alpha: float) -> int:
    return int(np.clip(round(127.0 * (float(alpha) - 0.85) / 0.40), 0, 127))


def fold_pulse_to_bpm(pulse_t0: float | None, lo_bpm: float = 65.0, hi_bpm: float = 155.0) -> float | None:
    """Convert emergent pulse period ``T0`` (s) into an octave-folded musical BPM."""
    if pulse_t0 is None or not math.isfinite(pulse_t0) or pulse_t0 <= 1e-3:
        return None
    bpm = 60.0 / float(pulse_t0)
    while bpm < lo_bpm:
        bpm *= 2.0
    while bpm > hi_bpm:
        bpm *= 0.5
    return float(bpm)


# ---------------------------------------------------------------------------
# macOS Native CoreMIDI Driver (Zero C-Extension Build Dependencies)
# ---------------------------------------------------------------------------


class _MachTimebaseInfo(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class CoreMidiDriver:
    """Thread-safe macOS CoreMIDI output driver supporting USB & MOTU multi-port rigs.

    Uses ``MIDIPacketListInit`` / ``MIDIPacketListAdd`` from ``CoreMIDI.framework``
    and ``mach_absolute_time`` kernel timestamps so lookahead events clock out
    with sub-millisecond hardware precision. Gracefully degrades to a no-op stub
    on non-macOS systems or inside restricted Mach sandboxes.
    """

    def __init__(self, client_name: str = "EmergentMusicLab") -> None:
        self._lock = threading.Lock()
        self.available = False
        self.virtual_available = False
        self.error: str | None = None
        self._cm: Any = None
        self._cf: Any = None
        self._libc: Any = None
        self._ns_to_ticks: float = 1.0
        self._client = ctypes.c_uint32(0)
        self._out_port = ctypes.c_uint32(0)
        self._virt_src = ctypes.c_uint32(0)
        self._dest_map: dict[str, int] = {}  # port_id -> MIDIEndpointRef
        self._sent_packets: int = 0

        if platform.system() != "Darwin":
            self.error = "CoreMIDI is only available on macOS"
            return

        try:
            cm = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreMIDI.framework/CoreMIDI")
            cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            libc = ctypes.CDLL(None)

            tb = _MachTimebaseInfo()
            libc.mach_timebase_info(ctypes.byref(tb))
            libc.mach_absolute_time.restype = ctypes.c_uint64
            self._ns_to_ticks = float(tb.denom) / float(max(1, tb.numer))

            cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFRelease.restype = None

            cm.MIDIClientCreate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            cm.MIDIClientCreate.restype = ctypes.c_int32
            cm.MIDIOutputPortCreate.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            cm.MIDIOutputPortCreate.restype = ctypes.c_int32
            cm.MIDISourceCreate.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            cm.MIDISourceCreate.restype = ctypes.c_int32

            cm.MIDIGetNumberOfDestinations.argtypes = []
            cm.MIDIGetNumberOfDestinations.restype = ctypes.c_ulong
            cm.MIDIGetDestination.argtypes = [ctypes.c_ulong]
            cm.MIDIGetDestination.restype = ctypes.c_uint32

            cm.MIDIObjectGetStringProperty.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            cm.MIDIObjectGetStringProperty.restype = ctypes.c_int32
            cm.MIDIObjectGetIntegerProperty.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
            cm.MIDIObjectGetIntegerProperty.restype = ctypes.c_int32

            cm.MIDIPacketListInit.argtypes = [ctypes.c_void_p]
            cm.MIDIPacketListInit.restype = ctypes.c_void_p
            cm.MIDIPacketListAdd.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_ubyte),
            ]
            cm.MIDIPacketListAdd.restype = ctypes.c_void_p
            cm.MIDISend.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
            cm.MIDISend.restype = ctypes.c_int32
            cm.MIDIReceived.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            cm.MIDIReceived.restype = ctypes.c_int32

            self._cm, self._cf, self._libc = cm, cf, libc

            s_client = self._cfstr(client_name)
            st = cm.MIDIClientCreate(s_client, None, None, ctypes.byref(self._client))
            cf.CFRelease(s_client)
            if st != 0:
                self.error = f"MIDIClientCreate returned OSStatus {st} (Mach MIDIServer unavailable or sandboxed)"
                return

            s_out = self._cfstr(f"{client_name} Output")
            st_out = cm.MIDIOutputPortCreate(self._client, s_out, ctypes.byref(self._out_port))
            cf.CFRelease(s_out)
            if st_out != 0:
                self.error = f"MIDIOutputPortCreate returned OSStatus {st_out}"
                return

            s_virt = self._cfstr("Emergent Music Lab Out")
            st_virt = cm.MIDISourceCreate(self._client, s_virt, ctypes.byref(self._virt_src))
            cf.CFRelease(s_virt)
            self.virtual_available = st_virt == 0
            self.available = True
            self.refresh_ports()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _cfstr(self, text: str) -> ctypes.c_void_p:
        return self._cf.CFStringCreateWithCString(None, text.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8)

    def _get_str_prop(self, obj: int, prop_name: str) -> str:
        if not self._cm:
            return ""
        key = self._cfstr(prop_name)
        val = ctypes.c_void_p(0)
        st = self._cm.MIDIObjectGetStringProperty(obj, key, ctypes.byref(val))
        self._cf.CFRelease(key)
        if st != 0 or not val.value:
            return ""
        buf = ctypes.create_string_buffer(512)
        ok = self._cf.CFStringGetCString(val, buf, 512, _K_CF_STRING_ENCODING_UTF8)
        self._cf.CFRelease(val)
        return buf.value.decode("utf-8", errors="replace").strip() if ok else ""

    def _get_int_prop(self, obj: int, prop_name: str) -> int | None:
        if not self._cm:
            return None
        key = self._cfstr(prop_name)
        val = ctypes.c_int32(0)
        st = self._cm.MIDIObjectGetIntegerProperty(obj, key, ctypes.byref(val))
        self._cf.CFRelease(key)
        return int(val.value) if st == 0 else None

    def refresh_ports(self) -> list[dict[str, Any]]:
        """Enumerate all connected CoreMIDI hardware destinations + virtual bus."""
        ports: list[dict[str, Any]] = []
        with self._lock:
            self._dest_map.clear()
            if self.virtual_available:
                ports.append(
                    {
                        "id": VIRTUAL_PORT_ID,
                        "name": "Emergent Music Lab Out (Virtual CoreMIDI Bus)",
                        "manufacturer": "Emergent Music",
                        "model": "Virtual Source",
                        "is_virtual": True,
                        "is_motu": False,
                        "offline": False,
                    }
                )
            if not self.available or not self._cm:
                return ports

            n_dest = int(self._cm.MIDIGetNumberOfDestinations())
            for idx in range(n_dest):
                ep = int(self._cm.MIDIGetDestination(idx))
                if not ep:
                    continue
                disp = self._get_str_prop(ep, "displayName")
                name = self._get_str_prop(ep, "name")
                mfg = self._get_str_prop(ep, "manufacturer")
                model = self._get_str_prop(ep, "model")
                uid = self._get_int_prop(ep, "uniqueID")
                offline = bool(self._get_int_prop(ep, "offline") or 0)

                label = disp or " ".join(x for x in (model, name) if x).strip() or f"MIDI Destination {idx + 1}"
                # Avoid looping back into our own virtual source if listed
                if "Emergent Music Lab Out" in label:
                    continue
                port_id = f"hw:{uid}" if uid is not None else f"hw_idx:{idx}"
                self._dest_map[port_id] = ep
                hay = f"{label} {mfg} {model}".lower()
                ports.append(
                    {
                        "id": port_id,
                        "name": label,
                        "manufacturer": mfg,
                        "model": model,
                        "is_virtual": False,
                        "is_motu": ("motu" in hay) or ("express" in hay),
                        "offline": offline,
                    }
                )
        return ports

    def _timestamp_after(self, delay_s: float) -> int:
        if not self._libc:
            return 0
        now_ticks = int(self._libc.mach_absolute_time())
        if delay_s <= 0.0:
            return now_ticks
        delta_ticks = int(round(delay_s * 1e9 * self._ns_to_ticks))
        return now_ticks + max(0, delta_ticks)

    def send_bytes(self, port_id: str, data: bytes, delay_s: float = 0.0) -> bool:
        """Schedule raw MIDI message ``data`` on ``port_id`` ``delay_s`` from now."""
        if not self.available or not self._cm or not data:
            return False
        with self._lock:
            buf = (ctypes.c_ubyte * 512)()
            pkt = self._cm.MIDIPacketListInit(buf)
            arr = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
            ts = self._timestamp_after(delay_s)
            pkt = self._cm.MIDIPacketListAdd(buf, 512, pkt, ts, len(data), arr)
            if not pkt:
                return False
            if port_id == VIRTUAL_PORT_ID and self.virtual_available:
                st = int(self._cm.MIDIReceived(self._virt_src, buf))
            else:
                ep = self._dest_map.get(port_id)
                if not ep:
                    return False
                st = int(self._cm.MIDISend(self._out_port, ep, buf))
            if st == 0:
                self._sent_packets += 1
                return True
            return False

    @property
    def sent_packets(self) -> int:
        return self._sent_packets


# ---------------------------------------------------------------------------
# High-Level Multi-Agent Hardware Synth Engine (Stateful Gate/Choke/Clock)
# ---------------------------------------------------------------------------


class OutboardMidiEngine:
    """Manages per-agent monophonic hardware articulation, CCs, clock, and panic."""

    def __init__(self, driver: Any | None = None) -> None:
        self.driver = driver if driver is not None else CoreMidiDriver()
        self.cfg = MidiRigConfig()
        self._lock = threading.Lock()
        # agent_idx -> (off_wall_monotonic, port_id, channel, midi_note)
        self._active_notes: dict[int, tuple[float, str, int, int]] = {}
        self._last_alpha_cc: dict[tuple[str, int], int] = {}
        # Emergent MIDI clock PLL state
        self.clock_bpm: float | None = None
        self._clock_running: bool = False
        self._next_tick_mono: float | None = None

    def status(self, n_agents: int = 4) -> dict[str, Any]:
        ports = self.driver.refresh_ports()
        with self._lock:
            default_port = self._pick_default_port(ports)
            self.cfg.ensure_routes(n_agents, default_port=default_port)
            return {
                "coremidi_available": bool(getattr(self.driver, "available", False)),
                "coremidi_error": getattr(self.driver, "error", None),
                "sent_packets": int(getattr(self.driver, "sent_packets", 0)),
                "clock_bpm": round(self.clock_bpm, 2) if self.clock_bpm else None,
                "ports": ports,
                "config": self.cfg.to_dict(),
            }

    @staticmethod
    def _pick_default_port(ports: list[dict[str, Any]]) -> str:
        # Prefer first online hardware synth / MOTU port if present, else virtual bus
        for p in ports:
            if not p.get("is_virtual") and not p.get("offline"):
                return str(p["id"])
        return ports[0]["id"] if ports else VIRTUAL_PORT_ID

    def update_config(self, patch: dict[str, Any], n_agents: int = 4) -> dict[str, Any]:
        ports = self.driver.refresh_ports()
        valid_port_ids = {p["id"] for p in ports} | {VIRTUAL_PORT_ID}
        with self._lock:
            self.cfg.ensure_routes(n_agents, default_port=self._pick_default_port(ports))
            prev_enabled = self.cfg.enabled
            prev_clock = self.cfg.clock_enabled

            if "enabled" in patch:
                self.cfg.enabled = bool(patch["enabled"])
            if "mute_internal_audio" in patch:
                self.cfg.mute_internal_audio = bool(patch["mute_internal_audio"])
            if "bend_range_semitones" in patch:
                v = float(patch["bend_range_semitones"])
                if math.isfinite(v):
                    self.cfg.bend_range_semitones = float(np.clip(v, 1.0, 96.0))
            if "quantize_12tet" in patch:
                self.cfg.quantize_12tet = bool(patch["quantize_12tet"])
            if "gate_scale" in patch:
                v = float(patch["gate_scale"])
                if math.isfinite(v):
                    self.cfg.gate_scale = float(np.clip(v, 0.1, 3.0))
            for cc_key in ("cc_surprisal", "cc_decay", "cc_alpha"):
                if cc_key in patch:
                    setattr(self.cfg, cc_key, int(np.clip(int(patch[cc_key]), -1, 127)))
            if "clock_enabled" in patch:
                self.cfg.clock_enabled = bool(patch["clock_enabled"])
            if "clock_port_ids" in patch and isinstance(patch["clock_port_ids"], list):
                self.cfg.clock_port_ids = [str(x) for x in patch["clock_port_ids"] if str(x) in valid_port_ids]
            if "routes" in patch and isinstance(patch["routes"], list):
                new_routes: list[VoiceRoute] = []
                for idx, item in enumerate(patch["routes"][:n_agents]):
                    if not isinstance(item, dict):
                        continue
                    pid = str(item.get("port_id") or VIRTUAL_PORT_ID)
                    ch = int(np.clip(int(item.get("channel", idx % 16)), 0, 15))
                    en = bool(item.get("enabled", True))
                    tr = int(np.clip(int(item.get("transpose", 0)), -36, 36))
                    new_routes.append(VoiceRoute(port_id=pid, channel=ch, enabled=en, transpose=tr))
                if new_routes:
                    self.cfg.routes = new_routes
                    self.cfg.ensure_routes(n_agents, default_port=self._pick_default_port(ports))

            if prev_enabled and not self.cfg.enabled:
                self._panic_locked(ports)
            if prev_clock and not self.cfg.clock_enabled:
                self._stop_clock_locked()
        return self.status(n_agents=n_agents)

    def sync_rpn_bend_range(self, n_agents: int = 4) -> int:
        """Broadcast RPN (0, 0) Pitch Bend Sensitivity to all active agent channels."""
        sent = 0
        with self._lock:
            self.cfg.ensure_routes(n_agents)
            seen: set[tuple[str, int]] = set()
            for r in self.cfg.routes:
                if not r.enabled or (r.port_id, r.channel) in seen:
                    continue
                seen.add((r.port_id, r.channel))
                for idx, msg in enumerate(rpn_pitch_bend_range_messages(r.channel, self.cfg.bend_range_semitones)):
                    if self.driver.send_bytes(r.port_id, msg, delay_s=0.001 * idx):
                        sent += 1
        return sent

    def send_test_note(
        self,
        port_id: str,
        channel: int = 0,
        midi_note: int = 48,
        velocity: int = 100,
        duration_s: float = 0.8,
    ) -> bool:
        """Trigger a clean reference note (default C3 = 48, 130.81 Hz) on a synth port."""
        ch = int(np.clip(channel, 0, 15))
        note = int(np.clip(midi_note, 0, 127))
        self.driver.send_bytes(port_id, bend_bytes(ch, 8192), delay_s=0.0)
        ok = self.driver.send_bytes(port_id, note_on_bytes(ch, note, velocity), delay_s=0.001)
        self.driver.send_bytes(port_id, note_off_bytes(ch, note), delay_s=max(0.05, float(duration_s)))
        return ok

    def panic(self) -> None:
        """Send Note-Off for tracked notes + CC123/CC120 All Notes Off across active ports."""
        ports = self.driver.refresh_ports()
        with self._lock:
            self._panic_locked(ports)

    def _panic_locked(self, ports: list[dict[str, Any]]) -> None:
        for _, (_, pid, ch, note) in list(self._active_notes.items()):
            self.driver.send_bytes(pid, note_off_bytes(ch, note), delay_s=0.0)
        self._active_notes.clear()
        target_ports = {r.port_id for r in self.cfg.routes} | {p["id"] for p in ports}
        target_channels = {r.channel for r in self.cfg.routes} | set(range(8))
        for pid in target_ports:
            for ch in target_channels:
                self.driver.send_bytes(pid, cc_bytes(ch, 123, 0), delay_s=0.0)  # All Notes Off
                self.driver.send_bytes(pid, bend_bytes(ch, 8192), delay_s=0.0)  # Center bend
        self._stop_clock_locked()

    def _stop_clock_locked(self) -> None:
        if self._clock_running:
            ports = self.cfg.clock_port_ids or list({r.port_id for r in self.cfg.routes if r.enabled})
            for pid in ports:
                self.driver.send_bytes(pid, b"\xFC", delay_s=0.0)  # MIDI Stop
            self._clock_running = False
            self._next_tick_mono = None

    def schedule_event(
        self,
        event: dict[str, Any],
        *,
        sim_clock: float,
        alpha: float,
        n_agents: int,
        now_mono: float | None = None,
    ) -> dict[str, Any] | None:
        """Schedule one emergent note event onto CoreMIDI and return browser WebMIDI packet info."""
        now = time.perf_counter() if now_mono is None else now_mono
        ag = int(event["agent"])
        with self._lock:
            self.cfg.ensure_routes(n_agents)
            if ag < 0 or ag >= len(self.cfg.routes):
                return None
            route = self.cfg.routes[ag]
            note, bend_14, cents = pitch_to_midi_bend(
                float(event["l"]),
                bend_range_semitones=self.cfg.bend_range_semitones,
                transpose=route.transpose,
                quantize_12tet=self.cfg.quantize_12tet,
            )
            vel = amplitude_to_velocity(float(event["a"]))
            gate_s = float(np.clip(float(event["d"]) * self.cfg.gate_scale, 0.045, 4.0))
            if "dt" in event and event["dt"] is not None:
                gate_s = min(gate_s, max(0.035, float(event["dt"]) - 0.012))

            delay_s = max(0.002, float(event["t"]) - float(sim_clock))
            onset_mono = now + delay_s

            ccs: list[tuple[int, int]] = []
            if self.cfg.cc_decay >= 0:
                ccs.append((self.cfg.cc_decay, decay_to_cc(float(event["d"]))))
            if self.cfg.cc_surprisal >= 0:
                sv = surprisal_to_cc(event.get("s"))
                if sv is not None:
                    ccs.append((self.cfg.cc_surprisal, sv))
            if self.cfg.cc_alpha >= 0:
                av = alpha_to_cc(alpha)
                if self._last_alpha_cc.get((route.port_id, route.channel)) != av:
                    self._last_alpha_cc[(route.port_id, route.channel)] = av
                    ccs.append((self.cfg.cc_alpha, av))

            if self.cfg.enabled and route.enabled:
                # 1. Cleanly close any still-open note on this monophonic voice 1.5ms before new pitch bend
                prev = self._active_notes.get(ag)
                if prev is not None:
                    prev_off_mono, prev_pid, prev_ch, prev_note = prev
                    if prev_off_mono > onset_mono - 0.002:
                        choke_delay = max(0.0, delay_s - 0.0015)
                        self.driver.send_bytes(prev_pid, note_off_bytes(prev_ch, prev_note), delay_s=choke_delay)

                # 2. Pitch Bend + Expressive CCs first so DIN-MIDI hardware latches pitch before VCA trigger
                self.driver.send_bytes(route.port_id, bend_bytes(route.channel, bend_14), delay_s=delay_s)
                for cc_num, cc_val in ccs:
                    self.driver.send_bytes(route.port_id, cc_bytes(route.channel, cc_num, cc_val), delay_s=delay_s)

                # 3. Note-On 0.8ms after Pitch Bend (prevents analog/FM attack pitch-swoop over 31.25 kbaud DIN)
                self.driver.send_bytes(
                    route.port_id, note_on_bytes(route.channel, note, vel), delay_s=delay_s + 0.0008
                )
                self._active_notes[ag] = (onset_mono + gate_s, route.port_id, route.channel, note)

            return {
                "agent": ag,
                "port_id": route.port_id,
                "channel": route.channel,
                "note": note,
                "velocity": vel,
                "bend_14bit": bend_14,
                "cents": round(cents, 2),
                "gate_s": round(gate_s, 4),
                "ccs": ccs,
            }

    def tick_housekeeping(
        self,
        *,
        paused: bool,
        pulse_t0: float | None = None,
        lookahead_s: float = 0.08,
        now_mono: float | None = None,
    ) -> None:
        """Emit due monophonic Note-Offs and 24-PPQN emergent MIDI Clock ticks."""
        now = time.perf_counter() if now_mono is None else now_mono
        with self._lock:
            if not self.cfg.enabled:
                return
            # 1. Flush Note-Offs falling within the upcoming lookahead window
            for ag, (off_mono, pid, ch, note) in list(self._active_notes.items()):
                if off_mono <= now + lookahead_s:
                    self.driver.send_bytes(pid, note_off_bytes(ch, note), delay_s=max(0.0, off_mono - now))
                    del self._active_notes[ag]

            # 2. Emergent 24-PPQN MIDI Clock derived from ensemble's detected pulse_T0
            if paused or not self.cfg.clock_enabled:
                self._stop_clock_locked()
                return
            target_bpm = fold_pulse_to_bpm(pulse_t0) or 110.0
            self.clock_bpm = (
                target_bpm if self.clock_bpm is None else (0.88 * self.clock_bpm + 0.12 * target_bpm)
            )
            tick_dt = 60.0 / (24.0 * max(30.0, self.clock_bpm))
            ports = self.cfg.clock_port_ids or list({r.port_id for r in self.cfg.routes if r.enabled})
            if not ports:
                return
            if not self._clock_running:
                for pid in ports:
                    self.driver.send_bytes(pid, b"\xFA", delay_s=0.0)  # MIDI Start
                self._clock_running = True
                self._next_tick_mono = now
            assert self._next_tick_mono is not None
            if self._next_tick_mono < now - 0.1:
                self._next_tick_mono = now
            while self._next_tick_mono <= now + lookahead_s:
                d = max(0.0, self._next_tick_mono - now)
                for pid in ports:
                    self.driver.send_bytes(pid, b"\xF8", delay_s=d)  # Timing Clock
                self._next_tick_mono += tick_dt


# ---------------------------------------------------------------------------
# Zero-Dependency Standard MIDI File (.mid Format 1) Exporter
# ---------------------------------------------------------------------------


def _vlq(n: int) -> bytes:
    """Encode non-negative integer ``n`` as a Standard MIDI variable-length quantity."""
    n = max(0, int(n))
    buf = [n & 0x7F]
    n >>= 7
    while n > 0:
        buf.append((n & 0x7F) | 0x80)
        n >>= 7
    buf.reverse()
    return bytes(buf)


def _build_track(events: list[tuple[int, int, bytes]]) -> bytes:
    """Serialize ``[(abs_tick, order_priority, msg_bytes), ...]`` into an ``MTrk`` chunk."""
    events_sorted = sorted(events, key=lambda x: (x[0], x[1]))
    body = bytearray()
    prev_tick = 0
    for tick, _, payload in events_sorted:
        delta = max(0, tick - prev_tick)
        prev_tick = tick
        body.extend(_vlq(delta))
        body.extend(payload)
    # End of Track meta event
    body.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def events_to_midi_bytes(
    t0,
    l,
    d,
    a,
    agent,
    *,
    surprisal=None,
    alpha: float = 1.0,
    bend_range_semitones: float = 2.0,
    quantize_12tet: bool = False,
    gate_scale: float = 0.85,
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> bytes:
    """Serialize multi-agent continuous events to a Format-1 Standard MIDI File (``.mid``).

    Each agent receives its own dedicated track and MIDI channel (Ch 1..N) with
    RPN pitch-bend range headers, 14-bit microtonal Pitch Bend, Expressive CCs,
    and choke-aware Note-On / Note-Off events.
    """
    t0 = np.asarray(t0, dtype=float)
    l = np.asarray(l, dtype=float)
    d = np.asarray(d, dtype=float)
    a = np.asarray(a, dtype=float)
    agent = np.asarray(agent, dtype=int)
    s_arr = np.asarray(surprisal, dtype=float) if surprisal is not None and len(surprisal) == len(t0) else None

    ticks_per_sec = ticks_per_beat * (bpm / 60.0)
    us_per_beat = int(round(60_000_000.0 / bpm))

    # Track 0: Tempo & Title Meta Track
    title = b"Emergent Music Ensemble"
    meta_events: list[tuple[int, int, bytes]] = [
        (0, 0, b"\xFF\x03" + _vlq(len(title)) + title),
        (0, 1, b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big")),
    ]
    tracks = [_build_track(meta_events)]

    voices = sorted(int(v) for v in np.unique(agent)) if len(t0) else [0]
    for v in voices:
        ch = v % 16
        idx = np.where(agent == v)[0]
        idx = idx[np.argsort(t0[idx])]
        trk_events: list[tuple[int, int, bytes]] = []
        name = f"Agent {v} (Ch {ch + 1})".encode("utf-8")
        trk_events.append((0, 0, b"\xFF\x03" + _vlq(len(name)) + name))
        # Declare RPN Pitch Bend Sensitivity at tick 0
        for r_i, r_msg in enumerate(rpn_pitch_bend_range_messages(ch, bend_range_semitones)):
            trk_events.append((0, 1 + r_i, r_msg))
        trk_events.append((0, 10, cc_bytes(ch, 71, alpha_to_cc(alpha))))

        for pos, e_idx in enumerate(idx):
            t_on = max(0.0, float(t0[e_idx]))
            next_t = float(t0[idx[pos + 1]]) if pos + 1 < len(idx) else math.inf
            gate = min(float(np.clip(d[e_idx] * gate_scale, 0.045, 4.0)), max(0.03, next_t - t_on - 0.008))
            tick_on = int(round(t_on * ticks_per_sec))
            tick_off = max(tick_on + 1, int(round((t_on + gate) * ticks_per_sec)))

            note, bend_14, _ = pitch_to_midi_bend(
                float(l[e_idx]),
                bend_range_semitones=bend_range_semitones,
                quantize_12tet=quantize_12tet,
            )
            vel = amplitude_to_velocity(float(a[e_idx]))
            trk_events.append((tick_on, 20, bend_bytes(ch, bend_14)))
            trk_events.append((tick_on, 21, cc_bytes(ch, 72, decay_to_cc(float(d[e_idx])))))
            if s_arr is not None:
                sv = surprisal_to_cc(float(s_arr[e_idx]))
                if sv is not None:
                    trk_events.append((tick_on, 22, cc_bytes(ch, 74, sv)))
            trk_events.append((tick_on, 30, note_on_bytes(ch, note, vel)))
            trk_events.append((tick_off, 10, note_off_bytes(ch, note)))

        tracks.append(_build_track(trk_events))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), ticks_per_beat)
    return header + b"".join(tracks)


def write_midi(path: str | Path, t0, l, d, a, agent, **kwargs: Any) -> Path:
    """Write multi-track microtonal ``.mid`` file to ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(events_to_midi_bytes(t0, l, d, a, agent, **kwargs))
    return out_path


# ---------------------------------------------------------------------------
# Hardware Synth Audio-In Spectral Calibrator (Empirical alpha & rho Fit)
# ---------------------------------------------------------------------------


def calibrate_timbre_from_audio(
    pcm: np.ndarray,
    sr: float = 44100.0,
    *,
    expected_f0: float | None = None,
    max_partials: int = 8,
) -> dict[str, Any]:
    """Fit empirical overtone stretch ``alpha`` and rolloff ``rho`` from synth audio.

    Given a mono recording of a single hardware synthesizer note (e.g. triggered
    via ``send_test_note`` into an audio interface return), extracts the harmonic /
    inharmonic partial series ``f_k ≈ f_0 * k**alpha`` and amplitudes ``A_k ≈ rho**(k-1)``
    using Hann-windowed parabolic FFT peak interpolation, closing the loop between
    outboard analog/FM/modular hardware and ``roughness.py``.
    """
    x = np.asarray(pcm, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x - np.mean(x) if x.size else x
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    if x.size < 2048 or rms < 1e-4:
        raise ValueError("Audio signal too quiet or short to detect synth partials.")

    # Focus on the strongest 0.20s attack-sustain window before upper-partial decay skews rho
    win_len = min(x.size, int(0.20 * sr))
    if x.size > win_len:
        hop = max(128, win_len // 8)
        starts = range(0, x.size - win_len + 1, hop)
        best_s = max(starts, key=lambda s: float(np.mean(x[s : s + win_len] ** 2)))
        seg = x[best_s : best_s + win_len]
    else:
        seg = x

    n_fft = int(2 ** math.ceil(math.log2(max(32768, seg.size * 4))))
    windowed = seg * np.hanning(seg.size)
    mag = np.abs(np.fft.rfft(windowed, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    df = float(freqs[1] - freqs[0])

    def _parabolic_peak(lo_hz: float, hi_hz: float) -> tuple[float, float]:
        i0 = max(1, int(math.floor(lo_hz / df)))
        i1 = min(len(mag) - 2, int(math.ceil(hi_hz / df)))
        if i1 <= i0:
            return 0.0, 0.0
        pk = i0 + int(np.argmax(mag[i0 : i1 + 1]))
        y0, y1, y2 = float(mag[pk - 1]), float(mag[pk]), float(mag[pk + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        f_est = (pk + delta) * df
        a_est = y1 - 0.25 * (y0 - y2) * delta
        return float(f_est), float(max(0.0, a_est))

    # 1. Locate fundamental f0 (near expected_f0 if known, else Harmonic Product Spectrum)
    if expected_f0 is not None and 30.0 <= expected_f0 <= 2000.0:
        f0, a0 = _parabolic_peak(expected_f0 * 0.88, expected_f0 * 1.12)
    else:
        lo_b = max(1, int(45.0 / df))
        hi_b = min(len(mag) // 4, int(1200.0 / df))
        hps = mag[lo_b:hi_b].copy()
        for h in (2, 3):
            hps *= mag[lo_b * h : hi_b * h : h]
        est_hz = (lo_b + int(np.argmax(hps))) * df
        f0, a0 = _parabolic_peak(est_hz * 0.92, est_hz * 1.08)

    if f0 <= 20.0 or a0 <= 0.0:
        raise ValueError("Could not lock onto a fundamental frequency in audio input.")

    # 2. Coarse grid search over alpha in [0.85, 1.25] to lock onto stretched partials
    alpha_grid = np.linspace(0.85, 1.25, 81)
    best_alpha_coarse = 1.0
    best_energy = -1.0
    for a_cand in alpha_grid:
        score = 0.0
        for k in range(2, max_partials + 1):
            fk = f0 * (k**a_cand)
            if fk >= 0.46 * sr:
                break
            _, ak = _parabolic_peak(fk * 0.975, fk * 1.025)
            score += ak
        if score > best_energy:
            best_energy = score
            best_alpha_coarse = float(a_cand)

    # 3. Extract refined partial peaks & fit weighted least-squares alpha and rho
    partials: list[dict[str, float]] = [
        {"k": 1, "freq_hz": round(f0, 3), "rel_amp": 1.0, "stretch_alpha_k": 1.0}
    ]
    noise_floor = float(np.median(mag)) * 4.0
    num_a, den_a = 0.0, 0.0
    num_r, den_r = 0.0, 0.0

    for k in range(2, max_partials + 1):
        fk_pred = f0 * (k**best_alpha_coarse)
        if fk_pred >= 0.46 * sr:
            break
        fk, ak = _parabolic_peak(fk_pred * 0.965, fk_pred * 1.035)
        rel = ak / a0
        if ak > noise_floor and rel >= 0.025 and fk > f0 * 1.15:
            lnk = math.log(k)
            alpha_k = math.log(fk / f0) / lnk
            w = math.sqrt(rel)
            num_a += w * lnk * math.log(fk / f0)
            den_a += w * (lnk * lnk)
            num_r += w * (k - 1) * math.log(min(1.5, max(1e-3, rel)))
            den_r += w * ((k - 1) ** 2)
            partials.append(
                {
                    "k": k,
                    "freq_hz": round(fk, 3),
                    "rel_amp": round(rel, 4),
                    "stretch_alpha_k": round(alpha_k, 4),
                }
            )

    alpha_fit = float(np.clip(num_a / den_a, 0.85, 1.25)) if den_a > 1e-9 else 1.0
    rho_fit = float(np.clip(math.exp(num_r / den_r), 0.25, 0.95)) if den_r > 1e-9 else 0.75
    confidence = round(min(1.0, (len(partials) - 1) / 4.0), 2)

    return {
        "f0_hz": round(f0, 3),
        "alpha": round(alpha_fit, 4),
        "rho": round(rho_fit, 3),
        "n_partials_detected": len(partials),
        "confidence": confidence,
        "partials": partials,
    }
