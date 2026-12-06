"""Event-driven multi-agent loop.

Timing model. Each agent always has one *committed* next onset, visible to
everyone. When that moment arrives the agent decides, just in time,

* the pitch / decay / amplitude of the note that sounds now -- judged against
  everything actually sounding (roughness) and recently played (crowding), and
* the inter-onset interval to its following note -- judged against the other
  agents' committed onsets (hocket pressure) and its rhythm predictor.

The candidate tuple is still (dt, l, d, a) as in the spec; only the moment
at which each component takes effect differs.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field, asdict

import numpy as np

from ..acoustics.niche import (
    boundary,
    onset_sync,
    pulse_entrainment,
    self_habituation,
    spectral_crowding,
    tempo_boundary,
)
from ..acoustics.roughness import F_REF, candidate_roughness
from ..agents.markov_agent import MarkovAgent

DT_MIN, DT_MAX = 0.08, 2.0
L_MIN, L_MAX = 0.0, 4.0
D_MIN, D_MAX = 0.1, 1.5
A_MIN, A_MAX = 0.25, 1.0
_AUDIBLE = 0.003  # residual fundamental amplitude (-50 dB) below which a note is inaudible
_HORIZON = D_MAX * float(np.log(A_MAX / _AUDIBLE))  # longest a note can matter


@dataclass
class SimConfig:
    n_agents: int = 4
    duration: float = 60.0
    seed: int = 0
    # coupling weights
    lambda_c: float = 1.0
    lambda_n: float = 1.0
    lambda_s: float = 1.0
    t_choice: float = 0.5
    # instrument physics
    alpha: float = 1.0
    K: int = 8
    rho: float = 0.75
    quad_points: int = 4
    self_weight: float = 0.12  # echoic sensory memory on own immediately preceding note only
    # niche & acoustic pulse entrainment
    K_crowd: int = 4
    eta_sync: float = 0.5
    tau_mem: float = 1.5
    sigma_erb: float = 1.5
    sigma_t: float = 0.035
    window: float = 4.0
    pulse_weight: float = 0.55
    tau_pulse: float = 6.0
    sigma_pulse: float = 0.025
    habituation_weight: float = 0.35
    tau_hab: float = 6.0
    sigma_erb_self: float = 0.12
    bound_k: float = 0.05
    bound_dt_k: float = 0.08
    center_dt: float = 0.35
    # curiosity
    agent_kind: str = "markov"  # "markov" | "neural"
    curiosity: str = "split"  # "split" (pitch & rhythm Wundt channels) | "wundt" (joint) | "cp"
    rhythm_share: float = 0.35  # "split" only: fraction of s_star assigned to rhythm
    s_star: float = 3.0
    sigma_s: float = 1.2
    mu: float = 0.5
    context_len: int | None = None  # None = agent default (markov 4, neural 8)
    wundt_clip: float = 1.5  # saturate the Wundt penalty beyond this many sigma_s
    boredom_weight: float = 1.6  # extra low-surprisal penalty breaking 0-bit stasis ties
    # proposals
    n_cand: int = 64
    explore_frac: float = 0.15
    motif_frac: float = 0.40
    memory_notes: int = 12  # own recent notes that local proposals are centred on
    # optional grid ablation (0 = strictly unquantised, the default)
    beta_pitch: float = 0.0
    beta_time: float = 0.0
    grid_pitch_steps: int = 12
    grid_time: float = 0.125

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SimResult:
    t: np.ndarray
    l: np.ndarray
    d: np.ndarray
    a: np.ndarray
    agent: np.ndarray
    dt_next: np.ndarray
    config: SimConfig
    surprisal: np.ndarray = field(default_factory=lambda: np.empty(0))

    def __len__(self) -> int:
        return len(self.t)


def _reflect(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = hi - lo
    y = np.mod(x - lo, 2.0 * span)
    return lo + np.where(y > span, 2.0 * span - y, y)


def make_agent(i: int, cfg: SimConfig, rng: np.random.Generator):
    if cfg.agent_kind == "markov":
        return MarkovAgent(
            i, cfg.n_agents, context_len=cfg.context_len or 4, mu=cfg.mu,
            s_star=cfg.s_star, sigma_s=cfg.sigma_s, mode=cfg.curiosity,
            boredom_weight=cfg.boredom_weight,
        )
    if cfg.agent_kind == "neural":
        from ..agents.neural_agent import NeuralAgent

        if cfg.curiosity == "cp":
            raise ValueError('curiosity="cp" is only implemented for agent_kind="markov"')
        return NeuralAgent(
            i, cfg.n_agents, d_model=40, context_len=cfg.context_len or 8,
            mu=cfg.mu, s_star=cfg.s_star, sigma_s=cfg.sigma_s,
            mode=cfg.curiosity, lr=0.008, replay_size=384, batch_size=4,
            train_every=max(1, cfg.n_agents), boredom_weight=cfg.boredom_weight,
            seed=int(rng.integers(2**31)),
        )
    raise ValueError(f"unknown agent_kind {cfg.agent_kind!r}")


class Simulation:
    """Step-able simulation. ``cfg`` may be mutated between steps (live lab)."""

    def __init__(self, cfg: SimConfig | None = None):
        self.cfg = cfg = cfg or SimConfig()
        n = cfg.n_agents
        self.rng = rng = np.random.default_rng(cfg.seed)
        self.agents = [make_agent(i, cfg, rng) for i in range(n)]
        # per-voice state (monophonic: only latest note per voice can still be sounding)
        self.next_onset = rng.uniform(0.0, 1.0, n)
        self.prev_dt = np.exp(rng.uniform(np.log(0.2), np.log(0.7), n))
        self.prev_l = np.full(n, np.nan)
        self.prev_d = rng.uniform(0.3, 1.0, n)
        self.prev_a = rng.uniform(0.5, 0.9, n)
        self._voice_t0 = np.full(n, -np.inf)
        self._voice_l = np.zeros(n)
        self._voice_d = np.ones(n)
        self._voice_a = np.zeros(n)
        self._recent: list[list[tuple[float, float]]] = [[] for _ in range(n)]
        self._scale = np.zeros((n, 3))  # EMA of each utility term's spread
        self._heap = [(float(self.next_onset[i]), i) for i in range(n)]
        heapq.heapify(self._heap)
        # history (amortised growth)
        self._cap = 1024
        self._n = 0
        self._h = {k: np.empty(self._cap) for k in ("t", "l", "d", "a", "dt", "s")}
        self._agent = np.empty(self._cap, dtype=np.int64)
        self.time = 0.0

    # -- history ----------------------------------------------------------
    def _append(self, t, l, d, a, i, dt, s):
        if self._n == self._cap:
            self._cap *= 2
            for k in self._h:
                self._h[k] = np.resize(self._h[k], self._cap)
            self._agent = np.resize(self._agent, self._cap)
        j = self._n
        h = self._h
        h["t"][j], h["l"][j], h["d"][j], h["a"][j], h["dt"][j], h["s"][j] = t, l, d, a, dt, s
        self._agent[j] = i
        self._n += 1

    def result(self) -> SimResult:
        n, h = self._n, self._h
        return SimResult(
            h["t"][:n].copy(), h["l"][:n].copy(), h["d"][:n].copy(), h["a"][:n].copy(),
            self._agent[:n].copy(), h["dt"][:n].copy(), self.cfg, h["s"][:n].copy(),
        )

    # -- proposals --------------------------------------------------------
    def _candidates(self, i: int, agent):
        cfg, rng = self.cfg, self.rng
        C = cfg.n_cand
        first = np.isnan(self.prev_l[i])
        n_exp = C if first else max(1, int(round(cfg.explore_frac * C)))
        n_mot = 0 if first else int(round(cfg.motif_frac * C))
        n_loc = C - n_exp - n_mot
        pl, pdt = self.prev_l[i], self.prev_dt[i]

        l = np.empty(C)
        dt = np.empty(C)
        d = np.clip(self.prev_d[i] * np.exp(rng.normal(0.0, 0.25, C)), D_MIN, D_MAX)
        a = np.clip(self.prev_a[i] + rng.normal(0.0, 0.1, C), A_MIN, A_MAX)

        # broad exploration
        l[:n_exp] = rng.uniform(L_MIN, L_MAX, n_exp)
        dt[:n_exp] = np.exp(rng.uniform(np.log(DT_MIN), np.log(DT_MAX), n_exp))
        d[:n_exp] = rng.uniform(D_MIN, D_MAX, n_exp)
        a[:n_exp] = rng.uniform(A_MIN, A_MAX, n_exp)
        if first:
            return l, dt, d, a
        # multi-scale local perturbations around own recent notes (+ vocal pitch matching)
        s = slice(n_exp, n_exp + n_loc)
        rec = self._recent[i]
        pick = rng.integers(len(rec), size=n_loc)
        cl = np.array([rec[k][0] for k in pick])
        cdt = np.array([rec[k][1] for k in pick])
        sig_l = rng.choice((0.0, 0.005, 0.04, 0.16, 0.35), n_loc)
        if cfg.lambda_s > 0.0 and len(rec) >= 2:
            distinct = [r[0] for r in rec if abs(r[0] - pl) > 0.035]
            if distinct:
                n_alt = n_loc // 2
                cl[:n_alt] = rng.choice(distinct, size=n_alt)
                sig_l[:n_alt] = rng.choice((0.0, 0.004), n_alt)
        other_live = np.where((np.arange(cfg.n_agents) != i) & np.isfinite(self._voice_t0))[0]
        if other_live.size > 0 and n_loc >= 6:
            n_match = max(2, n_loc // 5)
            cl[-n_match:] = self._voice_l[rng.choice(other_live, size=n_match)]
        # scale 0 = replay a remembered/heard pitch; wider scales tune & step
        l[s] = cl + rng.normal(0.0, 1.0, n_loc) * sig_l
        dt_loc = cdt * 2.0 ** (rng.normal(0.0, 1.0, n_loc) * rng.choice((0.0, 0.02, 0.07, 0.20, 0.45), n_loc))
        # sensorimotor timing imitation: echo recent heard ensemble intervals (parallel to pitch matching)
        n_hist = self._n
        if n_hist >= 4 and n_loc >= 8 and cfg.lambda_n > 0.0 and cfg.pulse_weight > 0.0:
            n_beat = max(6, n_loc // 2)
            ht = self._h["t"][max(0, n_hist - 24) : n_hist]
            nh = len(ht)
            if nh >= 3:
                m_idx = rng.integers(1, nh, size=n_beat)
                k_lo = np.maximum(0, m_idx - 8)
                k_idx = k_lo + (rng.integers(0, 8, size=n_beat) % np.maximum(1, m_idx - k_lo))
                ioi = ht[m_idx] - ht[k_idx]
                mult = rng.choice((0.5, 1.0, 1.0, 2.0), size=n_beat)
                per = ioi * mult
                ok = (ioi >= 0.14) & (ioi <= 1.20) & (per >= 0.12)
                if ok.any():
                    rem = self.time + 0.09 - ht[m_idx]
                    n_cyc = np.maximum(1.0, np.ceil(rem / np.maximum(per, 0.12)) + rng.choice((0.0, 0.0, 1.0, 2.0), size=n_beat))
                    cand_dt = (ht[m_idx] + n_cyc * per) - self.time + rng.normal(0.0, 0.004, size=n_beat)
                    ok &= (cand_dt >= DT_MIN) & (cand_dt <= DT_MAX)
                    dt_loc[-n_beat:] = np.where(ok, cand_dt, dt_loc[-n_beat:])
        dt[s] = dt_loc
        # continuations sampled from the agent's own predictor; anchor half to remembered pitch-set
        if n_mot:
            s = slice(n_exp + n_loc, C)
            dl, dr = agent.propose(n_mot, rng)
            base_l = np.where(rng.random(n_mot) < 0.35, cl[:n_mot] if n_mot <= n_loc else pl, pl)
            l[s] = base_l + dl
            dt[s] = pdt * 2.0**dr
        return _reflect(l, L_MIN, L_MAX), np.clip(dt, DT_MIN, DT_MAX), d, a

    # -- one agent turn ---------------------------------------------------
    def step(self) -> dict:
        cfg = self.cfg
        t, i = heapq.heappop(self._heap)
        self.time = t
        agent = self.agents[i]
        # live-tunable agent parameters
        agent.s_star, agent.sigma_s = cfg.s_star, cfg.sigma_s
        agent.wundt_clip = cfg.wundt_clip
        if hasattr(agent, "boredom_weight"):
            agent.boredom_weight = cfg.boredom_weight
        if hasattr(agent, "mu"):
            agent.mu, agent.mode, agent.rhythm_share = cfg.mu, cfg.curiosity, cfg.rhythm_share
        agent.begin_turn()
        l, dt, d, a = self._candidates(i, agent)
        has_prev = not np.isnan(self.prev_l[i])

        n, h = self._n, self._h
        lookback = max(
            cfg.window,
            2.0 * cfg.tau_hab if cfg.habituation_weight != 0.0 else 0.0,
            2.0 * cfg.tau_pulse if cfg.pulse_weight != 0.0 else 0.0,
        )
        lo = int(np.searchsorted(h["t"][:n], t - lookback))
        ht, hl, hag = h["t"][lo:n], h["l"][lo:n], self._agent[lo:n]

        terms = np.zeros((3, cfg.n_cand))
        if cfg.lambda_c != 0.0:
            w_voice = np.ones(cfg.n_agents)
            w_voice[i] = cfg.self_weight
            amp = w_voice * self._voice_a
            live = np.isfinite(self._voice_t0) & (amp * np.exp(-(t - self._voice_t0) / self._voice_d) > _AUDIBLE)
            if live.any():
                terms[0] = -candidate_roughness(
                    l, d, t, self._voice_l[live], amp[live], self._voice_t0[live], self._voice_d[live],
                    cfg.alpha, cfg.K, cfg.rho, cfg.quad_points, F_REF,
                )
        if cfg.lambda_n != 0.0:
            in_win = ht >= t - cfg.window
            others = (hag != i) & in_win
            c_spec = spectral_crowding(
                l, t, hl[others], ht[others], cfg.tau_mem, cfg.sigma_erb, F_REF,
                cfg.alpha, cfg.K_crowd, cfg.rho,
            )
            c_sync = onset_sync(t + dt, np.delete(self.next_onset, i), cfg.sigma_t)
            c_bound = boundary(l, cfg.bound_k) + tempo_boundary(dt, cfg.bound_dt_k, cfg.center_dt)
            c_hab = (
                self_habituation(l, t, hl[hag == i], ht[hag == i], cfg.tau_hab, cfg.sigma_erb_self, F_REF)
                if cfg.habituation_weight != 0.0
                else 0.0
            )
            pulse_win = ht >= t - max(cfg.window, 2.0 * cfg.tau_pulse)
            pulse_res = (
                pulse_entrainment(t + dt, ht[pulse_win], cfg.tau_pulse, cfg.sigma_pulse, cfg.eta_sync, t)
                if cfg.pulse_weight != 0.0
                else 0.0
            )
            terms[1] = -(
                c_spec + cfg.eta_sync * c_sync + c_bound + cfg.habituation_weight * c_hab
            ) + cfg.pulse_weight * pulse_res
        if has_prev:
            dl, dr = l - self.prev_l[i], np.log2(dt / self.prev_dt[i])
            if cfg.lambda_s != 0.0:
                terms[2] = agent.curiosity(dl, dr)

        # put the three pressures on a common scale before weighting
        u = np.zeros(cfg.n_cand)
        lam = (cfg.lambda_c, cfg.lambda_n, cfg.lambda_s)
        for k in range(3):
            if lam[k] == 0.0:
                continue
            sd = float(terms[k].std())
            sc = self._scale[i, k]
            sc = sd if sc == 0.0 else 0.95 * sc + 0.05 * sd
            self._scale[i, k] = sc
            if sc > 1e-12:
                u += lam[k] * terms[k] / sc
        if cfg.beta_pitch:
            u += cfg.beta_pitch * np.cos(2 * np.pi * cfg.grid_pitch_steps * l)
        if cfg.beta_time:
            u += cfg.beta_time * np.cos(2 * np.pi * (t + dt) / cfg.grid_time)

        z = (u - u.max()) / max(cfg.t_choice, 1e-6)
        p = np.exp(z)
        c = int(self.rng.choice(cfg.n_cand, p=p / p.sum()))
        l_c, dt_c, d_c, a_c = float(l[c]), float(dt[c]), float(d[c]), float(a[c])

        s_bits = np.nan
        if has_prev:
            dl_c, dr_c = float(dl[c]), float(dr[c])
            if hasattr(agent, "surprisal"):
                s_bits = float(agent.surprisal(np.array([dl_c]), np.array([dr_c]))[0])
            for ag in self.agents:
                ag.observe(i, dl_c, dr_c, d_c, a_c)
        self._append(t, l_c, d_c, a_c, i, dt_c, s_bits)

        self.prev_l[i], self.prev_dt[i], self.prev_d[i], self.prev_a[i] = l_c, dt_c, d_c, a_c
        self._voice_t0[i], self._voice_l[i], self._voice_d[i], self._voice_a[i] = t, l_c, d_c, a_c
        rec = self._recent[i]
        rec.append((l_c, dt_c))
        if len(rec) > cfg.memory_notes:
            rec.pop(0)
        self.next_onset[i] = t + dt_c
        heapq.heappush(self._heap, (t + dt_c, i))
        return {"t": t, "l": l_c, "d": d_c, "a": a_c, "agent": i, "dt": dt_c, "s": s_bits}

    def peek_time(self) -> float:
        return self._heap[0][0]

    def run(self, duration: float | None = None) -> SimResult:
        end = self.cfg.duration if duration is None else duration
        while self._heap[0][0] < end:
            self.step()
        return self.result()


def simulate(cfg: SimConfig | None = None, **overrides) -> SimResult:
    """Run one episode. ``simulate(lambda_c=5, lambda_n=0)`` style overrides work."""
    cfg = cfg or SimConfig()
    if overrides:
        cfg = SimConfig(**{**cfg.to_dict(), **overrides})
    return Simulation(cfg).run()
