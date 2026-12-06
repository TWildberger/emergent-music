import time

import numpy as np

from emergent_music.agents.base import VOCAB
from emergent_music.agents.neural_agent import IN_DIM, NeuralAgent, _TwoLayerGRU, _embed_event
from emergent_music.metrics.emergence import summarize
from emergent_music.simulation.engine import simulate

MOTIF = [(7 / 12, 0.0), (-3 / 12, 0.5), (-4 / 12, -0.5), (0.0, 0.0)]


def test_neural_tabula_rasa_is_exact_uniform():
    a = NeuralAgent(0, 2, seed=42)
    a.begin_turn()
    assert np.isclose(a._p.sum(), 1.0)
    assert np.allclose(a._p, 1.0 / VOCAB)
    assert np.isclose(a.surprisal(0.25, 0.0), np.log2(VOCAB))


def test_bptt_gradients_match_finite_differences():
    """Verify exact analytical BPTT through both GRU layers and the output head."""
    rng = np.random.default_rng(7)
    net = _TwoLayerGRU(d_model=8, lr=0.01, seed=3)
    # Seed non-zero output weights so head backprop into hidden states is active too
    net.Wp[:] = rng.normal(0.0, 0.1, net.Wp.shape)
    net.Wr[:] = rng.normal(0.0, 0.1, net.Wr.shape)
    net.Wj[:] = rng.normal(0.0, 0.05, net.Wj.shape)

    bx = rng.normal(0.0, 0.6, size=(2, 4, IN_DIM))
    by = np.array([[10, 420, 727, -1], [727, 15, 88, 300]], dtype=np.int64)
    _, grads = net.loss_and_grads(bx, by)

    eps = 1e-5
    for p, g in zip(net.params, grads):
        # Spot-check 6 random coordinates per parameter tensor
        flat_p = p.ravel()
        flat_g = g.ravel()
        picks = rng.choice(flat_p.size, size=min(6, flat_p.size), replace=False)
        for idx in picks:
            orig = flat_p[idx]
            flat_p[idx] = orig + eps
            lp, _ = net.loss_and_grads(bx, by)
            flat_p[idx] = orig - eps
            lm, _ = net.loss_and_grads(bx, by)
            flat_p[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            assert np.allclose(flat_g[idx], num_g, rtol=2e-3, atol=1e-5), (flat_g[idx], num_g)


def test_neural_agent_learns_motif_and_imitates_ensemble():
    a = NeuralAgent(0, 2, d_model=32, mu=0.5, lr=0.03, seed=11)
    before = float(a.surprisal(*MOTIF[0]))
    for _ in range(16):
        for dl, dr in MOTIF:
            a.observe(0, dl, dr)
    a.begin_turn()
    after = float(a.surprisal(*MOTIF[0]))
    assert after < before - 3.0
    assert float(a.surprisal(1.6, 2.0)) > after + 2.5

    # Cross-voice imitation: voice 1 plays MOTIF, voice 0 echoes prefix
    b = NeuralAgent(0, 2, d_model=32, mu=0.35, lr=0.03, seed=12)
    for _ in range(16):
        for dl, dr in MOTIF:
            b.observe(1, dl, dr)
    for dl, dr in MOTIF[:3]:
        b.observe(0, dl, dr)
    b.begin_turn()
    assert float(b.surprisal(*MOTIF[3])) < before - 2.0


def test_neural_simulation_and_pca_probe():
    r = simulate(agent_kind="neural", duration=15.0, seed=2)
    assert len(r) > 20
    s = summarize(r.t, r.l, r.agent)
    assert np.isfinite(s["h_pitch"]) and s["n_events"] == len(r)

    a = NeuralAgent(0, 2, d_model=16, seed=5)
    for k in range(15):
        a.observe(k % 2, (k % 5 - 2) * 0.1, 0.0)
    probe = a.representation_pca(2)
    assert probe["coords"].shape == (15, 2)
    assert probe["explained_variance_ratio"].shape == (2,)
    assert 0.0 < probe["explained_variance_ratio"].sum() <= 1.0001


def test_embed_event_has_zero_harmonic_octave_bias():
    """Feature embedding must not wrap dl=1.0 back onto dl=0.0 (no 2:1 harmonic prior)."""
    e0 = _embed_event(0.0, 0.0, 0.5, 0.7, 1.0)
    assert e0.shape == (IN_DIM,) and IN_DIM == 9
    dists = [
        float(np.linalg.norm(_embed_event(dl, 0.0, 0.5, 0.7, 1.0) - e0))
        for dl in (0.25, 0.6, 0.9, 1.0, 1.08, 1.5)
    ]
    # Distance from unison must grow strictly monotonically right past dl=1.0 and stretched octaves
    assert all(dists[i] < dists[i + 1] for i in range(len(dists) - 1)), dists


def test_cross_voice_imitation_when_other_voice_moved_on():
    """Voice 0 must predict MOTIF[3] from its own MOTIF[:3] prefix even after voice 1 moves to a different step."""
    b = NeuralAgent(0, 2, d_model=32, mu=0.2, lr=0.03, seed=21)
    before = float(b.surprisal(*MOTIF[3]))
    for _ in range(18):
        for dl, dr in MOTIF:
            b.observe(1, dl, dr)
    # Voice 1 now advances to MOTIF[0], MOTIF[1] (so voice 1's own context expects MOTIF[2], NOT MOTIF[3])
    b.observe(1, *MOTIF[0])
    b.observe(1, *MOTIF[1])
    # Voice 0 plays MOTIF[:3]; its ensemble continuation must condition on voice 0's prefix -> MOTIF[3]
    for dl, dr in MOTIF[:3]:
        b.observe(0, dl, dr)
    b.begin_turn()
    s_m3 = float(b.surprisal(*MOTIF[3]))
    s_m2 = float(b.surprisal(*MOTIF[2]))
    assert s_m3 < before - 2.0
    assert s_m3 < s_m2 - 1.0


def test_neural_60s_speed_budget():
    """60 s of N=4 neural multi-agent simulation runs in < 2.5 s."""
    simulate(agent_kind="neural", duration=3.0, seed=0)  # warm-up
    t0 = time.perf_counter()
    r = simulate(agent_kind="neural", duration=60.0, seed=1)
    elapsed = time.perf_counter() - t0
    assert len(r) > 80
    assert elapsed < 2.5, f"60s neural simulation took {elapsed:.2f}s"


def test_neural_config_plumbing_and_bounded_hidden_log():
    import pytest

    from emergent_music.simulation.engine import SimConfig, Simulation

    assert Simulation(SimConfig(agent_kind="neural")).agents[0].context_len == 8
    sim = Simulation(SimConfig(agent_kind="neural", context_len=5, curiosity="wundt", mu=0.3))
    ag = sim.agents[0]
    assert (ag.context_len, ag.mode, ag.mu) == (5, "wundt", 0.3)
    with pytest.raises(ValueError):
        Simulation(SimConfig(agent_kind="neural", curiosity="cp"))

    a = NeuralAgent(0, 2, d_model=8, hidden_log_max=10, seed=1)
    for k in range(25):
        a.observe(k % 2, (k % 5 - 2) * 0.1, 0.0)
    assert len(a.hidden_log) == 10
    assert a.representation_pca(2)["coords"].shape == (10, 2)
