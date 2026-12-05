import numpy as np

from emergent_music.agents.base import VOCAB, tokenize, wundt
from emergent_music.agents.markov_agent import BackoffModel, MarkovAgent

# a 4-note figure as (pitch step in octaves, log2 rhythm ratio)
MOTIF = [(7 / 12, 0.0), (-3 / 12, 1.0), (-4 / 12, -1.0), (0.0, 0.0)]


def _play(agent, voice, repeats):
    for _ in range(repeats):
        for dl, dr in MOTIF:
            agent.observe(voice, dl, dr)


def test_tabula_rasa_is_uniform():
    m = BackoffModel()
    p = m.dist(())
    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(p, 1.0 / VOCAB)
    a = MarkovAgent(0, 2)
    assert np.isclose(a.surprisal(0.3, 0.0), np.log2(VOCAB))


def test_distribution_stays_normalised_while_learning():
    rng = np.random.default_rng(0)
    m = BackoffModel()
    ctx = ()
    for _ in range(300):
        tok = int(rng.integers(VOCAB))
        m.update(ctx, tok)
        ctx = (ctx + (tok,))[-4:]
        assert np.isclose(m.dist(ctx).sum(), 1.0)


def test_learned_motif_becomes_predictable():
    a = MarkovAgent(0, 2)
    before = a.surprisal(*MOTIF[0])
    _play(a, 0, 12)
    a.begin_turn()  # context now ends with the full motif -> expects its first step
    after = a.surprisal(*MOTIF[0])
    assert after < 1.5 < before
    # a continuation never heard stays surprising
    assert a.surprisal(0.9, 2.0) > 6.0


def test_transposition_and_tempo_invariance():
    """Tokens are relational: the same figure starting from any pitch and at
    any tempo yields identical tokens, hence identical predictions."""
    def tokens(l0, ioi0):
        l, ioi, out = l0, ioi0, []
        for dl, dr in MOTIF:
            l_next, ioi_next = l + dl, ioi * 2.0**dr
            out.append(int(tokenize(l_next - l, np.log2(ioi_next / ioi))))
            l, ioi = l_next, ioi_next
        return out

    assert tokens(0.5, 0.2) == tokens(3.1, 0.9)


def test_imitation_across_voices():
    """A figure only ever played by voice 1 becomes expected for voice 0."""
    a = MarkovAgent(0, 2, mu=0.5)
    _play(a, 1, 12)
    # voice 0 starts the figure itself (three of four steps)...
    for dl, dr in MOTIF[:3]:
        a.observe(0, dl, dr)
    a.begin_turn()
    # ...and the ensemble model predicts the borrowed ending
    assert a.surprisal(*MOTIF[3]) < 2.5
    loner = MarkovAgent(0, 2, mu=1.0)  # ignores the ensemble
    _play(loner, 1, 12)
    for dl, dr in MOTIF[:3]:
        loner.observe(0, dl, dr)
    loner.begin_turn()
    assert loner.surprisal(*MOTIF[3]) > a.surprisal(*MOTIF[3]) + 1.0


def test_wundt_peak_and_saturation():
    s = np.linspace(0.0, 12.0, 241)
    w = wundt(s, 2.2, 1.2)
    assert np.isclose(s[w.argmax()], 2.2)
    assert w.max() == 0.0
    # symmetric inverted U
    assert np.isclose(wundt(1.2, 2.2, 1.2), wundt(3.2, 2.2, 1.2))
    clipped = wundt(s, 2.2, 1.2, clip_sigmas=1.5)
    assert clipped.min() == -0.5 * 1.5**2
    assert np.isclose(clipped[-1], clipped[0])  # boring == bewildering


def test_agent_prefers_moderate_surprise():
    a = MarkovAgent(0, 1, s_star=2.2, sigma_s=1.2)
    rng = np.random.default_rng(1)
    # a voice that mostly repeats, sometimes steps up a fifth, rarely leaps
    for _ in range(200):
        r = rng.random()
        a.observe(0, 0.0 if r < 0.7 else (7 / 12 if r < 0.95 else -1.0), 0.0)
    a.begin_turn()
    s = a.surprisal(np.array([0.0, 7 / 12, 1.7]), np.zeros(3))
    c = a.curiosity(np.array([0.0, 7 / 12, 1.7]), np.zeros(3))
    assert s[0] < s[1] < s[2]
    assert c[1] > c[0] and c[1] > c[2]


def test_compression_progress_rewards_learnable_structure():
    a = MarkovAgent(0, 1, mode="cp")
    _play(a, 0, 3)
    a.begin_turn()
    dl = np.array([MOTIF[0][0], 1.9])
    dr = np.array([MOTIF[0][1], -2.0])
    cp = a.curiosity(dl, dr)
    # continuing the half-learned figure compresses own history better than noise
    assert cp[0] > cp[1]
    # and evaluating candidates must not have changed the model or left zero-count keys
    n_before = a.self_model.n
    keys_before = [ {k: len(v[0]) for k, v in tbl.items()} for tbl in a.self_model.tables ]
    a.curiosity(dl, dr)
    assert a.self_model.n == n_before
    assert [ {k: len(v[0]) for k, v in tbl.items()} for tbl in a.self_model.tables ] == keys_before


def test_drone_becomes_boring_and_unseen_stays_bounded():
    """Repeating (0, 0) must saturate near 0 bits rather than stalling near S*,
    neighbor jitter must not sit on S*, and unseen leaps must stay bounded."""
    a = MarkovAgent(0, 1, s_star=2.2, sigma_s=1.2)
    for _ in range(300):
        a.observe(0, 0.0, 0.0)
    a.begin_turn()
    s_same = float(a.surprisal(0.0, 0.0))
    s_jitter = float(a.surprisal(30.0 / 1200.0, 0.0))
    s_leap = float(a.surprisal(700.0 / 1200.0, 0.0))
    assert s_same < 0.2
    assert s_jitter > 5.0
    assert 6.0 < s_leap < 20.0


def test_asymmetric_boredom_weight_breaks_stasis_tie():
    """With boredom_weight > 1, 0-bit repetition is penalised strictly deeper than novel leaps."""
    w_low = float(wundt(0.0, 3.0, 1.2, clip_sigmas=1.5, boredom_weight=1.6))
    w_high = float(wundt(10.0, 3.0, 1.2, clip_sigmas=1.5, boredom_weight=1.6))
    assert w_low < w_high - 1.0

    a = MarkovAgent(0, 1, s_star=3.0, sigma_s=1.2, mode="wundt", boredom_weight=1.6)
    for _ in range(150):
        a.observe(0, 0.0, 0.0)
    a.begin_turn()
    c = a.curiosity(np.array([0.0, 7 / 12]), np.array([0.0, 0.0]))
    assert c[1] > c[0] + 0.8
