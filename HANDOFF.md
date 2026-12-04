# Handoff Specification: De Novo Multi-Agent Musical Emergence

> [!IMPORTANT]
> **Epistemic Ground Rule (Zero Musical Priors):** Never hardcode 12-tone equal temperament (12-TET), Western scales, 4/4 meter, MIDI grid quantization, or pre-trained LLM note generators into the agents. Every musical structure—scales, consonance, register stratification, syncopated grooves, and call-and-response motifs—must emerge strictly from local agent optimization over **psychoacoustic physics**, **acoustic niche partitioning**, and **predictive surprisal**.

---

## 1. Project Overview & Research Goal

This project investigates **the musical and structural consequences of multi-agent emergence**. A small ensemble of $N$ autonomous micro-agents ($N \in [2, 8]$) interacts in a shared acoustic environment by emitting unquantized note events. Each agent begins *tabula rasa* and selects actions to balance three competing local pressures:

1. **Vertical Pressure (Psychoacoustic Consonance):** Minimizing sensory roughness across physical overtone partials (Plomp–Levelt / Sethares model).
2. **Ecological Pressure (Acoustic Niche Partitioning):** Avoiding spectral (critical-band) and temporal masking so each agent remains perceptually distinct in the mix ($I(X_i ; \text{Mix})$).
3. **Horizontal Pressure (Predictive Coding / Curiosity):** Maintaining an online relational sequence model over pitch intervals and rhythmic ratios, seeking patterns with moderate, learnable surprisal (neither static drones nor white noise).

### Core Scientific Hypotheses to Test
* **H1 (Criticality of Groove & Counterpoint):** Sweeping coupling weights $(\lambda_c, \lambda_n, \lambda_s)$ produces sharp **phase transitions** separating four distinct musical regimes: *Unison/Octave Drone*, *Interlocking Hocket/Groove*, *Imitative Motif Polyphony*, and *Uncorrelated Cacophony*.
* **H2 (Physical Grounding / "Alien Music" Counterfactual):** Stretching the virtual instrument's overtone series ($f_k = f_0 \cdot k^\alpha$) from harmonic strings ($\alpha = 1.0$) to inharmonic bells ($\alpha \neq 1.0$) causes the ensemble to spontaneously abandon Western/Just intervals ($2:1, 3:2, 5:4$) and crystallize onto non-Western microtonal scales predicted by Sethares' dissonance minima.
* **H3 (Relational vs. Neural Memory):** Stage 1 variable-order Markov predictors suffice for local motifs and polyrhythmic grooves, whereas Stage 2 online neural micro-agents unlock longer-range harmonic return and hierarchical phrase closure.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Loop["Event-Driven Multi-Agent Loop"]
        PQ["Priority Queue (Next Agent Action Time)"] --> Agent["Active Agent i"]
        Agent --> Cand["Candidate Event Sampler (dt, f0, dur, amp)"]
        Cand --> Util["Utility Evaluator U_i(e | H_t)"]
        Util --> Emit["Selected Note Event e"]
        Emit --> Env["Shared Acoustic & Event History H_t"]
        Env --> Pred["All Agents Update Relational Predictors M_j"]
        Pred --> PQ
    end

    subgraph Terms["Local Utility Components"]
        C1["Psychoacoustic Roughness D_rough"] --> Util
        C2["Spectral/Temporal Niche N_niche"] --> Util
        C3["Wundt Surprisal / Compression Progress C_curiosity"] --> Util
    end

    Env --> Synth["Additive Overtone Synth (WAV / Real-Time Audio)"]
    Env --> Metrics["Emergence Analyzer (Entropy, Transfer Entropy, Phase)"]
    Synth --> Lab["Interactive Browser Lab / Phase Sweep CLI"]
    Metrics --> Lab
```

---

## 3. Mathematical Specification (Stage 1 Baseline)

### 3.1 Continuous Event Space & Overtone Synthesis
An event emitted by agent $i \in \{1, \dots, N\}$ is a tuple:
$$e = (t_{\text{onset}}, \ell, d, a, i)$$
where:
* $t_{\text{onset}} = t_{\text{prev}, i} + \Delta t$, with inter-onset interval $\Delta t \in [0.08\text{ s}, 2.0\text{ s}]$.
* $\ell = \log_2(f_0 / f_{\text{ref}}) \in [0.0, 4.0]$ is continuous log-frequency in octaves above $f_{\text{ref}} = 65.406\text{ Hz}$ ($\text{C2}$ to $\text{C6}$).
  * *Optional Ablation Parameter:* Grid inverse-temperature $\beta_{\text{pitch}}, \beta_{\text{time}} \ge 0$. Default is **$\beta = 0$ (strictly unquantized)**.
* $d \in [0.1\text{ s}, 1.5\text{ s}]$ is envelope decay time constant; $a \in [0.2, 1.0]$ is amplitude.

Each note generates $K = 8$ partials governed by inharmonicity stretch parameter $\alpha > 0$ (default $\alpha = 1.0$) and spectral rolloff $\rho = 0.75$:
$$f_k(f_0) = f_0 \cdot k^\alpha, \qquad A_k(t) = a \cdot \rho^{k-1} \cdot \exp\!\left(-\frac{t - t_{\text{onset}}}{d / k^{0.5}}\right) \cdot \mathbb{I}[t \ge t_{\text{onset}}]$$

### 3.2 Term 1: Plomp–Levelt / Sethares Sensory Roughness ($\mathcal{D}_{\text{rough}}$)
For any pair of active partials $(f_p, a_p)$ and $(f_q, a_q)$ with $f_{\min} = \min(f_p, f_q)$ and $\Delta f = |f_p - f_q|$:
$$s = \frac{0.24}{0.0207 \, f_{\min} + 18.96}$$
$$r(f_p, a_p, f_q, a_q) = \min(a_p, a_q) \left[ \exp(-3.51 \, s \, \Delta f) - \exp(-5.75 \, s \, \Delta f) \right]$$

When agent $i$ evaluates candidate event $e$ at time $t_{\text{onset}}$, evaluate time-averaged roughness over $M = 4$ quadrature points across $[t_{\text{onset}}, t_{\text{onset}} + d]$ against all currently sounding notes $\mathcal{A}_t$ from agents $j \neq i$ (plus residual self-decay):
$$\mathcal{D}_{\text{rough}}(e, \mathcal{A}_t) = \frac{1}{M} \sum_{m=1}^M \sum_{e' \in \mathcal{A}_{t_m}} \sum_{k=1}^K \sum_{k'=1}^K r\!\left(f_k(e), A_k(t_m), f_{k'}(e'), A_{k'}(t_m)\right)$$

### 3.3 Term 2: Acoustic Niche Partitioning ($\mathcal{N}_{\text{niche}}$)
Prevents collapse into unison masking and encourages register separation + interlocking rhythms (hockets). Define Equivalent Rectangular Bandwidth $\text{ERB}(f) = 24.7 \left(4.37 \frac{f}{1000} + 1\right)$.

 Over a recent window $\mathcal{W}_t$ (e.g., last $4.0\text{ s}$ of events from agents $j \neq i$):
1. **Spectral Crowding Penalty:**
   $$C_{\text{spec}}(e, \mathcal{W}_t) = \sum_{e_j \in \mathcal{W}_t} \exp\!\left(-\frac{t_{\text{onset}} - t_j}{\tau_{\text{mem}}}\right) \exp\!\left(-\frac{1}{2}\left(\frac{|f_0 - f_{0,j}|}{\sigma_{\text{erb}} \cdot \text{ERB}(\bar{f})}\right)^2\right)$$
   with $\tau_{\text{mem}} = 1.5\text{ s}$ and $\sigma_{\text{erb}} = 1.5$.
2. **Simultaneous Onset Masking Penalty (Hocket Pressure):**
   $$C_{\text{sync}}(e, \mathcal{W}_t) = \sum_{e_j \in \mathcal{W}_t} \exp\!\left(-\frac{1}{2}\left(\frac{t_{\text{onset}} - t_j}{\sigma_t}\right)^2\right), \quad \sigma_t = 0.035\text{ s}$$
3. **Boundary Centering Regularizer:** Gentle quadratic penalty $C_{\text{bound}}(\ell) = 0.05 (\ell - 2.0)^2$ keeping voices inside audible range $[0, 4]$ rather than repelling to infinity.

$$\mathcal{N}_{\text{niche}}(e, \mathcal{W}_t) = -\left( C_{\text{spec}}(e, \mathcal{W}_t) + \eta_{\text{sync}} C_{\text{sync}}(e, \mathcal{W}_t) + C_{\text{bound}}(\ell) \right)$$

> [!TIP]
> Tuning $\eta_{\text{sync}} \in [-0.5, +1.0]$ acts as a clean musical control knob: positive values produce interlocking West African / minimalist **hockets**; slightly negative values favor tight **chordal stabs** while $C_{\text{spec}}$ still forces distinct chord voicings rather than unison!

### 3.4 Term 3: Relational Motif Memory & Curiosity ($\mathcal{C}_{\text{curiosity}}$)
To recognize and transpose motifs across registers and tempos without hardcoding 12-TET:
* Convert sequential events into **relational tokens** $z_n = (\Delta \hat{\ell}_n, \Delta \hat{r}_n)$:
  * **Pitch interval bin** $\Delta \hat{\ell}_n$: Quantize $\Delta \ell = \ell_n - \ell_{n-1} \in [-2, +2]$ at **24 bins/octave** ($50\text{ cents}$ resolution—fine enough to stay neutral between 12-TET, quarter-tones, and Just Intonation, coarse enough for rapid Markov convergence) or use Gaussian kernel smoothing across neighboring bins.
  * **Rhythmic ratio bin** $\Delta \hat{r}_n$: Quantize $\log_2(\Delta t_n / \Delta t_{n-1}) \in [-2.5, +2.5]$ into $15$ bins centered around $0$ (capturing $1:1, 2:1, 1:2, 3:2, 2:3, 4:3, 3:4$).
* Maintain **two** online Variable-Order Markov Models (Dirichlet-smoothed backoff up to context length $L = 4$) per agent:
  1. $p^{\text{self}}_i(z \mid z_{t-L:t}^{\text{self}})$ — tracks self-consistency / ostinato groove.
  2. $p^{\text{ens}}_i(z \mid z_{t-L:t}^{\text{ens}})$ — tracks global ensemble motifs (enabling call-and-response imitation across agents!).
* Combine into mixture $\hat{p}_i(z) = \mu \, p^{\text{self}}_i(z) + (1 - \mu) \, p^{\text{ens}}_i(z)$ with surprisal $S_i(e) = -\log_2 \hat{p}_i(z(e))$.
* **Hedonic Wundt Reward (Inverted-U around target surprisal $S^*$):**
  $$\mathcal{C}_{\text{curiosity}}(e, \mathcal{M}_i) = -\frac{(S_i(e) - S^*)^2}{2 \sigma_S^2}$$
  Default $S^* = 2.2\text{ bits}$, $\sigma_S = 1.2\text{ bits}$. (Also support switching to explicit **Compression Progress**: $\Delta_{\text{CP}}(e) = \log_2 \hat{p}_{i, t+1}(z_{\text{recent}}) - \log_2 \hat{p}_{i, t}(z_{\text{recent}})$.)

### 3.5 Action Selection Policy
At agent $i$'s action turn:
1. Sample $M_{\text{cand}} = 64$ candidate events using a mixture of:
   * Local Gaussian perturbations around agent $i$'s recent $(\ell, \Delta t)$,
   * Relational motif continuations sampled from $\hat{p}_i$ applied to current pitch/IOI,
   * Broad exploratory uniform proposals ($15\%$) to prevent premature lock-in.
2. Score candidates via total utility:
   $$U_i(e \mid \mathcal{H}_t) = -\lambda_c \, \mathcal{D}_{\text{rough}}(e, \mathcal{A}_t) + \lambda_n \, \mathcal{N}_{\text{niche}}(e, \mathcal{W}_t) + \lambda_s \, \mathcal{C}_{\text{curiosity}}(e, \mathcal{M}_i)$$
3. Sample action from Boltzmann softmax $\pi_i(e) \propto \exp(U_i(e) / T_{\text{choice}})$.

---

## 4. Quantitative Emergence Metrics

Every simulation run must compute time-series and summary metrics so emergence is proven quantitatively, not just judged by ear:

1. **Scale Crystallization ($H_{\text{pitch}}$):** Compute a Kernel Density Estimate (bandwidth $\sigma = 15\text{ cents}$) over octave-folded pitches $\ell \bmod 1.0 \in [0, 1)$ in sliding windows. Report Shannon entropy $H_{\text{pitch}}$ (in bits) and top-$k$ emergent scale degrees (in cents).
2. **Groove & Meter Crystallization ($H_{\text{ioi}}, R_{\text{sync}}$):** Entropy of $\log_2(\Delta t_n / \Delta t_{n-1})$ distribution + circular phase coherence $R_m = \left|\frac{1}{|\mathcal{E}|}\sum_{e \in \mathcal{E}} \exp(2\pi i m \, t_{\text{onset}} / T_0)\right|$ maximized over candidate pulse period $T_0$.
3. **Causal Leader–Follower Hierarchy (Transfer Entropy $\mathcal{T}_{i \to j}$):** Estimate pairwise symbolic Transfer Entropy over relational tokens between every pair of agents $(i, j)$ to detect spontaneous soloist/accompanist or call-and-response asymmetry.
4. **Cross-Agent Motif Adoption Rate:** Fraction of 3-interval contours $(\Delta \hat{\ell}_1, \Delta \hat{\ell}_2, \Delta \hat{\ell}_3)$ introduced by agent $i$ that are echoed by agent $j \neq i$ within $\Delta T = 8\text{ s}$.
5. **Voice Stratification Index:** Ratio of between-agent pitch variance to within-agent pitch variance (ANOVA $F$-statistic across agents).

---

## 5. Stage 2 Extension: Online Neural Micro-Agents

Once Stage 1 is verified and mapped, implement a drop-in neural module (`agents/neural_agent.py`) keeping the **exact same acoustic environment and metrics**:
* Replace the tabular backoff predictor with a tiny causal Transformer or GRU ($d_{\text{model}} = 64$, $2$ layers) taking continuous $(\Delta \ell, \log_2(\Delta t / \Delta t_{\text{prev}}), d, a, \text{one\_hot}(j == i))$ embeddings.
* Train **strictly online within each episode** (fast-weight / test-time SGD steps on a replay ring buffer of the current session's events—initialized randomly at $t = 0$ so zero pre-trained priors remain intact).
* Add representation probes extracting the 2D PCA / UMAP geometry of hidden states over an episode to visualize whether emergent circular/helical pitch topologies form online.

---

## 6. Target Repository Structure & Tech Stack

* **Language & Environment:** Python 3.11+ managed with `uv` (or standard `venv` + `pyproject.toml`), optimized for macOS (Apple Silicon CPU + `torch` MPS for Stage 2).
* **Core Dependencies:** `numpy`, `scipy`, `numba` (JIT-compile the Plomp–Levelt inner loop so 60s of music simulates in $<0.3\text{ s}$), `soundfile` (WAV export), `fastapi` + `uvicorn` + WebSockets (interactive browser lab), `matplotlib` / `seaborn` (phase diagram plots), `pytest`, `torch` (Stage 2).

```text
emergent-music/
├── HANDOFF.md
├── pyproject.toml
├── src/
│   └── emergent_music/
│       ├── acoustics/
│       │   ├── roughness.py       # JIT-compiled Plomp-Levelt / Sethares roughness & dissonance curves
│       │   ├── niche.py           # ERB spectral masking & temporal hocket functions
│       │   └── synth.py           # Polyphonic additive overtone synthesizer -> float32 PCM / WAV / MIDI
│       ├── agents/
│       │   ├── base.py            # Agent protocol & relational tokenizer
│       │   ├── markov_agent.py    # Stage 1: Dirichlet backoff context tree + Wundt/CP curiosity
│       │   └── neural_agent.py    # Stage 2: Online fast-weight GRU/Transformer micro-agent
│       ├── simulation/
│       │   ├── engine.py          # Priority-queue event loop & state history manager
│       │   └── sweep.py           # Parallel parameter-grid runner for phase diagrams
│       ├── metrics/
│       │   └── emergence.py       # Pitch KDE entropy, IOI entropy, Transfer Entropy, ANOVA stratification
│       └── lab/
│           ├── server.py          # FastAPI + WebSocket streaming state & live parameter hot-swapping
│           └── static/            # Single-page Canvas + WebAudio UI (pitch helix, rhythm radar, sliders)
├── scripts/
│   ├── render_demo.py             # CLI to run named presets & write WAV + diagnostic plots
│   └── run_phase_diagram.py       # Sweep (lambda_c, lambda_n, lambda_s) and alpha inharmonicity
└── tests/
    ├── test_roughness.py          # Verifies 2:1, 3:2, 5:4 minima for alpha=1.0 & shifted minima for alpha!=1.0
    ├── test_markov_curiosity.py   # Verifies relational transposition invariance & Wundt peak
    └── test_phase_regimes.py      # Verifies boundary regimes (unison vs. niche stratification vs. noise)
```

---

## 7. Phased Implementation Milestones

### Milestone 1: Psychoacoustic Physics & Fast Synth Core
1. Implement `roughness.py` and plot the 1D Sethares dissonance curve across $[0, 1400]\text{ cents}$ for both $\alpha = 1.0$ (harmonic) and $\alpha = \log_2(2.1)$ (stretched).
2. Implement `synth.py` generating crisp, anti-aliased plucked/percussive additive overtone audio (`.wav` export + stereo panning per agent for clear perceptual separation).
3. Pass `tests/test_roughness.py` confirming local dissonance minima match theoretical Just Intonation ratios ($1200, 702, 498, 386\text{ cents}$ within $\pm 5\text{ cents}$) at $\alpha = 1.0$, and shift predictably when $\alpha \neq 1.0$.

### Milestone 2: Stage 1 Tabula Rasa Agents & Simulation Engine
1. Implement `markov_agent.py`, `niche.py`, and `engine.py`.
2. Benchmark speed: a $60\text{ s}$ musical episode with $N = 4$ agents and $M_{\text{cand}} = 64$ should execute in $< 1.0\text{ s}$ on a laptop CPU.
3. Implement `metrics/emergence.py` and verify `tests/test_phase_regimes.py`:
   * Pure consonance $(\lambda_c = 5, \lambda_n = 0, \lambda_s = 0) \implies$ collapses to low-entropy octave/fifth lock.
   * Pure high-target surprisal $(\lambda_c = 0, \lambda_n = 0, \lambda_s = 5, S^* = 6) \implies$ stays near uniform entropy.
   * Balanced ecological + curiosity regime $\implies$ statistically significant voice register stratification ($F > 4.0$), lowered $H_{\text{pitch}}$, and non-zero cross-agent motif adoption.

### Milestone 3: Interactive Audio & Emergence Lab
1. Build `lab/server.py` + `lab/static/index.html` using **WebAudio API** (synthesizing agent events live in the browser with zero audio buffer lag) paired with real-time Canvas visualizations:
   * **Octave-Folded Pitch Circle (Shepard Circle):** Watch agents' pitch density condense into geometric polygons (triads, pentatonics, or alien microtonal stars).
   * **Phase / Groove Ring:** Visualize rhythmic phase-locking and hocket interleaving.
   * **Live Sliders:** $\lambda_c, \lambda_n, \lambda_s, S^*, \eta_{\text{sync}}, \alpha_{\text{inharmonicity}}$ (including a 1-click toggle between *Harmonic Strings $\alpha=1.0$* and *Inharmonic Bell $\alpha=1.08$* while the ensemble is playing).

### Milestone 4: Phase Diagrams & Stage 2 Neural Agents
1. Run `scripts/run_phase_diagram.py` across $(\lambda_c \times \lambda_n \times \lambda_s)$ and $\alpha \in \{1.0, 1.05, 1.10\}$, outputting publication-grade heatmaps and companion `.wav` audio specimens for each phase.
2. Implement `neural_agent.py` (online fast-weight GRU/Transformer) and produce a side-by-side comparison table + audio comparison against Stage 1 Markov agents on long-horizon structure ($180\text{ s}$ episodes).

---

> [!WARNING]
> **Common Implementation Pitfalls to Avoid**
> * **Silent Collapse:** If agents can choose amplitude $a = 0$ or $\Delta t \to \infty$ freely without curiosity incentive, they will go silent to achieve zero roughness and zero masking. Keep $a \in [0.25, 1.0]$ bounded and evaluate $\Delta t \in [0.08\text{ s}, 2.0\text{ s}]$.
> * **Metric Scale Imbalance:** Normalize $\mathcal{D}_{\text{rough}}$, $\mathcal{N}_{\text{niche}}$, and $\mathcal{C}_{\text{curiosity}}$ (e.g., via running exponential moving standard deviation or calibrated unit scales) *before* multiplying by $(\lambda_c, \lambda_n, \lambda_s)$, otherwise one term will silently dominate by $100\times$ as agent count $N$ changes.
> * **Discretizing Pitch Before Roughness:** Always evaluate `roughness.py` and `niche.py` on **exact continuous frequencies** $f_0$; discretization belongs *only* inside the Markov relational interval bins $\Delta \hat{\ell}$.
