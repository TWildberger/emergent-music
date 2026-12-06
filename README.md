# Emergent Music — Zero-Prior Multi-Agent Psychoacoustic Lab

[![Live Interactive WebAudio Lab](https://img.shields.io/badge/Live_Lab-WebAudio_Simulator-1d4ed8)](https://twildberger.github.io/emergent-music/)
[![Research Site](https://img.shields.io/badge/Research-twildberger.ai-0f766e)](https://twildberger.ai/publications/)

A continuous-pitch, continuous-time multi-agent simulation testing whether discrete musical scales, vocal register stratification, consonant harmonies, and interlocking polyrhythmic grooves emerge **tabula rasa**—without hardcoded 12-TET lattices, BPM beat grids, or corpus-pretrained weights.

- **Live Browser Simulator & 41-Point Phase Simplex Explorer:** **[https://twildberger.github.io/emergent-music/](https://twildberger.github.io/emergent-music/)**
- **Research Briefs & Preprints:** **[https://twildberger.ai/publications/](https://twildberger.ai/publications/)**

---

## Overview

Autonomous micro-agents share an unquantized acoustic medium (`t_onset ∈ ℝ₊`, `log₂(f₀ / f_ref) ∈ [0, 4]`) and select actions solely to balance three local pressures:

1. **Vertical Consonance (`λ_c`):** 8-partial Plomp–Levelt / Sethares sensory roughness across physical overtones $f_k = f_0 \cdot k^\alpha$.
2. **Ecological Niche & Pulse (`λ_n`):** Glasberg–Moore ERB spectral unmasking, onset-masking hocket control ($\eta_{\text{sync}}$), and continuous neural oscillator-bank pulse resonance.
3. **Horizontal Curiosity (`λ_s`):** Transposition-invariant Berlyne Wundt hedonic curiosity over relational pitch steps and log-IOI ratios (comparing variable-order Dirichlet Markov trees against strictly online fast-weight 2-layer GRUs).

### Key Empirical Findings
- **Five Emergent Phases:** Mapping 41 coupling coordinates (`184.5 min` simulated polyphony) via active boundary bisection reveals sharp transitions separating *consonant drone*, *interlocking hocket*, *imitative polyphony*, *frozen stratification*, and *uncorrelated cacophony* around a critical triple point.
- **Inharmonic Stretched-Bell Counterfactual (`α = 1.00 → 1.08`):** Stretching virtual overtones from harmonic strings ($\alpha = 1.00$) to Javanese-like metallophones ($\alpha = 1.08$) across 10 seeds causes ensembles to spontaneously abandon Western Just ratios (`3.3%` non-unison lock) and crystallize onto stretched $(p/q)^\alpha$ dissonance wells (`68.3%` dyad lock, IQR `[52.2%, 92.8%]`).

---

## Local Python Setup & Tests

```bash
uv sync
uv run pytest
```

### Run CLI Sweeps & Local Interactive Server

```bash
# Render demo audio & metrics
uv run python scripts/render_demo.py

# Run phase-diagram & α-stretch sweeps
uv run python scripts/run_phase_diagram.py

# Launch local Python + WebAudio lab server
uv run emergent-lab
```

## Repository Layout

- `docs/` — Zero-backend HTML5 + WebAudio interactive simulator & 41-point phase simplex explorer (served on GitHub Pages).
- `src/emergent_music/acoustics/` — Plomp–Levelt/Sethares quadrature roughness, ERB niche partitioning, and additive overtone synthesis.
- `src/emergent_music/agents/` — Relational tokenizer, variable-order Dirichlet Markov agent, and online fast-weight 2-layer GRU agent.
- `src/emergent_music/simulation/` — Continuous min-heap priority-queue acoustic engine and multi-seed parameter sweeps.
- `src/emergent_music/metrics/` — Surrogate-corrected emergence order parameters (`H_pitch`, `lock_α`, pulse excess `R - R_null`, transfer entropy, motif adoption).
- `tests/` — Unit and statistical invariant test suite.
