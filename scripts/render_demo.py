"""Run a named preset (or all), write WAV + diagnostic plots + metrics JSON.

    uv run python scripts/render_demo.py melodic --duration 60
    uv run python scripts/render_demo.py all
    uv run python scripts/render_demo.py --dissonance-curves
    uv run python scripts/render_demo.py balanced --set lambda_c=4 alpha=1.08
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from emergent_music.acoustics.midi import fold_pulse_to_bpm, write_midi
from emergent_music.acoustics.roughness import dissonance_curve, local_minima
from emergent_music.acoustics.synth import render_events, write_wav
from emergent_music.metrics.emergence import (
    interval_histogram, pitch_class_density, summarize, windowed,
)
from emergent_music.presets import PRESETS
from emergent_music.simulation.engine import SimConfig, Simulation


def plot_dissonance_curves(out: Path) -> Path:
    cents = np.arange(0.0, 1400.0, 0.5)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for alpha, label, color in [(1.0, "harmonic  α = 1.0", "#2a78d6"),
                                (float(np.log2(2.1)), "stretched  α = log₂ 2.1", "#eb6c2a")]:
        cur = dissonance_curve(cents, alpha=alpha)
        ax.plot(cents, cur, color=color, lw=2, label=label)
        for m in local_minima(cents, cur, min_depth=0.01):
            ax.annotate(f"{m:.0f}", (m, np.interp(m, cents, cur)), xytext=(0, -12),
                        textcoords="offset points", ha="center", fontsize=8, color=color)
    ax.set(xlabel="interval (cents)", ylabel="sensory roughness",
           title="Sethares dissonance curve, 8 partials at f₀·kᵅ (minima labelled)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = out / "dissonance_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_run(r, summary: dict, title: str, path: Path) -> None:
    cmap = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.5, 1])
    ax = fig.add_subplot(gs[0, :])
    for i in range(r.config.n_agents):
        m = r.agent == i
        ax.scatter(r.t[m], r.l[m] * 1200, s=10 + 40 * r.a[m], color=cmap(i), alpha=0.75,
                   linewidths=0, label=f"agent {i}")
    ax.set(xlabel="time (s)", ylabel="pitch (cents above 65.4 Hz)", title=title)
    ax.legend(frameon=False, ncols=r.config.n_agents, loc="upper right", fontsize=8)

    burn = r.config.duration / 3
    late = r.t >= burn
    alpha = r.config.alpha
    period = 1200.0 * alpha
    ax = fig.add_subplot(gs[1, 0], projection="polar")
    dens = pitch_class_density(r.l[late], alpha=alpha)
    theta = np.linspace(0, 2 * np.pi, len(dens), endpoint=False)
    ax.fill(theta, dens, color="#2a78d6", alpha=0.6)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.linspace(0, 2 * np.pi, 12, endpoint=False))
    ax.set_xticklabels([f"{int(round(k * period / 12))}" for k in range(12)], fontsize=7)
    ax.set_yticks([])
    fold_lbl = "octave" if abs(alpha - 1.0) < 1e-6 else f"2^{alpha:.2f} pseudo-octave"
    ax.set_title(f"{fold_lbl}-folded pitch density\nH = {summary.get('h_pitch', float('nan')):.2f} bits", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    c, h = interval_histogram(r.t[late], r.l[late], agent=r.agent[late], max_gap=0.5)
    ax.bar(c, h, width=10, color="#444")
    for ratio in (1.0, 1.5, 4 / 3, 2.0):
        ax.axvline(period * np.log2(ratio), color="#eb6c2a", lw=0.8, ls=":")
    ax.set(xlim=(0, 2400), xlabel="vertical interval (cents)", ylabel="count",
           title="cross-voice intervals (dotted: timbre's minima)")
    ax.title.set_fontsize(9)

    ax = fig.add_subplot(gs[1, 2])
    w = windowed(r.t, r.l, r.agent, alpha=alpha)
    ax.plot(w["t"], w["h_pitch"], color="#2a78d6", lw=2)
    ax.set(xlabel="time (s)", ylabel="H_pitch (bits, 10 s window)", title="scale crystallisation over time")
    ax.title.set_fontsize(9)
    for a in fig.axes:
        if a.name != "polar":
            a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def render(name: str, overrides: dict, out: Path, duration: float, seed: int, n_agents: int) -> dict:
    params = {**PRESETS[name], **overrides, "duration": duration, "seed": seed, "n_agents": n_agents}
    cfg = SimConfig(**params)
    r = Simulation(cfg).run()
    summary = summarize(r.t, r.l, r.agent, skip=duration / 3, alpha=cfg.alpha)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    pcm = render_events(r.t, r.l, r.d, r.a, r.agent, n_agents=cfg.n_agents,
                        alpha=cfg.alpha, K=cfg.K, rho=cfg.rho)
    write_wav(d / f"{name}.wav", pcm)
    bpm = fold_pulse_to_bpm(summary.get("pulse_T0")) or 120.0
    write_midi(
        d / f"{name}.mid", r.t, r.l, r.d, r.a, r.agent,
        surprisal=r.surprisal, alpha=cfg.alpha, bpm=bpm,
    )
    plot_run(r, summary, f"{name}  " + "  ".join(f"{k}={v}" for k, v in {**PRESETS[name], **overrides}.items()),
             d / f"{name}.png")
    np.savez(d / "events.npz", t=r.t, l=r.l, d=r.d, a=r.a, agent=r.agent)
    (d / "summary.json").write_text(json.dumps({"config": cfg.to_dict(), "metrics": summary}, indent=2))
    return summary


def _parse_set(items):
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preset", nargs="?", default="balanced", choices=[*PRESETS, "all"])
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("out/demo"))
    ap.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override any SimConfig field")
    ap.add_argument("--dissonance-curves", action="store_true", help="only plot the Sethares curves")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dissonance_curves:
        print(plot_dissonance_curves(args.out))
        return
    for name in (PRESETS if args.preset == "all" else [args.preset]):
        s = render(name, _parse_set(args.set), args.out, args.duration, args.seed, args.agents)
        print(f"{name:10s} n={s['n_events']:4d}  H_pitch={s['h_pitch']:.2f}  lock={s['interval_lock']:.2f}  "
              f"F={s['strat_F']:.1f}  adoption={s['motif_adoption']:.2f}  step={s['step_cents']:.0f}c  "
              f"-> {args.out / name}")


if __name__ == "__main__":
    main()
