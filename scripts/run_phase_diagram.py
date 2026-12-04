"""Milestone 4: Phase diagram sweeps, physical counterfactuals, and Stage 1 vs Stage 2.

Examples:
    uv run python scripts/run_phase_diagram.py --quick
    uv run python scripts/run_phase_diagram.py --duration 60 --seeds 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from emergent_music.acoustics.synth import render_events, write_wav
from emergent_music.metrics.emergence import summarize
from emergent_music.simulation.engine import SimConfig, Simulation
from emergent_music.simulation.sweep import aggregate, grid, run_grid


def plot_coupling_phase_diagram(
    rows: list[dict], lambdas_c: list[float], lambdas_n: list[float], out: Path
) -> Path:
    metrics = [
        ("h_pitch", "Scale Entropy H_pitch (bits)", "viridis_r"),
        ("lock_alpha", "Cross-Voice Consonance Lock", "magma"),
        ("strat_F", "Log10(1 + Voice Stratification F)", "plasma"),
        ("motif_adoption", "Cross-Voice Motif Adoption", "cividis"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (m_key, title, cmap) in zip(axes.ravel(), metrics):
        agg = aggregate(rows, ["lambda_c", "lambda_n"], m_key)
        Z = np.zeros((len(lambdas_n), len(lambdas_c)))
        for r_idx, ln in enumerate(lambdas_n):
            for c_idx, lc in enumerate(lambdas_c):
                val = agg.get((lc, ln), float("nan"))
                Z[r_idx, c_idx] = np.log10(1.0 + max(0.0, val)) if m_key == "strat_F" else val
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(lambdas_c)), [f"{x:g}" for x in lambdas_c])
        ax.set_yticks(range(len(lambdas_n)), [f"{y:g}" for y in lambdas_n])
        ax.set_xlabel("Consonance weight λc")
        ax.set_ylabel("Niche weight λn")
        ax.set_title(title, fontsize=10)
        for r_idx in range(len(lambdas_n)):
            for c_idx in range(len(lambdas_c)):
                if np.isfinite(Z[r_idx, c_idx]):
                    ax.text(
                        c_idx, r_idx, f"{Z[r_idx, c_idx]:.2f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if Z[r_idx, c_idx] < np.nanmedian(Z) else "black",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Multi-Agent Musical Phase Diagram (λs = 1.5 fixed)", fontsize=12)
    fig.tight_layout()
    path = out / "phase_diagram_coupling.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_alpha_counterfactual(rows: list[dict], alphas: list[float], out: Path) -> Path:
    lock_self = aggregate(rows, ["alpha"], "lock_alpha")
    lock_harm = aggregate(rows, ["alpha"], "lock_harmonic")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(
        alphas, [lock_self[(a,)] for a in alphas],
        "o-", lw=2.2, color="#eb6c2a", label="Lock to timbre's own (p/q)^α minima",
    )
    ax.plot(
        alphas, [lock_harm[(a,)] for a in alphas],
        "s--", lw=1.8, color="#2a78d6", label="Lock to harmonic (α = 1.0) Just minima",
    )
    ax.axhline(4 * 50.0 / 1200.0, color="#888", ls=":", lw=1.0, label="Uniform chance baseline")
    ax.set(
        xlabel="Overtone stretch exponent α  (f_k = f₀ · k^α)",
        ylabel="Cross-voice interval lock fraction",
        title="H2 Physical Grounding Counterfactual: Harmonic vs Stretched Timbres",
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = out / "alpha_counterfactual.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def compare_markov_vs_neural(duration: float, seeds: range, out: Path) -> dict:
    specimens = out / "specimens"
    specimens.mkdir(parents=True, exist_ok=True)
    comparison = {}
    pca_fig, pca_ax = plt.subplots(figsize=(6.5, 5.0))
    drew_pca = False

    for kind in ("markov", "neural"):
        per_seed = []
        for s in seeds:
            cfg = SimConfig(
                agent_kind=kind, duration=duration, seed=s,
                lambda_c=2.0, lambda_n=1.5, lambda_s=2.0, s_star=3.0,
            )
            sim = Simulation(cfg)
            r = sim.run()
            m = summarize(r.t, r.l, r.agent, skip=duration / 3, alpha=cfg.alpha)
            m.pop("scale", None)
            per_seed.append(m)
            if s == seeds[0]:
                pcm = render_events(r.t, r.l, r.d, r.a, r.agent, n_agents=cfg.n_agents, alpha=cfg.alpha)
                write_wav(specimens / f"stage_{kind}.wav", pcm)
                if kind == "neural":
                    probe = sim.agents[0].representation_pca(2)
                    coords = probe["coords"]
                    if len(coords) > 4:
                        sc = pca_ax.scatter(
                            coords[:, 0], coords[:, 1], c=probe["dl"] * 1200.0,
                            cmap="coolwarm", s=22, alpha=0.8,
                        )
                        pca_fig.colorbar(sc, ax=pca_ax, label="Pitch interval Δl (cents)")
                        evr = probe["explained_variance_ratio"]
                        pca_ax.set(
                            xlabel=f"PC1 ({100 * evr[0]:.1f}% var)",
                            ylabel=f"PC2 ({100 * evr[1]:.1f}% var)",
                            title="Stage 2 Online GRU Hidden-State Geometry (Agent 0)",
                        )
                        pca_ax.spines[["top", "right"]].set_visible(False)
                        drew_pca = True

        comparison[kind] = {
            k: float(np.nanmedian([row[k] for row in per_seed]))
            for k in per_seed[0]
            if isinstance(per_seed[0][k], (int, float))
        }

    if drew_pca:
        pca_fig.tight_layout()
        pca_fig.savefig(out / "neural_hidden_pca.png", dpi=150)
    plt.close(pca_fig)
    (out / "markov_vs_neural.json").write_text(json.dumps(comparison, indent=2))
    return comparison


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("out/phase_diagrams"))
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=0, help="first seed; lets repeated runs sample new seeds")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="fast laptop smoke sweep (~20s episodes, 2 seeds)")
    args = ap.parse_args()

    if args.quick:
        duration = 24.0
        seeds = range(args.seed_offset, args.seed_offset + 2)
        lambdas_c = [0.0, 1.5, 4.0]
        lambdas_n = [0.0, 1.5, 4.0]
        alphas = [1.0, 1.05, 1.10]
    else:
        duration = args.duration
        seeds = range(args.seed_offset, args.seed_offset + args.seeds)
        lambdas_c = [0.0, 0.5, 1.5, 3.0, 5.0]
        lambdas_n = [0.0, 0.5, 1.5, 3.0, 5.0]
        alphas = [0.95, 1.0, 1.05, 1.08, 1.12]

    args.out.mkdir(parents=True, exist_ok=True)

    pts_coup = grid(
        {"lambda_c": lambdas_c, "lambda_n": lambdas_n},
        seeds=seeds,
        base={"duration": duration, "lambda_s": 1.5},
    )
    rows_coup = run_grid(pts_coup, workers=args.workers)
    p1 = plot_coupling_phase_diagram(rows_coup, lambdas_c, lambdas_n, args.out)
    print(f"Wrote {p1}")

    pts_alpha = grid(
        {"alpha": alphas},
        seeds=seeds,
        base={"duration": duration, "lambda_c": 5.0, "lambda_n": 0.3, "lambda_s": 0.5},
    )
    rows_alpha = run_grid(pts_alpha, workers=args.workers)
    p2 = plot_alpha_counterfactual(rows_alpha, alphas, args.out)
    print(f"Wrote {p2}")

    comp = compare_markov_vs_neural(duration=max(duration, 45.0) if not args.quick else duration, seeds=seeds, out=args.out)
    (args.out / "sweep_rows.json").write_text(json.dumps({"coupling": rows_coup, "alpha": rows_alpha}, indent=2))
    (args.out / "manifest.json").write_text(json.dumps({
        "commit": _git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quick": args.quick,
        "duration": duration,
        "seeds": list(seeds),
        "lambdas_c": lambdas_c,
        "lambdas_n": lambdas_n,
        "alphas": alphas,
    }, indent=2))
    print("Stage 1 vs Stage 2 summary:", json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
