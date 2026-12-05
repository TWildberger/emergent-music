#!/usr/bin/env python3
"""CLI runner for the ScaleDown CDM Autonomous Phase-Boundary Explorer.

Examples:
    # Live ScaleDown CDM discovery (when SCALEDOWN_API_KEY or Keychain is accessible):
    python scripts/run_scaledown_explorer.py --steps 5 --duration 20 --seeds 2 --quorum 3 --out results/scaledown_explorer

    # Offline deterministic active-bisection fallback (sandbox-safe):
    python scripts/run_scaledown_explorer.py --steps 5 --duration 12 --seeds 2 --offline --out results/scaledown_explorer_offline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from emergent_music.scaledown.active_explorer import ActiveExplorer  # noqa: E402
from emergent_music.scaledown.client import ScaleDownClient  # noqa: E402


async def _run_cli(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Start fresh telemetry log for this run
    tel_file = out_dir / "telemetry.jsonl"
    if tel_file.exists():
        tel_file.unlink()

    if args.offline:
        explorer = ActiveExplorer(
            None,
            duration=args.duration,
            n_seeds=args.seeds,
            quorum_k=args.quorum,
            offline=True,
            out_dir=out_dir,
        )
        trace = await explorer.run(max_steps=args.steps)
    else:
        async with ScaleDownClient() as client:
            explorer = ActiveExplorer(
                client,
                duration=args.duration,
                n_seeds=args.seeds,
                quorum_k=args.quorum,
                offline=False,
                out_dir=out_dir,
            )
            trace = await explorer.run(max_steps=args.steps)

    summary_line = {
        "mode": trace["mode"],
        "wall_s": trace["total_wall_s"],
        "points_discovered": trace["n_points_discovered"],
        "regimes_discovered": trace["regimes_discovered"],
        "boundaries_bisected": trace["n_boundaries_bisected"],
        "compression_summary": trace["compression_summary"],
        "outputs": {
            "explorer_trace": str(out_dir / "explorer_trace.json"),
            "discovered_points": str(out_dir / "discovered_points.json"),
            "phase_simplex_map": str(out_dir / "phase_simplex_map.png"),
        },
    }
    print(json.dumps(summary_line, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ScaleDown CDM Autonomous Phase-Boundary Explorer")
    parser.add_argument("--steps", type=int, default=5, help="Maximum outer-loop discovery steps (default: 5)")
    parser.add_argument("--duration", type=float, default=16.0, help="Simulated seconds per run (default: 16.0)")
    parser.add_argument("--seeds", type=int, default=2, help="Random seeds per parameter point (default: 2)")
    parser.add_argument("--quorum", type=int, default=3, help="Dedup-Maj@k rollout count for toolcall-1 (default: 3)")
    parser.add_argument(
        "--out",
        type=str,
        default="results/scaledown_explorer",
        help="Output directory for explorer_trace.json, discovered_points.json, and phase_simplex_map.png",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline active-bisection & rubric fallback without API calls",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
