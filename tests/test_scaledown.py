from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from emergent_music.lab.server import LIVE, LIVE_CHOICES, RESET, RESET_CHOICES
from emergent_music.scaledown import (
    DIRECTOR_LIVE_BOUNDS,
    DIRECTOR_LIVE_CHOICES,
    DIRECTOR_RESET_BOUNDS,
    DIRECTOR_RESET_CHOICES,
    REGIME_LABELS,
    REGIME_NAMES,
    SD_BLOCK_SENTINEL,
    ActiveExplorer,
    LabDirector,
    ScaleDownClient,
    build_explorer_tools,
    classify_regime_heuristic,
    classify_regimes,
    dedup_compressed,
    format_telemetry_chunk,
    prechunk_for_compress,
    sanitize_directive,
)


# ---------------------------------------------------------------------------
# 1. ScaleDownClient Safeguards: HTTP-200 Auth Bug, Pre-Chunking, Batching, Quorum
# ---------------------------------------------------------------------------


def test_http200_invalid_api_key_trips_circuit_breaker():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        # Reproduce the real /compress/raw/ legacy gateway bug: HTTP 200 on bad key
        return httpx.Response(200, json={"detail": "Invalid API key"})

    async def _run():
        transport = httpx.MockTransport(handler)
        long_ctx = "\n".join(f'{{"step": {i}, "h_pitch": 7.42, "lock_alpha": 0.51}}' for i in range(40))
        async with ScaleDownClient(api_key="bad-test-key", transport=transport) as client:
            res1 = await client.smart_compress(long_ctx, "Keep metrics", rate=0.5)
            assert res1["ok"] is False
            assert res1["auth_error"] is True
            assert res1["final_text"] == long_ctx
            assert client.is_circuit_open is True
            assert client.circuit_trips == 1
            assert calls == 1

            # Second request must short-circuit locally without hitting transport
            res2 = await client.classify("test prompt", labels=REGIME_LABELS)
            assert res2["ok"] is False
            assert res2["status"] == 0
            assert calls == 1

    asyncio.run(_run())


def test_prechunk_and_dedup_zero_expansion_and_sentinel_stripping():
    # Single-newline JSONL telemetry lacking `[.!?]\s+` sentence breaks
    lines = [
        f'{{"idx": {i:02d}, "lambda_c": {(i % 6) * 1.5:.2f}, "h_pitch": {9.8 - 0.05 * i:.3f}, "lock_alpha": {0.18 + 0.01 * i:.3f}}}'
        for i in range(32)
    ]
    raw_jsonl = "\n".join(lines)
    assert len(raw_jsonl) > 1800

    chunked = prechunk_for_compress(raw_jsonl, target_chunk_chars=600)
    assert SD_BLOCK_SENTINEL in chunked
    assert chunked.count("\n\n") >= 2

    # Simulate `/compress/raw/` returning overlapping sliding-window chunks + sentinel remnants
    blk0 = "\n".join(lines[:10]) + f"\n{SD_BLOCK_SENTINEL}"
    blk1 = "\n".join(lines[6:14]) + f"\n{SD_BLOCK_SENTINEL}"  # 4-line boundary overlap (6..9) + duplicate lines
    simulated_backend = f"{blk0}\n\n{blk1}"
    deduped = dedup_compressed(simulated_backend, raw_jsonl, max_ratio=0.90)

    assert SD_BLOCK_SENTINEL not in deduped
    assert "[--sd-block--]" not in deduped
    assert len(deduped) < int(len(raw_jsonl) * 0.90)
    # Boundary overlap lines 6..9 must appear at most once each
    for k in range(6, 10):
        assert deduped.count(f'"idx": {k:02d}') == 1

    # Simulate +60% sliding-window prose expansion at low rate -> must fail open to original (0% expansion)
    sentences = [
        f"Subsystem v1.{i:02d} normalizes spectral crowding across Bark bands with latency budget {20 + i}ms."
        for i in range(20)
    ]
    prose = " ".join(sentences)
    expanded = "\n\n".join([" ".join(sentences[max(0, i - 3) : min(20, i + 4)]) for i in range(0, 20, 2)])
    assert len(expanded) > len(prose) * 1.4
    guarded = dedup_compressed(expanded, prose, max_ratio=0.90)
    assert len(guarded) <= len(prose)


def test_smart_compress_Preserves_repeated_json_braces():
    items = [{"point": f"P{i:02d}", "metrics": {"h_pitch": round(8.0 - 0.1 * i, 2), "lock": 0.45}} for i in range(18)]
    raw_json = json.dumps({"points": items}, indent=2)
    subset_json = json.dumps({"points": items[:6]}, indent=2)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert SD_BLOCK_SENTINEL in body["context"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "success": True,
                        "compressed_prompt": subset_json + f"\n{SD_BLOCK_SENTINEL}",
                    }
                ]
            },
        )

    async def _run():
        async with ScaleDownClient(api_key="valid-key", transport=httpx.MockTransport(handler)) as client:
            res = await client.smart_compress(raw_json, "Keep first points", rate=0.5, target_chunk_chars=500)
            assert res["ok"] is True
            assert res["guard_accepted"] is True
            assert SD_BLOCK_SENTINEL not in res["final_text"]
            assert res["compressed_tokens"] < res["raw_tokens"]
            assert res["savings_pct"] > 20.0
            # Structural closing braces `    },` must NOT be corrupted by naive line dedup
            parsed = json.loads(res["final_text"])
            assert len(parsed["points"]) == 6

    asyncio.run(_run())


def test_classify_auto_batches_over_50_chunks():
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        chunks = body["chunks"]
        assert len(chunks) <= 50, "Must never exceed MAX_CLASSIFY_CHUNKS=50"
        batch_sizes.append(len(chunks))
        results = []
        for c in chunks:
            idx = int(c["id"])
            lbl = REGIME_NAMES[idx % len(REGIME_NAMES)]
            scores = {r: (0.85 if r == lbl else 0.04) for r in REGIME_NAMES}
            results.append({"id": c["id"], "top_label": lbl, "scores": scores})
        return httpx.Response(200, json={"results": results, "input_tokens": 400 * len(chunks)})

    async def _run():
        chunks_120 = [{"id": str(i), "text": f"Telemetry row {i}"} for i in range(120)]
        async with ScaleDownClient(api_key="valid-key", transport=httpx.MockTransport(handler)) as client:
            res = await client.classify(None, labels=REGIME_LABELS, chunks=chunks_120, multi_label=True)
            assert res["ok"] is True
            assert res["batches_sent"] == 3
            assert batch_sizes == [50, 50, 20]
            assert len(res["results"]) == 120
            assert [r["id"] for r in res["results"]] == [str(i) for i in range(120)]
            assert res["results"][7]["top_label"] == REGIME_NAMES[7 % len(REGIME_NAMES)]

    asyncio.run(_run())


def test_toolcall_quorum_canonical_sort_cyclic_perm_mask_and_dedup_vote():
    observed_tool_orders: list[list[str]] = []
    call_counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_counter
        body = json.loads(request.content.decode())
        names = [t["function"]["name"] for t in body["tools"]]
        observed_tool_orders.append(names)
        idx = call_counter
        call_counter += 1

        # Rollouts 0 & 1 propose an ALREADY-SEEN action with different CoT strings;
        # Rollout 2 proposes a NOVEL action -> Dedup-Maj@3 must pick Rollout 2!
        if idx in (0, 1):
            tc = {
                "id": f"c_{idx}",
                "type": "function",
                "function": {
                    "name": "zoom_phase_boundary",
                    "arguments": json.dumps(
                        {
                            "observations_so_far": f"different cot reasoning {idx}",
                            "hypothesis_next": f"re-check P00-P01 {idx}",
                            "point_a_id": "P00",
                            "point_b_id": "P01",
                            "n_midpoints": 3,
                        }
                    ),
                },
            }
        else:
            tc = {
                "id": "c_2",
                "type": "function",
                "function": {
                    "name": "test_alpha_counterfactual",
                    "arguments": json.dumps(
                        {
                            "observations_so_far": "P00-P01 already bisected",
                            "hypothesis_next": "verify H2 stretch lock",
                            "lambda_c": 5.0,
                            "lambda_n": 0.5,
                            "lambda_s": 1.0,
                            "alphas": [0.94, 1.0, 1.08],
                        }
                    ),
                },
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": None, "tool_calls": [tc]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 512, "completion_tokens": 128},
            },
        )

    async def _run():
        # Deliberately pass tools in reverse/unsorted order to verify canonical sort + finish masking
        unsorted_tools = list(reversed(build_explorer_tools(include_finish=True)))
        seen = {'zoom_phase_boundary({"n_midpoints":3,"point_a_id":"P00","point_b_id":"P01"})'}

        async with ScaleDownClient(api_key="valid-key", transport=httpx.MockTransport(handler)) as client:
            res = await client.toolcall_quorum(
                [{"role": "user", "content": "Take step"}],
                unsorted_tools,
                k=3,
                temperature=0.6,
                mask_finish=True,
                seen_action_keys=seen,
            )
            assert res["ok"] is True
            # Step-0 mask_finish=True must strip `finish` from all 3 rollouts
            for order in observed_tool_orders:
                assert "finish" not in order
            # Rollout 0 must be canonically sorted alphabetically; rollouts 1 and 2 cyclically shifted
            assert observed_tool_orders[0] == [
                "compare_agent_architectures",
                "probe_coupling_slice",
                "test_alpha_counterfactual",
                "zoom_phase_boundary",
            ]
            assert observed_tool_orders[1] == [
                "probe_coupling_slice",
                "test_alpha_counterfactual",
                "zoom_phase_boundary",
                "compare_agent_architectures",
            ]
            assert observed_tool_orders[2] == [
                "test_alpha_counterfactual",
                "zoom_phase_boundary",
                "compare_agent_architectures",
                "probe_coupling_slice",
            ]
            # Dedup-Maj@3 must reject the repeated zoom_phase_boundary and select the novel action
            assert res["tool_name"] == "test_alpha_counterfactual"
            assert res["is_novel"] is True

    asyncio.run(_run())


def test_asymmetric_cot_schema_prevents_finish_slot_cannibalization():
    tools = build_explorer_tools(include_finish=True)
    by_name = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    assert set(by_name) == {
        "probe_coupling_slice",
        "zoom_phase_boundary",
        "test_alpha_counterfactual",
        "compare_agent_architectures",
        "finish",
    }
    for name, params in by_name.items():
        if name == "finish":
            assert set(params["properties"]) == {"findings_summary", "critical_boundaries"}
            assert "observations_so_far" not in params["properties"]
            assert "hypothesis_next" not in params["properties"]
        else:
            assert "observations_so_far" in params["required"]
            assert "hypothesis_next" in params["required"]


# ---------------------------------------------------------------------------
# 2. Blind Phase-Simplex Regime Classifier (Mocked CDM + Heuristic Fallback)
# ---------------------------------------------------------------------------


def test_blind_telemetry_serialization_and_5_regime_heuristics():
    archetypes: dict[str, dict[str, Any]] = {
        "consonant_drone": {
            "lambda_c": 6.0,
            "preset": "drone",
            "h_pitch": 6.4,
            "h_ioi": 2.9,
            "pulse_R": 0.24,
            "pulse_R_null": 0.22,
            "lock_alpha": 0.68,
            "strat_F": 4.5,
            "motif_adoption": 0.06,
            "step_cents": 18.0,
            "te_max": 0.005,
        },
        "interlocking_hocket": {
            "h_pitch": 7.9,
            "h_ioi": 1.9,
            "pulse_excess": 0.19,
            "lock_alpha": 0.39,
            "strat_F": 34.0,
            "motif_adoption": 0.14,
            "step_cents": 85.0,
            "te_max": 0.015,
        },
        "imitative_polyphony": {
            "h_pitch": 8.1,
            "h_ioi": 2.6,
            "pulse_excess": 0.05,
            "lock_alpha": 0.36,
            "strat_F": 11.0,
            "motif_adoption": 0.48,
            "motif_adoption_excess": 0.21,
            "step_cents": 155.0,
            "te_max": 0.072,
            "tonal_drift": 0.12,
            "phrase_return": 0.44,
        },
        "uncorrelated_cacophony": {
            "h_pitch": 9.95,
            "h_ioi": 3.7,
            "pulse_R": 0.19,
            "pulse_R_null": 0.20,
            "interval_lock": 0.15,
            "strat_F": 2.1,
            "motif_adoption": 0.04,
            "step_cents": 490.0,
            "te_max": 0.0,
        },
        "frozen_stratification": {
            "h_pitch": 7.1,
            "h_ioi": 3.1,
            "pulse_excess": 0.01,
            "lock_alpha": 0.27,
            "strat_F": 210.0,
            "motif_adoption": 0.02,
            "step_cents": 9.0,
            "te_max": 0.002,
        },
    }

    # Verify telemetry text is strictly blind (never leaks preset/coupling names)
    drone_txt = format_telemetry_chunk(archetypes["consonant_drone"])
    assert "lambda_c" not in drone_txt and "drone" not in drone_txt
    assert "10.23" in drone_txt and "0.167" in drone_txt

    poly_txt = format_telemetry_chunk(archetypes["imitative_polyphony"])
    assert "tonal_drift=0.120" in poly_txt and "phrase_return=0.440" in poly_txt

    for expected_regime, row in archetypes.items():
        pred = classify_regime_heuristic(row)
        assert pred["source"] == "heuristic_fallback"
        assert pred["label"] == expected_regime, f"Expected {expected_regime}, got {pred}"
        assert abs(sum(pred["scores"].values()) - 1.0) < 1e-2

    async def _run_offline_batch():
        rows = list(archetypes.values())
        out = await classify_regimes(rows, client=None)
        assert [r["label"] for r in out] == list(archetypes.keys())
        assert all(r["source"] == "heuristic_fallback" for r in out)

    asyncio.run(_run_offline_batch())


# ---------------------------------------------------------------------------
# 3. ActiveExplorer End-to-End Mocked CDM Run (Quorum + Classify + Compress + Plot)
# ---------------------------------------------------------------------------


def test_active_explorer_end_to_end_mocked_cdm(tmp_path: Path):
    step_call_idx = 0
    compress_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal step_call_idx, compress_calls
        url = str(request.url)
        body = json.loads(request.content.decode())

        if url.endswith("/classify"):
            results = []
            for c in body["chunks"]:
                txt = c["text"]
                if "lock_alpha=0.0" in txt or "near-chance" in txt:
                    lbl = "uncorrelated_cacophony"
                else:
                    lbl = "consonant_drone"
                scores = {r: (0.78 if r == lbl else 0.055) for r in REGIME_NAMES}
                results.append({"id": c["id"], "top_label": lbl, "scores": scores})
            return httpx.Response(200, json={"results": results, "input_tokens": 320})

        if url.endswith("/compress/raw/"):
            compress_calls += 1
            ctx = body["context"]
            kept_lines = [ln for ln in ctx.splitlines() if ln.strip()][:3]
            return httpx.Response(
                200,
                json={"results": [{"success": True, "compressed_prompt": "\n".join(kept_lines)}]},
            )

        if url.endswith("/v1/chat/completions"):
            # Quorum k=2 for steps 0, 1, 2; k=1 forced finish on step 3
            turn = step_call_idx // 2
            step_call_idx += 1
            if body.get("tool_choice") or turn >= 3:
                tc_name = "finish"
                tc_args = {
                    "findings_summary": "Pinpointed drone-to-cacophony boundary and verified H2 stretch lock.",
                    "critical_boundaries": ["consonant_drone <-> uncorrelated_cacophony near lc=2.5, ls=2.5"],
                }
            elif turn == 0:
                assert all(t["function"]["name"] != "finish" for t in body["tools"])
                tc_name = "probe_coupling_slice"
                tc_args = {
                    "observations_so_far": "initial step — no points sampled yet",
                    "hypothesis_next": "Probe consonance vs curiosity corners",
                    "points": [
                        {"lambda_c": 5.0, "lambda_n": 0.2, "lambda_s": 0.2, "eta_sync": 0.0},
                        {"lambda_c": 0.1, "lambda_n": 0.1, "lambda_s": 5.0, "eta_sync": 0.2},
                    ],
                }
            elif turn == 1:
                tc_name = "zoom_phase_boundary"
                tc_args = {
                    "observations_so_far": "P00=consonant_drone, P01=uncorrelated_cacophony",
                    "hypothesis_next": "Bisect P00-P01 transition",
                    "point_a_id": "P00",
                    "point_b_id": "P01",
                    "n_midpoints": 2,
                }
            else:
                tc_name = "test_alpha_counterfactual"
                tc_args = {
                    "observations_so_far": "Boundary bisected at P02-P03",
                    "hypothesis_next": "Test H2 stretched timbre alpha=[0.95, 1.0, 1.08]",
                    "lambda_c": 5.0,
                    "lambda_n": 0.3,
                    "lambda_s": 0.5,
                    "alphas": [0.95, 1.0, 1.08],
                }
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"tc_{step_call_idx}",
                                        "type": "function",
                                        "function": {"name": tc_name, "arguments": json.dumps(tc_args)},
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 420, "completion_tokens": 128},
                },
            )

        raise AssertionError(f"Unexpected URL {url}")

    async def _run():
        out_dir = tmp_path / "exp_out"
        async with ScaleDownClient(api_key="valid-key", transport=httpx.MockTransport(handler)) as client:
            explorer = ActiveExplorer(
                client,
                duration=2.5,
                n_seeds=1,
                quorum_k=2,
                compress_threshold_chars=450,  # trigger smart_compress during short test run
                workers=1,
                out_dir=out_dir,
            )
            trace = await explorer.run(max_steps=4)
            assert trace["mode"] == "scaledown_live"
            assert trace["n_points_discovered"] == 7  # 2 probe + 2 bisect + 3 alpha
            assert trace["n_boundaries_bisected"] == 1
            assert compress_calls >= 1
            assert trace["compression_summary"]["events_count"] >= 1
            assert trace["compression_summary"]["overall_savings_pct"] > 0.0
            assert "drone-to-cacophony" in trace["final_report"]["findings_summary"]

        assert (out_dir / "explorer_trace.json").exists()
        assert (out_dir / "discovered_points.json").exists()
        assert (out_dir / "phase_simplex_map.png").stat().st_size > 5000

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. LabDirector Schema Bounds, Clamping & Offline Fallback
# ---------------------------------------------------------------------------


def test_lab_director_bounds_match_server_and_clamp_adversarial_values():
    assert DIRECTOR_LIVE_BOUNDS == LIVE
    assert DIRECTOR_LIVE_CHOICES == LIVE_CHOICES
    assert DIRECTOR_RESET_BOUNDS == RESET
    assert DIRECTOR_RESET_CHOICES == RESET_CHOICES

    clamped = sanitize_directive(
        {
            "immediate": {"alpha": 99.0, "lambda_c": -12.0, "curiosity": "invalid_mode", "bogus": 42},
            "ramps": [{"param": "eta_sync", "target": 5.0, "duration_s": 999.0}],
            "reset": {"n_agents": 50, "agent_kind": "neural", "unknown": 1},
            "rationale": "",
        },
        intent="timed_ramp",
        source="scaledown_cdm",
    )
    assert clamped["immediate"] == {"alpha": 1.25, "lambda_c": 0.0}
    assert clamped["ramps"] == [{"param": "eta_sync", "target": 1.0, "duration_s": 120.0}]
    assert clamped["reset"] == {"n_agents": 8, "agent_kind": "neural"}
    assert len(clamped["rationale"]) > 5

    async def _run_director_modes():
        # Offline natural-language ramp parsing
        d_offline = LabDirector(offline=True)
        bell = await d_offline.direct("Morph to Javanese bell over 10s", current_config={"alpha": 1.0})
        assert bell["intent"] == "timed_ramp"
        assert bell["source"] == "offline_fallback"
        ramp_map = {r["param"]: r for r in bell["ramps"]}
        assert ramp_map["alpha"]["target"] == pytest.approx(1.08)
        assert ramp_map["alpha"]["duration_s"] == pytest.approx(10.0)

        # Mocked CDM two-stage (/classify -> toolcall-1) with out-of-range model output clamped cleanly
        def cdm_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/classify"):
                return httpx.Response(
                    200,
                    json={"top_label": "timed_ramp", "scores": {"timed_ramp": 0.92, "immediate_patch": 0.05, "counterfactual_reset": 0.03}},
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "dir_1",
                                        "type": "function",
                                        "function": {
                                            "name": "emit_physics_directive",
                                            "arguments": json.dumps(
                                                {
                                                    "immediate": {"t_choice": 0.001},
                                                    "ramps": [{"param": "alpha", "target": 2.5, "duration_s": 6.0}],
                                                    "rationale": "Sweep alpha to upper stretch limit.",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 250, "completion_tokens": 128},
                },
            )

        async with ScaleDownClient(api_key="valid-key", transport=httpx.MockTransport(cdm_handler)) as client:
            d_live = LabDirector(client)
            out = await d_live.direct("Sweep to extreme stretched timbre over 6s", current_config={"alpha": 1.0})
            assert out["source"] == "scaledown_cdm"
            assert out["intent"] == "timed_ramp"
            assert out["immediate"]["t_choice"] == pytest.approx(0.05)
            assert out["ramps"] == [{"param": "alpha", "target": 1.25, "duration_s": 6.0}]

    asyncio.run(_run_director_modes())


def test_cli_offline_explorer_entrypoint(tmp_path: Path):
    import importlib.util

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_scaledown_explorer.py"
    spec = importlib.util.spec_from_file_location("run_scaledown_explorer", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "cli_offline"
    rc = mod.main(["--steps", "5", "--duration", "2.0", "--seeds", "1", "--offline", "--out", str(out_dir)])
    assert rc == 0
    trace = json.loads((out_dir / "explorer_trace.json").read_text())
    pts = json.loads((out_dir / "discovered_points.json").read_text())
    assert trace["mode"] == "offline"
    assert len(pts["discovered_points"]) >= 8
    assert len(pts["bisected_boundaries"]) >= 1
    assert len(pts["alpha_counterfactuals"]) == 1
    assert len(pts["architecture_comparisons"]) == 1
    assert (out_dir / "phase_simplex_map.png").stat().st_size > 5000


def test_outbound_pii_path_key_lan_and_a2fm_glyph_scrubbing():
    import ipaddress

    captured_wire: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_wire.append(request.content)
        return httpx.Response(200, json={"top_label": REGIME_NAMES[0], "scores": {REGIME_NAMES[0]: 0.91}})

    synth_home = "/" + "Users" + "/" + "musicresearcher" + "/sessions/run1.json"
    synth_linux = "/" + "home" + "/" + "studiouser" + "/logs/trace.txt"
    synth_email = "composer.dev" + "@" + "conservatory.edu"
    synth_lan = str(ipaddress.IPv4Address(0xC0A801E8)) + ":11434"
    synth_mdns = "studio-air" + "." + "local" + ":8080"
    synth_sk = "sk-" + ("A1b2C3d4E5f6G7h8I9j0" * 1)
    raw_prompt = (
        f"Trace {synth_home} and {synth_linux} for {synth_email} "
        f"on {synth_lan} / {synth_mdns} key {synth_sk} §A2FM/1 ✅⊢"
    )

    async def _run():
        async with ScaleDownClient(api_key="valid-key", transport=httpx.MockTransport(handler)) as client:
            res = await client.classify(raw_prompt, labels=REGIME_LABELS)
            assert res["ok"] is True

    asyncio.run(_run())
    assert len(captured_wire) == 1
    wire_str = captured_wire[0].decode("utf-8")
    assert ("/" + "Users" + "/" + "musicresearcher") not in wire_str
    assert ("/" + "home" + "/" + "studiouser") not in wire_str
    assert synth_email not in wire_str
    assert synth_lan not in wire_str
    assert synth_mdns not in wire_str
    assert synth_sk not in wire_str
    assert "§" not in wire_str
    assert "u00a7" in wire_str
    assert "$HOME" in wire_str
    assert "[REDACTED_EMAIL]" in wire_str
    assert "[REDACTED_LAN]" in wire_str
    assert "[REDACTED_KEY]" in wire_str


