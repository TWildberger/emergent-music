"""Production-hardened async client for ScaleDown Constrained Decoding Models (CDMs).

Incorporates empirical reliability safeguards for ScaleDown's API stack:
1. Auth & circuit-breaker detection for ``POST /compress/raw/`` returning
   ``HTTP 200 OK`` with ``{"detail": "Invalid API key"}`` alongside ``401/402/403``.
2. ``smart_compress``: reversible sentence-sentinel pre-chunking
   (``[--sd-block--].\\n\\n``) so single-newline JSON/CSV/telemetry logs never
   trigger byte-identical no-ops, paired with suffix-prefix overlap merging,
   original-multiplicity-bounded deduplication, and a ``< 0.90 * len(context)``
   fail-open guard guaranteeing ``0%`` text expansion.
3. ``classify``: automatic ``50``-item ``chunks`` slicing for ``POST /classify``.
4. ``toolcall_quorum``: canonical alphabetical tool sorting, cyclic tool-order
   permutations across ``k`` rollouts, and ``Dedup-Maj@k`` voting over normalized
   core action signatures (excluding Prefix-CoT reasoning fields).
"""

from __future__ import annotations

import asyncio
import copy
import getpass
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from collections import Counter
from typing import Any

import httpx

SCALEDOWN_BASE = "https://api.scaledown.ai"
COMPRESS_URL = f"{SCALEDOWN_BASE}/compress/raw/"
CHAT_URL = f"{SCALEDOWN_BASE}/v1/chat/completions"
CLASSIFY_URL = f"{SCALEDOWN_BASE}/classify"
MODELS_URL = f"{SCALEDOWN_BASE}/v1/models"

MAX_CLASSIFY_CHUNKS = 50
SD_BLOCK_SENTINEL = "[--sd-block--]."
RESERVED_A2FM_GLYPHS = frozenset("✅⊢≈❌❓↻→§🚨🔥")

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN\s+(?:[A-Z0-9]+\s+)*PRIVATE\s+KEY-----[\s\S]*?-----END\s+(?:[A-Z0-9]+\s+)*PRIVATE\s+KEY-----"
)
_PEM_HEADER_RE = re.compile(r"-----BEGIN\s+(?:[A-Z0-9]+\s+)*PRIVATE\s+KEY-----")
_BEARER_KEY_RE = re.compile(
    r"\b(?:"
    r"Bearer\s+[A-Za-z0-9_\-\.=+/]{12,}"
    r"|sk-[A-Za-z0-9_\-]{16,}"
    r"|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AIza[0-9A-Za-z_\-]{20,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{12,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r")\b"
)
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token|password|passwd)"
    r"(\s*[:=]\s*)(['\"]?)([A-Za-z0-9_\-\.=+/]{12,})\3"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_OS_HOME_RE = re.compile(
    r"(?:(?<![A-Za-z0-9._\-])/(?:Users|home)/[A-Za-z0-9._\-]+|\b[A-Za-z]:\\Users\\[A-Za-z0-9._\-]+)"
)
_MDNS_RE = re.compile(
    r"\b[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.local(?::\d{1,5})?\b",
    re.IGNORECASE,
)
_IPV4_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})(:\d{1,5})?\b")


def _is_non_public_ipv4(raw_ip: str) -> bool:
    try:
        ip = ipaddress.IPv4Address(raw_ip)
    except ipaddress.AddressValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_unspecified or not ip.is_global


def scrub_scaledown_text(raw: str) -> str:
    """Scrub PII, OS home paths, LAN IPs/mDNS, API keys, and escape §A2FM glyphs before ScaleDown HTTP calls."""
    if not raw:
        return raw
    out = _PEM_BLOCK_RE.sub("[REDACTED_KEY]", raw)
    out = _PEM_HEADER_RE.sub("[REDACTED_KEY]", out)
    out = _BEARER_KEY_RE.sub("[REDACTED_KEY]", out)
    out = _SECRET_ASSIGN_RE.sub(r"\1\2\3[REDACTED_KEY]\3", out)
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    home_str = str(Path.home())
    if home_str and len(home_str) > 1 and home_str in out:
        out = out.replace(home_str, "$HOME")
    out = _OS_HOME_RE.sub("$HOME", out)
    try:
        os_user = getpass.getuser().strip()
    except Exception:
        os_user = ""
    if len(os_user) >= 4 and os_user.lower() not in {"root", "user", "test", "admin", "runner"} and os_user in out:
        out = out.replace(os_user, "$USER")
    out = _MDNS_RE.sub("[REDACTED_LAN]", out)
    out = _IPV4_RE.sub(lambda m: "[REDACTED_LAN]" if _is_non_public_ipv4(m.group(1)) else m.group(0), out)

    escaped: list[str] = []
    for ch in out:
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE01EF or 0x202A <= cp <= 0x202E or 0x2066 <= cp <= 0x2069:
            continue
        if ch in RESERVED_A2FM_GLYPHS:
            escaped.append(f"\\u{cp:04x}")
        else:
            escaped.append(ch)
    return "".join(escaped)


def scrub_scaledown_payload(value: Any) -> Any:
    if isinstance(value, str):
        return scrub_scaledown_text(value)
    if isinstance(value, list):
        return [scrub_scaledown_payload(v) for v in value]
    if isinstance(value, dict):
        return {str(k): scrub_scaledown_payload(v) for k, v in value.items()}
    return value

DEFAULT_COT_FIELDS: tuple[str, ...] = (
    "observations_so_far",
    "hypothesis_next",
    "state_verified_so_far",
    "plan_next_step",
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENT_BREAK_RE = re.compile(r"[.!?](?:\s|\Z)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_GREP_PREFIX_RE = re.compile(r"^([A-Za-z0-9_./-]+):\d+:")
_STRUCTURAL_START_RE = re.compile(
    r"^(?:"
    r"commit [0-9a-f]{7,40}\b|"
    r"diff --git |"
    r"={5,}|"
    r"_{5,}|"
    r"FAILED |"
    r"\[Step \d+\]|"
    r"### |"
    r"\d+:\s*(?:async\s+def\s+|def\s+|class\s+|[A-Z][A-Z0-9_]{2,}\s*[:=])"
    r")"
)


def count_tokens_local(text: str) -> int:
    """Deterministic local subword token estimate (~1.12 tokens per regex lexeme)."""
    if not text:
        return 0
    return max(1, round(len(_TOKEN_RE.findall(text)) * 1.12))


def get_scaledown_api_key() -> str | None:
    """Resolve ScaleDown API key from environment or macOS Keychain.

    Never prints, logs, or echoes secret material. Returns ``None`` cleanly
    when unconfigured or running inside a restricted sandbox.
    """
    env_key = os.environ.get("SCALEDOWN_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        proc = subprocess.run(
            [
                "security",
                "find-generic-password",
                "-s",
                "com.tyler.calicode",
                "-a",
                "scaledown_api_key",
                "-w",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            key = (proc.stdout or "").strip()
            if key:
                return key
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Client-Side Pre-Chunking & Deduplication (`smart_compress`)
# ---------------------------------------------------------------------------


def _max_sentence_span(text: str) -> int:
    if not text:
        return 0
    return max((len(p) for p in re.split(r"(?<=[.!?])(?:\s+|\Z)", text)), default=len(text))


def _group_lines_into_blocks(lines: list[str], target_chunk_chars: int = 800) -> list[str]:
    if not lines:
        return []
    blocks: list[str] = []
    cur: list[str] = []
    cur_chars = 0
    prev_grep_file: str | None = None
    min_flush = max(160, int(target_chunk_chars * 0.52))
    soft_cap = max(240, target_chunk_chars)
    hard_cap = max(320, int(target_chunk_chars * 1.22))

    for ln in lines:
        m_grep = _GREP_PREFIX_RE.match(ln)
        grep_file = m_grep.group(1) if m_grep else None
        if cur and (
            cur_chars + len(ln) + 1 > hard_cap
            or (grep_file and prev_grep_file and grep_file != prev_grep_file and cur_chars >= min_flush)
            or (_STRUCTURAL_START_RE.match(ln) and cur_chars >= min_flush)
            or (cur_chars + len(ln) + 1 > soft_cap and grep_file is None and not ln.lstrip().startswith(("}", "]", ")")))
        ):
            blocks.append("\n".join(cur))
            cur, cur_chars = [], 0

        cur.append(ln)
        cur_chars += len(ln) + 1
        if grep_file is not None:
            prev_grep_file = grep_file

        if cur_chars >= int(target_chunk_chars * 0.62) and ln.lstrip().startswith(("},", "}", "],", "]")):
            blocks.append("\n".join(cur))
            cur, cur_chars, prev_grep_file = [], 0, None

    if cur:
        blocks.append("\n".join(cur))
    return blocks


def prechunk_with_meta(context: str, target_chunk_chars: int = 800) -> tuple[str, dict[str, Any]]:
    """Group single-``\\n`` JSON/CSV/telemetry logs into sentence-terminated blocks."""
    if not context or len(context) < 500:
        return context, {"prechunked": False, "mode": "passthrough_short", "blocks_created": 1}

    newline_count = context.count("\n")
    nn_blocks = context.split("\n\n")
    max_sent_span = _max_sentence_span(context)
    total_sent_breaks = len(_SENT_BREAK_RE.findall(context))

    # Dense single-paragraph prose already has fine `[.!?]` sentence boundaries; leave clean for dedup
    if newline_count <= 2 and max_sent_span <= max(550, target_chunk_chars):
        return context, {
            "prechunked": False,
            "mode": "dense_prose_native_sentences",
            "blocks_created": len(nn_blocks),
        }

    needs_chunking = (
        len(nn_blocks) < 4
        or (len(context) / max(1, len(nn_blocks))) > 500
        or max(len(b) for b in nn_blocks) > int(target_chunk_chars * 1.35)
        or max_sent_span > int(target_chunk_chars * 1.35)
        or total_sent_breaks < max(4, len(context) // max(250, target_chunk_chars))
    )
    if not needs_chunking:
        return context, {
            "prechunked": False,
            "mode": "natural_paragraphs_ok",
            "blocks_created": len(nn_blocks),
        }

    out_blocks: list[str] = []
    injected = False
    for seg in nn_blocks:
        if not seg.strip():
            continue
        if (
            len(nn_blocks) >= 2
            and len(seg) <= int(target_chunk_chars * 1.30)
            and _max_sentence_span(seg) <= int(target_chunk_chars * 1.25)
            and len(_SENT_BREAK_RE.findall(seg)) >= 2
        ):
            out_blocks.append(seg)
        else:
            out_blocks.extend(_group_lines_into_blocks(seg.splitlines(), target_chunk_chars))
            injected = True

    if len(out_blocks) <= 1 and not injected:
        return context, {"prechunked": False, "mode": "single_block", "blocks_created": 1}

    chunked = f"\n{SD_BLOCK_SENTINEL}\n\n".join(out_blocks) + f"\n{SD_BLOCK_SENTINEL}"
    return chunked, {
        "prechunked": True,
        "mode": "sentinel_line_blocks",
        "blocks_created": len(out_blocks),
        "target_chunk_chars": target_chunk_chars,
    }


def prechunk_for_compress(context: str, target_chunk_chars: int = 800) -> str:
    """Return pre-chunked text with reversible ``[--sd-block--].`` sentence sentinels."""
    chunked, _ = prechunk_with_meta(context, target_chunk_chars=target_chunk_chars)
    return chunked


def dedup_with_meta(
    compressed: str,
    original_context: str,
    max_ratio: float = 0.90,
) -> tuple[str, dict[str, Any]]:
    """Strip sentinels, merge chunk-boundary overlaps, cap multiplicity, and enforce fail-open guard."""
    if not original_context:
        return "", {"duplicates_removed": 0, "guard_accepted": False, "mode": "empty_context"}
    if not compressed or not compressed.strip():
        return original_context, {"duplicates_removed": 0, "guard_accepted": False, "mode": "empty_compressed"}

    cleaned = (
        compressed.replace(f"\n{SD_BLOCK_SENTINEL}", "")
        .replace(SD_BLOCK_SENTINEL, "")
        .replace("[--sd-block--]", "")
    )

    # 1. Dense unbroken prose: original-multiplicity-bounded sentence deduplication
    if original_context.count("\n") <= 2 and len(original_context) >= 800:
        orig_counts = Counter(s.strip() for s in _SENT_SPLIT_RE.split(original_context) if s.strip())
        kept: list[str] = []
        emitted: Counter[str] = Counter()
        removed = 0
        for s in (x.strip() for x in _SENT_SPLIT_RE.split(cleaned) if x.strip()):
            if kept and s == kept[-1]:
                removed += 1
                continue
            allowed = max(1, orig_counts.get(s, 1))
            if len(s) >= 16 and emitted[s] >= allowed:
                removed += 1
                continue
            if len(s) >= 12 and s in kept[-6:] and emitted[s] >= allowed:
                removed += 1
                continue
            kept.append(s)
            emitted[s] += 1
        joiner = "\n" if "\n" in original_context.strip() else " "
        cand = joiner.join(kept).strip()
        accepted = bool(cand) and len(cand) < int(len(original_context) * max_ratio) and len(cand) < len(original_context)
        return (
            cand if accepted else original_context,
            {
                "duplicates_removed": removed,
                "candidate_chars": len(cand),
                "guard_accepted": accepted,
                "mode": "prose_sentence_dedup",
            },
        )

    # 2. Line-structured logs: suffix-prefix overlap merge + substantive line multiplicity cap
    orig_lines = [ln.rstrip() for ln in original_context.splitlines() if ln.strip()]
    orig_counts = Counter(orig_lines)
    orig_adj_dups = {a for a, b in zip(orig_lines, orig_lines[1:]) if a == b}

    raw_chunks = [
        [ln.rstrip() for ln in blk.splitlines() if ln.strip()]
        for blk in re.split(r"\n\s*\n", cleaned)
    ]
    merged: list[list[str]] = []
    boundary_removed = 0
    for chk in (c for c in raw_chunks if c):
        if not merged:
            merged.append(chk)
            continue
        prev = merged[-1]
        ov = next((k for k in range(min(len(prev), len(chk), 16), 0, -1) if prev[-k:] == chk[:k]), 0)
        boundary_removed += ov
        if ov < len(chk):
            merged.append(chk[ov:])

    emitted_lines: Counter[str] = Counter()
    deduped: list[list[str]] = []
    mult_removed = 0
    prev_ln: str | None = None
    for chk in merged:
        out_chk: list[str] = []
        for ln in chk:
            if prev_ln is not None and ln == prev_ln and ln not in orig_adj_dups:
                mult_removed += 1
                continue
            if len(ln.strip()) >= 14 and emitted_lines[ln] >= max(1, orig_counts.get(ln, 1)):
                mult_removed += 1
                continue
            out_chk.append(ln)
            emitted_lines[ln] += 1
            prev_ln = ln
        if out_chk:
            deduped.append(out_chk)

    cand = (
        "\n".join(ln for chk in deduped for ln in chk)
        if original_context.count("\n\n") < 4
        else "\n\n".join("\n".join(chk) for chk in deduped)
    ).strip()
    accepted = bool(cand) and len(cand) < int(len(original_context) * max_ratio) and len(cand) < len(original_context)
    return (
        cand if accepted else original_context,
        {
            "duplicates_removed": boundary_removed + mult_removed,
            "boundary_lines_removed": boundary_removed,
            "multiplicity_lines_removed": mult_removed,
            "candidate_chars": len(cand),
            "guard_accepted": accepted,
            "mode": "line_chunk_dedup",
        },
    )


def dedup_compressed(compressed: str, original_context: str, max_ratio: float = 0.90) -> str:
    """Strip block sentinels, deduplicate overlaps, and enforce ``< max_ratio * len(context)``."""
    final_text, _ = dedup_with_meta(compressed, original_context, max_ratio=max_ratio)
    return final_text


# ---------------------------------------------------------------------------
# Tool-Schema Canonicalization, Permutation & Dedup-Maj@k Voting Helpers
# ---------------------------------------------------------------------------


def canonical_sort_tools(tools: list[dict[str, Any]], *, finish_name: str = "finish") -> list[dict[str, Any]]:
    """Sort non-finish tools alphabetically by ``function.name`` (keeping ``finish`` last)."""
    non_fin: list[dict[str, Any]] = []
    fin: list[dict[str, Any]] = []
    for raw in tools:
        t = copy.deepcopy(raw if "function" in raw else {"type": "function", "function": raw})
        if t["function"].get("name") == finish_name:
            fin.append(t)
        else:
            non_fin.append(t)
    non_fin.sort(key=lambda item: str(item["function"].get("name") or ""))
    return non_fin + fin


def permute_tools_cyclic(
    sorted_tools: list[dict[str, Any]],
    shift: int,
    *,
    finish_name: str = "finish",
) -> list[dict[str, Any]]:
    """Cyclically rotate non-finish tools by ``shift`` while keeping ``finish`` terminal."""
    non_fin = [t for t in sorted_tools if t["function"].get("name") != finish_name]
    fin = [t for t in sorted_tools if t["function"].get("name") == finish_name]
    if not non_fin:
        return list(sorted_tools)
    s = shift % len(non_fin)
    return non_fin[s:] + non_fin[:s] + fin


def _normalize_value(val: Any) -> Any:
    if isinstance(val, float):
        return round(val, 4) if math.isfinite(val) else str(val)
    if isinstance(val, list):
        return [_normalize_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _normalize_value(v) for k, v in sorted(val.items()) if v is not None and v != ""}
    return val


def normalize_action_signature(
    tool_name: str,
    args: dict[str, Any] | None,
    *,
    cot_fields: tuple[str, ...] = DEFAULT_COT_FIELDS,
) -> tuple[str, dict[str, Any], str]:
    """Return ``(action_key_str, core_args_dict, core_args_json)`` excluding CoT fields."""
    excluded = set(cot_fields)
    core = {
        str(k): _normalize_value(v)
        for k, v in sorted((args or {}).items())
        if k not in excluded and v is not None and v != ""
    }
    core_json = json.dumps(core, sort_keys=True, separators=(",", ":"))
    return f"{tool_name}({core_json})", core, core_json


def _pick_medoid_finish(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if len(candidates) == 1:
        return candidates[0]
    texts = [json.dumps(c.get("core_args") or c.get("args") or {}, sort_keys=True).lower() for c in candidates]
    tok_sets = [set(re.findall(r"[a-z0-9_./:-]+", txt)) for txt in texts]
    best_idx = 0
    best_score = (-1.0, -1)
    for i, ti in enumerate(tok_sets):
        sims = [
            (len(ti & tj) / len(ti | tj)) if (ti | tj) else 0.0
            for j, tj in enumerate(tok_sets)
            if i != j
        ]
        score = (round(sum(sims) / max(1, len(sims)), 4), min(len(ti), 400))
        if score > best_score:
            best_score = score
            best_idx = i
    return candidates[best_idx]


def _detect_auth_failure(status_code: int, data: Any) -> str | None:
    """Detect auth/quota failures, including ``/compress/raw/`` returning HTTP 200 on invalid keys."""
    if status_code in (401, 402, 403):
        detail = ""
        if isinstance(data, dict):
            detail = str(data.get("detail") or data.get("message") or data.get("error") or "")
        return f"HTTP {status_code} authentication/quota error" + (f": {detail[:120]}" if detail else "")
    if isinstance(data, dict):
        for field_name in ("detail", "message", "error"):
            val = data.get(field_name)
            if isinstance(val, str) and "invalid api key" in val.lower():
                return f"HTTP {status_code} disguised auth error: {val[:120]}"
    return None


def _extract_scores_dict(raw_scores: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(raw_scores, dict):
        for k, v in raw_scores.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                out[str(k)] = float(v)
    elif isinstance(raw_scores, list):
        for item in raw_scores:
            if isinstance(item, dict):
                nm = item.get("label") or item.get("name")
                sc = item.get("score") if item.get("score") is not None else item.get("probability")
                if isinstance(nm, str) and isinstance(sc, (int, float)) and math.isfinite(sc):
                    out[nm] = float(sc)
    return out


# ---------------------------------------------------------------------------
# ScaleDownClient
# ---------------------------------------------------------------------------


class ScaleDownClient:
    """Self-contained production async client for ScaleDown CDM endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        concurrency: int = 4,
        timeout_s: float = 35.0,
        max_retries: int = 2,
        circuit_cooldown_s: float = 600.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key: str | None = api_key.strip() if isinstance(api_key, str) and api_key.strip() else (
            get_scaledown_api_key() if api_key is None else None
        )
        self.sem = asyncio.Semaphore(max(1, concurrency))
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.circuit_cooldown_s = circuit_cooldown_s
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._owns_http = False

        self._circuit_until: float = 0.0
        self.circuit_trips: int = 0
        self.last_auth_error: str | None = None
        self.call_log: list[dict[str, Any]] = []

    @property
    def is_circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_until

    @property
    def is_available(self) -> bool:
        return bool(self.api_key) and not self.is_circuit_open

    def reset_circuit(self) -> None:
        self._circuit_until = 0.0
        self.last_auth_error = None

    def _trip_circuit(self, reason: str) -> None:
        self._circuit_until = time.monotonic() + self.circuit_cooldown_s
        self.circuit_trips += 1
        self.last_auth_error = reason

    async def _ensure_http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s, connect=10.0),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
                transport=self._transport,
            )
            self._owns_http = True
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and self._owns_http:
            await self._http.aclose()
            self._http = None
            self._owns_http = False

    async def __aenter__(self) -> ScaleDownClient:
        await self._ensure_http()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def request_json(
        self,
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout_s: float | None = None,
        retries: int | None = None,
    ) -> dict[str, Any]:
        """Execute an authenticated JSON request with retry/backoff and circuit-breaker protection."""
        endpoint_tag = url.replace(SCALEDOWN_BASE, "")
        if not self.api_key:
            return {
                "ok": False,
                "status": 0,
                "error": "Missing ScaleDown API key",
                "auth_error": True,
                "circuit_open": False,
                "wall_ms": 0.0,
                "attempts": 0,
                "data": None,
            }
        if self.is_circuit_open:
            return {
                "ok": False,
                "status": 0,
                "error": f"Circuit breaker open ({self.last_auth_error or 'auth failure'})",
                "auth_error": True,
                "circuit_open": True,
                "wall_ms": 0.0,
                "attempts": 0,
                "data": None,
            }

        http = await self._ensure_http()
        max_ret = self.max_retries if retries is None else retries
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        sanitized_body = scrub_scaledown_payload(json_body) if json_body is not None else None
        encoded_content = (
            json.dumps(sanitized_body, ensure_ascii=False).encode("utf-8")
            if sanitized_body is not None
            else None
        )

        last_err: str | None = None
        attempts = 0
        async with self.sem:
            for attempt in range(max_ret + 1):
                if self.is_circuit_open:
                    return {
                        "ok": False,
                        "status": 0,
                        "error": f"Circuit breaker open ({self.last_auth_error or 'auth failure'})",
                        "auth_error": True,
                        "circuit_open": True,
                        "wall_ms": 0.0,
                        "attempts": attempts,
                        "data": None,
                    }
                attempts = attempt + 1
                t0 = time.perf_counter()
                try:
                    resp = await http.request(
                        method,
                        url,
                        headers=headers,
                        content=encoded_content,
                        timeout=timeout_s or self.timeout_s,
                    )
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                except Exception as exc:
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
                    if attempt < max_ret:
                        await asyncio.sleep(min(0.4 * (2**attempt), 4.0))
                        continue
                    rec = {
                        "ok": False,
                        "status": 0,
                        "error": last_err,
                        "auth_error": False,
                        "circuit_open": False,
                        "wall_ms": wall_ms,
                        "attempts": attempts,
                        "data": None,
                    }
                    self.call_log.append({"endpoint": endpoint_tag, "ok": False, "status": 0, "wall_ms": wall_ms})
                    return rec

                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_ret:
                    try:
                        retry_after = float(resp.headers.get("retry-after") or (0.6 * (2**attempt)))
                    except ValueError:
                        retry_after = 0.6 * (2**attempt)
                    await asyncio.sleep(min(retry_after, 8.0))
                    continue

                try:
                    data = resp.json()
                except Exception:
                    data = {"_raw_text": resp.text[:400]}

                auth_err = _detect_auth_failure(resp.status_code, data)
                if auth_err is not None:
                    self._trip_circuit(auth_err)
                    self.call_log.append(
                        {"endpoint": endpoint_tag, "ok": False, "status": resp.status_code, "auth_error": True, "wall_ms": wall_ms}
                    )
                    return {
                        "ok": False,
                        "status": resp.status_code,
                        "error": auth_err,
                        "auth_error": True,
                        "circuit_open": True,
                        "wall_ms": wall_ms,
                        "attempts": attempts,
                        "data": data,
                    }

                ok = 200 <= resp.status_code < 300
                self.call_log.append(
                    {"endpoint": endpoint_tag, "ok": ok, "status": resp.status_code, "wall_ms": wall_ms}
                )
                return {
                    "ok": ok,
                    "status": resp.status_code,
                    "error": None if ok else str(resp.text)[:260],
                    "auth_error": False,
                    "circuit_open": False,
                    "wall_ms": wall_ms,
                    "attempts": attempts,
                    "data": data,
                }

        return {
            "ok": False,
            "status": 0,
            "error": last_err or "Exhausted retries",
            "auth_error": False,
            "circuit_open": self.is_circuit_open,
            "wall_ms": 0.0,
            "attempts": attempts,
            "data": None,
        }

    # -- 1. Smart Compression (`POST /compress/raw/`) ------------------------

    async def smart_compress(
        self,
        context: str,
        prompt: str,
        rate: str | float = 0.5,
        target_chunk_chars: int = 800,
        *,
        max_ratio_guard: float = 0.90,
        timeout_s: float = 25.0,
    ) -> dict[str, Any]:
        """Compress ``context`` via ``POST /compress/raw/`` with zero no-ops and zero expansion."""
        raw_tokens = count_tokens_local(context)
        if not context or len(context) < 200:
            return {
                "ok": True,
                "text": context,
                "final_text": context,
                "guard_accepted": False,
                "raw_chars": len(context),
                "compressed_chars": len(context),
                "raw_tokens": raw_tokens,
                "compressed_tokens": raw_tokens,
                "savings_pct": 0.0,
                "wall_ms": 0.0,
                "prechunk_meta": {"prechunked": False, "mode": "short_bypass"},
                "dedup_meta": {"duplicates_removed": 0, "guard_accepted": False, "mode": "short_bypass"},
            }

        t0 = time.perf_counter()
        chunked_ctx, pre_meta = prechunk_with_meta(context, target_chunk_chars=target_chunk_chars)
        payload = {
            "context": chunked_ctx,
            "prompt": prompt[:600],
            "scaledown": {"rate": rate},
        }
        res = await self.request_json("POST", COMPRESS_URL, json_body=payload, timeout_s=timeout_s)
        data = res.get("data") if isinstance(res.get("data"), dict) else {}
        inner = data.get("results")
        if isinstance(inner, list):
            inner = inner[0] if inner else {}
        if not isinstance(inner, dict):
            inner = {}
        raw_comp = inner.get("compressed_prompt") if isinstance(inner.get("compressed_prompt"), str) else ""

        if not res.get("ok") or not raw_comp.strip():
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ok": False,
                "status": res.get("status"),
                "error": res.get("error"),
                "auth_error": bool(res.get("auth_error")),
                "text": context,
                "final_text": context,
                "guard_accepted": False,
                "raw_chars": len(context),
                "compressed_chars": len(context),
                "raw_tokens": raw_tokens,
                "compressed_tokens": raw_tokens,
                "savings_pct": 0.0,
                "wall_ms": wall_ms,
                "prechunk_meta": pre_meta,
                "dedup_meta": {"duplicates_removed": 0, "guard_accepted": False, "mode": "fallback_on_error"},
            }

        if raw_comp.strip() == chunked_ctx.strip():
            final_text = context
            dedup_meta: dict[str, Any] = {"duplicates_removed": 0, "guard_accepted": False, "mode": "backend_noop"}
        else:
            final_text, dedup_meta = dedup_with_meta(raw_comp, context, max_ratio=max_ratio_guard)

        # Hard zero-expansion guarantee
        if len(final_text) > len(context):
            final_text = context
            dedup_meta["guard_accepted"] = False

        comp_tokens = count_tokens_local(final_text)
        if comp_tokens > raw_tokens:
            final_text = context
            comp_tokens = raw_tokens
            dedup_meta["guard_accepted"] = False

        savings_pct = round(100.0 * (1.0 - comp_tokens / max(1, raw_tokens)), 2)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "status": res.get("status"),
            "error": None,
            "text": final_text,
            "final_text": final_text,
            "guard_accepted": bool(dedup_meta.get("guard_accepted")),
            "raw_chars": len(context),
            "compressed_chars": len(final_text),
            "raw_tokens": raw_tokens,
            "compressed_tokens": comp_tokens,
            "savings_pct": max(0.0, savings_pct),
            "wall_ms": wall_ms,
            "prechunk_meta": pre_meta,
            "dedup_meta": dedup_meta,
        }

    # -- 2. Rubric Classification (`POST /classify`) -------------------------

    async def classify(
        self,
        text: str | None = None,
        labels: list[dict[str, str]] = (),
        chunks: list[dict[str, str] | str] | None = None,
        multi_label: bool = True,
        *,
        threshold: float | None = None,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        """Call ``POST /classify`` (single ``text`` or auto-sliced 50-item ``chunks`` batches)."""
        label_list = list(labels)
        if not label_list:
            raise ValueError("labels must be non-empty")

        if chunks is not None:
            norm_chunks: list[dict[str, str]] = [
                {"id": str(c.get("id", idx)), "text": str(c.get("text", ""))}
                if isinstance(c, dict)
                else {"id": str(idx), "text": str(c)}
                for idx, c in enumerate(chunks)
            ]
            if not norm_chunks:
                return {
                    "ok": True,
                    "status": 200,
                    "batches_sent": 0,
                    "wall_ms": 0.0,
                    "input_tokens": 0,
                    "results": [],
                }

            all_results: list[dict[str, Any]] = []
            total_wall_ms = 0.0
            total_input_tokens = 0
            batches_sent = 0

            for start in range(0, len(norm_chunks), MAX_CLASSIFY_CHUNKS):
                batch_slice = norm_chunks[start : start + MAX_CLASSIFY_CHUNKS]
                payload: dict[str, Any] = {
                    "labels": label_list,
                    "chunks": batch_slice,
                    "multi_label": multi_label,
                }
                if threshold is not None:
                    payload["threshold"] = threshold

                res = await self.request_json("POST", CLASSIFY_URL, json_body=payload, timeout_s=timeout_s)
                batches_sent += 1
                total_wall_ms += float(res.get("wall_ms") or 0.0)
                if not res.get("ok"):
                    return {
                        "ok": False,
                        "status": res.get("status"),
                        "error": res.get("error"),
                        "auth_error": bool(res.get("auth_error")),
                        "batches_sent": batches_sent,
                        "wall_ms": round(total_wall_ms, 2),
                        "input_tokens": total_input_tokens,
                        "results": all_results,
                    }

                data = res.get("data") if isinstance(res.get("data"), dict) else {}
                total_input_tokens += int(
                    data.get("input_tokens")
                    or (data.get("usage") or {}).get("prompt_tokens")
                    or count_tokens_local(json.dumps(batch_slice) + json.dumps(label_list))
                )
                raw_items = data.get("results") if isinstance(data.get("results"), list) else []
                by_id = {str(it.get("id")): it for it in raw_items if isinstance(it, dict) and "id" in it}

                for pos, req_item in enumerate(batch_slice):
                    cid = req_item["id"]
                    it = by_id.get(cid) or (raw_items[pos] if pos < len(raw_items) and isinstance(raw_items[pos], dict) else {})
                    scores = _extract_scores_dict(it.get("scores") or it.get("predictions"))
                    top_label = it.get("top_label")
                    if not isinstance(top_label, str) or not top_label:
                        top_label = max(scores, key=scores.get) if scores else label_list[0]["name"]
                    all_results.append(
                        {
                            "id": cid,
                            "top_label": top_label,
                            "scores": scores,
                            "matched_labels": it.get("matched_labels"),
                        }
                    )

            return {
                "ok": True,
                "status": 200,
                "error": None,
                "batches_sent": batches_sent,
                "wall_ms": round(total_wall_ms, 2),
                "input_tokens": total_input_tokens,
                "results": all_results,
            }

        if text is None:
            raise ValueError("Either text or chunks must be provided to classify()")

        payload = {
            "text": text,
            "labels": label_list,
            "multi_label": multi_label,
        }
        if threshold is not None:
            payload["threshold"] = threshold

        res = await self.request_json("POST", CLASSIFY_URL, json_body=payload, timeout_s=timeout_s)
        if not res.get("ok"):
            return {
                "ok": False,
                "status": res.get("status"),
                "error": res.get("error"),
                "auth_error": bool(res.get("auth_error")),
                "wall_ms": float(res.get("wall_ms") or 0.0),
                "top_label": None,
                "scores": {},
                "input_tokens": 0,
            }

        data = res.get("data") if isinstance(res.get("data"), dict) else {}
        scores = _extract_scores_dict(data.get("scores") or data.get("predictions") or data.get("results"))
        top_label = data.get("top_label")
        if not isinstance(top_label, str) or not top_label:
            top_label = max(scores, key=scores.get) if scores else label_list[0]["name"]
        in_tok = int(
            data.get("input_tokens")
            or (data.get("usage") or {}).get("prompt_tokens")
            or count_tokens_local(text + json.dumps(label_list))
        )
        return {
            "ok": True,
            "status": res.get("status"),
            "error": None,
            "wall_ms": float(res.get("wall_ms") or 0.0),
            "top_label": top_label,
            "scores": scores,
            "reasoning": data.get("reasoning"),
            "input_tokens": in_tok,
        }

    # -- 3. Constrained Tool Calling (`toolcall-1` + `Dedup-Maj@k`) ----------

    async def _toolcall_single(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        tool_choice: Any = None,
        timeout_s: float = 40.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": "toolcall-1",
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
        }
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        res = await self.request_json("POST", CHAT_URL, json_body=payload, timeout_s=timeout_s)
        data = res.get("data") if isinstance(res.get("data"), dict) else {}
        choices = data.get("choices") if isinstance(data.get("choices"), list) else []
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        tcs = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
        tc = tcs[0] if tcs and isinstance(tcs[0], dict) else {}
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") if fn.get("arguments") is not None else "{}"
        if not isinstance(raw_args, str):
            raw_args = json.dumps(raw_args)
        try:
            args = json.loads(raw_args)
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}

        prompt_tok = int(
            usage.get("prompt_tokens")
            or count_tokens_local(json.dumps(messages) + json.dumps(tools))
        )
        comp_tok = int(usage.get("completion_tokens") or count_tokens_local(raw_args))
        return {
            "ok": bool(res.get("ok") and name),
            "status": res.get("status"),
            "error": res.get("error"),
            "auth_error": bool(res.get("auth_error")),
            "wall_ms": float(res.get("wall_ms") or 0.0),
            "tool_call_id": str(tc.get("id") or "call_0"),
            "tool_name": name,
            "raw_arguments": raw_args,
            "args": args,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
        }

    async def toolcall_quorum(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        k: int = 3,
        temperature: float = 0.6,
        mask_finish: bool = False,
        *,
        seen_action_keys: set[str] | None = None,
        cot_fields: tuple[str, ...] = DEFAULT_COT_FIELDS,
        finish_name: str = "finish",
        force_finish: bool = False,
        timeout_s: float = 40.0,
    ) -> dict[str, Any]:
        """Run ``S3`` ``Dedup-Maj@k`` quorum over ``toolcall-1`` with cyclic tool permutations."""
        sorted_tools = canonical_sort_tools(tools, finish_name=finish_name)
        if mask_finish and not force_finish:
            masked = [t for t in sorted_tools if t["function"].get("name") != finish_name]
            if masked:
                sorted_tools = masked

        if not sorted_tools:
            raise ValueError("tools must contain at least one callable tool schema")

        t0 = time.perf_counter()
        seen = seen_action_keys or set()

        if force_finish:
            single = await self._toolcall_single(
                messages,
                sorted_tools,
                temperature=0.0,
                tool_choice={"type": "function", "function": {"name": finish_name}},
                timeout_s=timeout_s,
            )
            akey, core_args, _ = normalize_action_signature(single["tool_name"], single["args"], cot_fields=cot_fields)
            single["action_key"] = akey
            single["core_args"] = core_args
            return {
                **single,
                "is_novel": akey not in seen,
                "vote_count": 1,
                "k": 1,
                "rollouts": [single],
            }

        k_eff = max(1, int(k))
        rollouts = await asyncio.gather(
            *[
                self._toolcall_single(
                    messages,
                    permute_tools_cyclic(sorted_tools, shift=i, finish_name=finish_name) if k_eff > 1 else sorted_tools,
                    temperature=temperature if k_eff > 1 else temperature,
                    timeout_s=timeout_s,
                )
                for i in range(k_eff)
            ]
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        for idx, r in enumerate(rollouts):
            akey, core_args, _ = normalize_action_signature(r["tool_name"], r["args"], cot_fields=cot_fields)
            r["rollout_index"] = idx
            r["action_key"] = akey
            r["core_args"] = core_args

        valid = [r for r in rollouts if r["ok"]]
        if not valid:
            first = rollouts[0]
            return {
                **first,
                "is_novel": False,
                "vote_count": 0,
                "k": k_eff,
                "wall_ms": wall_ms,
                "prompt_tokens": sum(r["prompt_tokens"] for r in rollouts),
                "completion_tokens": sum(r["completion_tokens"] for r in rollouts),
                "rollouts": rollouts,
            }

        fin_cands = [r for r in valid if r["tool_name"] == finish_name]
        non_fin = [r for r in valid if r["tool_name"] != finish_name]

        if not non_fin or len(fin_cands) > len(valid) / 2.0:
            chosen = _pick_medoid_finish(fin_cands) if fin_cands else valid[0]
            vote_count = len(fin_cands) if fin_cands else 1
        else:
            action_counts = Counter(r["action_key"] for r in non_fin)
            tool_counts = Counter(r["tool_name"] for r in non_fin)
            chosen = max(
                non_fin,
                key=lambda r: (
                    0 if r["action_key"] in seen else 1,
                    action_counts[r["action_key"]],
                    tool_counts[r["tool_name"]],
                    -int(r["rollout_index"]),
                ),
            )
            vote_count = action_counts[chosen["action_key"]]

        return {
            "ok": True,
            "status": chosen["status"],
            "error": None,
            "auth_error": False,
            "wall_ms": wall_ms,
            "tool_call_id": chosen["tool_call_id"],
            "tool_name": chosen["tool_name"],
            "raw_arguments": chosen["raw_arguments"],
            "args": chosen["args"],
            "core_args": chosen["core_args"],
            "action_key": chosen["action_key"],
            "is_novel": chosen["action_key"] not in seen,
            "vote_count": vote_count,
            "k": k_eff,
            "prompt_tokens": sum(r["prompt_tokens"] for r in rollouts),
            "completion_tokens": sum(r["completion_tokens"] for r in rollouts),
            "rollouts": [
                {
                    "rollout_index": r["rollout_index"],
                    "ok": r["ok"],
                    "tool_name": r["tool_name"],
                    "action_key": r["action_key"],
                    "wall_ms": r["wall_ms"],
                    "prompt_tokens": r["prompt_tokens"],
                }
                for r in rollouts
            ],
        }
