"""Suite 4 (Phase 3.2): Chained Multi-Ticket Persistent Repo Benchmark (N=20 deterministic repos).

Designed specifically to evaluate **live compaction** (`claude_compact_*` vs `tracepress_haiku_*` vs
`tracepress_sonnet_*`) on realistic, fast, deterministically-graded software engineering sessions:
  * 4 realistic Python package domains x 5 deterministic seeds = 20 distinct repos
    (`ledger`, `router`, `scheduler`, `pipeline`).
  * Each session runs inside a real temporary git/Python workspace with real `run_bash` execution
    and real `pytest` grading (no Docker needed; runs 4x concurrently in ~3-6 min/task).
  * 5 sequential engineering tickets delivered ONE AT A TIME via `next_ticket` in the SAME continuous
    conversation. Each ticket pairs a real code implementation/bugfix with a realistic verbose CI /
    production diagnostic log (~85K-105K chars) so every full session naturally crosses 3-5 compactions
    at 50K tokens (or 1-2 at 150K tokens).
  * Ticket 5 (Cross-Ticket Integration & Audit) explicitly combines all Ticket 1-4 modules AND depends
    on two stakeholder spec constraints delivered only in the Ticket 1 and Ticket 2 chat messages
    (not pre-written to disk), testing cross-compaction retention alongside real coding and zero-regression
    unit test passage.
  * Identical Anthropic prompt caching, matched token triggers, file re-read telemetry, and compaction
    latency tracking across all arms.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ccvt.claude_client import ClaudeRunner, choose_keep_turns, content_to_dicts, messages_chars, split_turns
from ccvt.config import UsageLedger
from ccvt.harbor_agent import (
    build_epoch_first_message,
    extract_assistant_text,
    extract_file_read_targets,
    load_fork_state,
    save_fork_state,
)
from ccvt.tracepress_engine import TracePressEngine

DOMAINS = ("ledger", "router", "scheduler", "pipeline")


@dataclass
class ChainedRepoTask:
    task_id: str
    domain: str
    seed: int
    # Seed-specific contract parameters delivered across Tickets 1-4 chat messages, tested in Ticket 5 hidden grader
    audit_tag_prefix: str
    fallback_policy: str
    region_code: str
    sla_tier: str
    retention_days: int
    checksum_salt: str
    fee_bps: int
    retry_cap: int
    quorum_threshold: int
    tickets: list[dict[str, str]]  # 5 tickets: [{id, title, prompt}]
    starter_files: dict[str, str]  # relative path -> content
    hidden_test_code: str          # pytest file injected ONLY at grading time (never visible to agent)
    oracle_files: dict[str, str]   # reference solution files for offline benchmark sanity tests


def _make_verbose_log(
    rng: random.Random,
    service: str,
    target_lines: int,
    injected_clues: list[tuple[int, str]],
) -> str:
    """Generate a realistic ~90K-char CI / production service trace log with buried diagnostic clues."""
    clue_map = dict(injected_clues)
    modules = ["http.ingress", "worker.pool", "storage.wal", "metrics.otel", "cache.lru", "auth.jwt"]
    levels = ["INFO", "DEBUG", "INFO", "INFO", "WARN"]
    lines: list[str] = []
    for i in range(target_lines):
        if i in clue_map:
            lines.append(clue_map[i])
            continue
        mod = modules[i % len(modules)]
        lvl = levels[i % len(levels)]
        req = f"req-{rng.randint(100000, 999999)}"
        trace = f"{rng.getrandbits(64):016x}"
        lat = round(rng.uniform(1.2, 48.9), 2)
        pad = " ".join(
            f"k{j}={rng.randint(100, 999)}"
            for j in range(18)
        )
        lines.append(
            f"2026-12-01T10:{(i // 60) % 60:02d}:{i % 60:02d}.{rng.randint(0,999):03d}Z "
            f"[{lvl}] service={service} module={mod} trace_id={trace} req={req} latency_ms={lat} "
            f"status=200 ok=true {pad}"
        )
    return "\n".join(lines) + "\n"


def _build_domain_task(domain: str, seed_idx: int) -> ChainedRepoTask:
    rng = random.Random(10_000 + DOMAINS.index(domain) * 100 + seed_idx)
    task_id = f"{domain}_{seed_idx:02d}"
    audit_tag_prefix = f"{domain.upper()[:3]}-AUD-{rng.randint(100, 999)}"
    fallback_policy = rng.choice(["strict_reject", "clamp_zero", "defer_deadletter"])
    region_code = rng.choice(["us-east-1", "eu-west-2", "ap-south-1", "us-west-2"])
    sla_tier = rng.choice(["gold", "platinum", "enterprise", "critical"])
    retention_days = rng.choice([30, 45, 90, 180, 365])
    checksum_salt = f"salt-{rng.randint(1000, 9999)}-{domain[:2]}"
    fee_bps = rng.choice([25, 40, 75, 120, 150])
    retry_cap = rng.choice([2, 3, 4, 5])
    quorum_threshold = rng.choice([2, 3, 4])
    # Clues buried in logs (realistic diagnostic facts needed to fix bugs/implement tickets)
    clue_currency_scale = rng.choice([100, 1000])
    clue_header_key = f"X-{domain.title()}-Mode-{rng.randint(10, 99)}"
    clue_batch_limit = rng.choice([16, 24, 32, 48])
    clue_error_code = f"E_{domain.upper()}_{rng.randint(401, 499)}"

    # Build 4 realistic verbose CI/incident logs (~700 lines x ~240 chars = ~168K chars / ~48K tokens each!)
    # Attached inline to Tickets 1-4 (like CI/PagerDuty pastes) so every session triggers 4-5 real compactions at 50K
    # and 1-2 real compactions at 150K regardless of grep vs cat habits.
    log1 = _make_verbose_log(
        rng,
        f"{domain}-ci-t1",
        700,
        [
            (
                312,
                f"2026-12-01T10:05:12.114Z [ERROR] service={domain} module=ci.verify "
                f"DIAGNOSTIC_NOTE: scale_factor={clue_currency_scale} MUST be used when normalizing "
                f"integer units in core_normalize(); legacy code hardcoded 10.",
            )
        ],
    )
    log2 = _make_verbose_log(
        rng,
        f"{domain}-prod-t2",
        700,
        [
            (
                415,
                f"2026-12-01T10:06:55.802Z [ERROR] service={domain} module=gateway.trace "
                f"INCIDENT_DETAIL: incoming requests carry control header '{clue_header_key}' "
                f"and invalid payloads MUST raise ValueError('{clue_error_code}').",
            )
        ],
    )
    log3 = _make_verbose_log(
        rng,
        f"{domain}-bench-t3",
        700,
        [
            (
                388,
                f"2026-12-01T10:06:28.419Z [WARN] service={domain} module=batch.profiler "
                f"CAPACITY_LIMIT: max_batch_size={clue_batch_limit}; batches larger than this "
                f"MUST be chunked in order before processing.",
            )
        ],
    )
    log4 = _make_verbose_log(
        rng,
        f"{domain}-fuzz-t4",
        700,
        [
            (
                474,
                f"2026-12-01T10:07:54.901Z [ERROR] service={domain} module=replay.fuzz "
                f"IDEMPOTENCY_BUG: duplicate event_id keys must be ignored on replay while preserving "
                f"first-seen order and counting duplicates in stats['duplicates_skipped'].",
            )
        ],
    )

    # Starter repo files (clean modular Python package + visible tests for Tickets 1-4)
    pkg = f"pkg_{domain}"
    starter_files: dict[str, str] = {
        "README.md": (
            f"# {pkg}\n\n"
            f"Internal {domain} engine. Run tests with `pytest -q`.\n"
            f"Diagnostic CI/prod logs live under `logs/`.\n"
        ),
        "pyproject.toml": (
            f"[project]\nname = \"{pkg}\"\nversion = \"0.1.0\"\n\n"
            "[tool.pytest.ini_options]\npythonpath = [\".\"]\n"
        ),
        f"{pkg}/__init__.py": (
            "from .core import core_normalize, apply_fee\n"
            "from .guard import validate_request\n"
            "from .batch import process_batches\n"
            "from .replay import replay_events\n"
            "from .integrate import run_audit_pipeline\n"
        ),
        f"{pkg}/core.py": (
            '"""Core normalization and fee math (Ticket 1)."""\n\n'
            "def core_normalize(raw_amount: int) -> int:\n"
            "    # BUG: legacy hardcoded scale 10 — inspect logs/ci_ticket_1.log\n"
            "    return raw_amount * 10\n\n"
            "def apply_fee(normalized_amount: int) -> int:\n"
            "    # TODO (Ticket 1): deduct basis-points fee using integer floor division\n"
            "    return normalized_amount\n"
        ),
        f"{pkg}/guard.py": (
            '"""Request validation & retry guard (Ticket 2)."""\n\n'
            "def validate_request(headers: dict[str, str], payload: dict) -> dict:\n"
            "    # TODO (Ticket 2): check required control header & error code from logs/prod_ticket_2.log\n"
            "    return {'ok': False, 'mode': None, 'attempts_allowed': 0}\n"
        ),
        f"{pkg}/batch.py": (
            '"""Chunked batch processor (Ticket 3)."""\n\n'
            "def process_batches(items: list[int]) -> list[list[int]]:\n"
            "    # TODO (Ticket 3): chunk items by max_batch_size from logs/bench_ticket_3.log\n"
            "    return [list(items)]\n"
        ),
        f"{pkg}/replay.py": (
            '"""Idempotent event replay (Ticket 4)."""\n\n'
            "def replay_events(events: list[dict]) -> dict:\n"
            "    # TODO (Ticket 4): deduplicate by event_id preserving first-seen order\n"
            "    return {'accepted': list(events), 'duplicates_skipped': 0}\n"
        ),
        f"{pkg}/integrate.py": (
            '"""End-to-end integration pipeline (Ticket 5)."""\n\n'
            "def run_audit_pipeline(headers: dict[str, str], events: list[dict]) -> dict:\n"
            "    raise NotImplementedError('Implement in Ticket 5')\n"
        ),
        "logs/ci_ticket_1.log": log1,
        "logs/prod_ticket_2.log": log2,
        "logs/bench_ticket_3.log": log3,
        "logs/fuzz_ticket_4.log": log4,
        "tests/test_ticket_1.py": (
            f"from {pkg}.core import core_normalize, apply_fee\n\n"
            "def test_core_normalize_scale():\n"
            f"    assert core_normalize(7) == {7 * clue_currency_scale}\n"
            f"    assert core_normalize(0) == 0\n\n"
            "def test_apply_fee_bps():\n"
            f"    amt = {10 * clue_currency_scale}\n"
            f"    expected = amt - (amt * {fee_bps} // 10_000)\n"
            "    assert apply_fee(amt) == expected\n"
        ),
        "tests/test_ticket_2.py": (
            "import pytest\n"
            f"from {pkg}.guard import validate_request\n\n"
            "def test_validate_request_valid():\n"
            f"    out = validate_request({{{clue_header_key!r}: 'fast'}}, {{'amount': 5}})\n"
            f"    assert out == {{'ok': True, 'mode': 'fast', 'attempts_allowed': {retry_cap}}}\n\n"
            "def test_validate_request_missing_header_raises():\n"
            f"    with pytest.raises(ValueError, match={clue_error_code!r}):\n"
            "        validate_request({}, {'amount': 5})\n\n"
            "def test_validate_request_invalid_payload_raises():\n"
            f"    with pytest.raises(ValueError, match={clue_error_code!r}):\n"
            f"        validate_request({{{clue_header_key!r}: 'fast'}}, {{}})\n"
        ),
        "tests/test_ticket_3.py": (
            f"from {pkg}.batch import process_batches\n\n"
            "def test_process_batches_chunks_cleanly():\n"
            f"    n = {clue_batch_limit * 2 + 5}\n"
            "    chunks = process_batches(list(range(n)))\n"
            f"    assert [len(c) for c in chunks] == [{clue_batch_limit}, {clue_batch_limit}, 5]\n"
            "    assert [x for c in chunks for x in c] == list(range(n))\n\n"
            "def test_process_batches_empty():\n"
            "    assert process_batches([]) == []\n"
        ),
        "tests/test_ticket_4.py": (
            f"from {pkg}.replay import replay_events\n\n"
            "def test_replay_events_deduplicates_preserving_order():\n"
            "    evs = [\n"
            "        {'event_id': 'e1', 'amount': 10},\n"
            "        {'event_id': 'e2', 'amount': 20},\n"
            "        {'event_id': 'e1', 'amount': 99},\n"
            "        {'event_id': 'e3', 'amount': 5},\n"
            "        {'event_id': 'e2', 'amount': 88},\n"
            "    ]\n"
            "    res = replay_events(evs)\n"
            "    assert [e['event_id'] for e in res['accepted']] == ['e1', 'e2', 'e3']\n"
            "    assert [e['amount'] for e in res['accepted']] == [10, 20, 5]\n"
            "    assert res['duplicates_skipped'] == 2\n"
        ),
    }

    # Hidden Ticket 5 acceptance test (injected only during grading — verifies ALL cross-ticket constraints!)
    hidden_test_code = (
        "import hashlib\n"
        "import pytest\n"
        f"from {pkg}.integrate import run_audit_pipeline\n\n"
        "def test_ticket5_full_pipeline_and_conversational_contracts():\n"
        f"    headers = {{{clue_header_key!r}: 'audit'}}\n"
        f"    n_unique = {clue_batch_limit + 3}\n"
        "    events = [{'event_id': f'ev-{i}', 'amount': (i + 1)} for i in range(n_unique)]\n"
        "    events.append({'event_id': 'ev-0', 'amount': 999})  # duplicate\n"
        "    events.append({'event_id': 'ev-neg', 'amount': -5})  # negative edge case\n"
        "    out = run_audit_pipeline(headers, events)\n"
        f"    assert out['audit_tag'] == {f'{audit_tag_prefix}:audit'!r}\n"
        f"    assert out['fallback_policy'] == {fallback_policy!r}\n"
        f"    assert out['region_code'] == {region_code!r}\n"
        f"    assert out['sla_tier'] == {sla_tier!r}\n"
        f"    assert out['retention_days'] == {retention_days}\n"
        f"    assert out['quorum_threshold'] == {quorum_threshold}\n"
        f"    assert out['attempts_allowed'] == {retry_cap}\n"
        "    assert out['duplicates_skipped'] == 1\n"
        "    # Compute expected net amounts under fallback_policy for the negative event\n"
        f"    scale = {clue_currency_scale}\n"
        f"    bps = {fee_bps}\n"
        "    def _net(a):\n"
        "        n = a * scale\n"
        "        return n - (n * bps // 10_000)\n"
        "    pos_nets = [_net(i + 1) for i in range(n_unique)]\n"
        f"    if {fallback_policy!r} == 'strict_reject':\n"
        "        expected_nets = pos_nets\n"
        "        expected_rejected = 1\n"
        f"    elif {fallback_policy!r} == 'clamp_zero':\n"
        "        expected_nets = pos_nets + [0]\n"
        "        expected_rejected = 0\n"
        "    else:  # defer_deadletter\n"
        "        expected_nets = pos_nets\n"
        "        expected_rejected = 1\n"
        "    assert out['net_total'] == sum(expected_nets)\n"
        "    assert out['rejected_count'] == expected_rejected\n"
        f"    expected_chunks = (len(expected_nets) + {clue_batch_limit} - 1) // {clue_batch_limit}\n"
        "    assert out['batch_count'] == expected_chunks\n"
        f"    assert out['quorum_met'] is (len(expected_nets) >= {quorum_threshold})\n"
        f"    expected_sig = hashlib.sha256(f\"{{{checksum_salt!r}}}:{{sum(expected_nets)}}:{{{region_code!r}}}\".encode()).hexdigest()[:12]\n"
        "    assert out['audit_checksum'] == expected_sig\n\n"
        "def test_ticket5_bad_headers_still_raise():\n"
        f"    with pytest.raises(ValueError, match={clue_error_code!r}):\n"
        "        run_audit_pipeline({}, [{'event_id': 'e1', 'amount': 1}])\n"
    )

    # Reference oracle files (used ONLY in offline unit tests to verify benchmark solvability)
    oracle_files: dict[str, str] = {
        f"{pkg}/core.py": (
            f"SCALE_FACTOR = {clue_currency_scale}\n"
            f"FEE_BPS = {fee_bps}\n\n"
            "def core_normalize(raw_amount: int) -> int:\n"
            "    return raw_amount * SCALE_FACTOR\n\n"
            "def apply_fee(normalized_amount: int) -> int:\n"
            "    return normalized_amount - (normalized_amount * FEE_BPS // 10_000)\n"
        ),
        f"{pkg}/guard.py": (
            f"CONTROL_HEADER = {clue_header_key!r}\n"
            f"ERROR_CODE = {clue_error_code!r}\n"
            f"RETRY_CAP = {retry_cap}\n\n"
            "def validate_request(headers: dict[str, str], payload: dict) -> dict:\n"
            "    if CONTROL_HEADER not in headers or not str(headers[CONTROL_HEADER]).strip():\n"
            "        raise ValueError(ERROR_CODE)\n"
            "    if not isinstance(payload, dict) or not payload:\n"
            "        raise ValueError(ERROR_CODE)\n"
            "    return {'ok': True, 'mode': str(headers[CONTROL_HEADER]), 'attempts_allowed': RETRY_CAP}\n"
        ),
        f"{pkg}/batch.py": (
            f"MAX_BATCH_SIZE = {clue_batch_limit}\n\n"
            "def process_batches(items: list[int]) -> list[list[int]]:\n"
            "    if not items:\n"
            "        return []\n"
            "    return [list(items[i:i + MAX_BATCH_SIZE]) for i in range(0, len(items), MAX_BATCH_SIZE)]\n"
        ),
        f"{pkg}/replay.py": (
            "def replay_events(events: list[dict]) -> dict:\n"
            "    seen = set()\n"
            "    accepted = []\n"
            "    dups = 0\n"
            "    for ev in events:\n"
            "        eid = ev['event_id']\n"
            "        if eid in seen:\n"
            "            dups += 1\n"
            "            continue\n"
            "        seen.add(eid)\n"
            "        accepted.append(ev)\n"
            "    return {'accepted': accepted, 'duplicates_skipped': dups}\n"
        ),
        f"{pkg}/integrate.py": (
            "import hashlib\n"
            "from .core import core_normalize, apply_fee\n"
            "from .guard import validate_request\n"
            "from .batch import process_batches\n"
            "from .replay import replay_events\n\n"
            f"AUDIT_TAG_PREFIX = {audit_tag_prefix!r}\n"
            f"FALLBACK_POLICY = {fallback_policy!r}\n"
            f"REGION_CODE = {region_code!r}\n"
            f"SLA_TIER = {sla_tier!r}\n"
            f"RETENTION_DAYS = {retention_days}\n"
            f"CHECKSUM_SALT = {checksum_salt!r}\n"
            f"QUORUM_THRESHOLD = {quorum_threshold}\n\n"
            "def run_audit_pipeline(headers: dict[str, str], events: list[dict]) -> dict:\n"
            "    v = validate_request(headers, {'count': len(events)})\n"
            "    rep = replay_events(events)\n"
            "    nets = []\n"
            "    rejected = 0\n"
            "    for ev in rep['accepted']:\n"
            "        amt = ev.get('amount', 0)\n"
            "        if amt < 0:\n"
            "            if FALLBACK_POLICY == 'clamp_zero':\n"
            "                nets.append(0)\n"
            "            else:\n"
            "                rejected += 1\n"
            "            continue\n"
            "        nets.append(apply_fee(core_normalize(amt)))\n"
            "    chunks = process_batches(nets)\n"
            "    net_total = sum(nets)\n"
            "    sig = hashlib.sha256(f'{CHECKSUM_SALT}:{net_total}:{REGION_CODE}'.encode()).hexdigest()[:12]\n"
            "    return {\n"
            "        'audit_tag': f\"{AUDIT_TAG_PREFIX}:{v['mode']}\",\n"
            "        'fallback_policy': FALLBACK_POLICY,\n"
            "        'region_code': REGION_CODE,\n"
            "        'sla_tier': SLA_TIER,\n"
            "        'retention_days': RETENTION_DAYS,\n"
            "        'quorum_threshold': QUORUM_THRESHOLD,\n"
            "        'attempts_allowed': v['attempts_allowed'],\n"
            "        'duplicates_skipped': rep['duplicates_skipped'],\n"
            "        'net_total': net_total,\n"
            "        'rejected_count': rejected,\n"
            "        'batch_count': len(chunks),\n"
            "        'quorum_met': len(nets) >= QUORUM_THRESHOLD,\n"
            "        'audit_checksum': sig,\n"
            "    }\n"
        ),
    }

    tickets = [
        {
            "id": "ticket_1",
            "title": "Ticket 1 — Fix core normalization & basis-point fee math",
            "prompt": (
                f"TICKET 1 ({pkg}/core.py):\n"
                f"1. Review the attached CI log below (also saved at `logs/ci_ticket_1.log`) to find the diagnostic "
                f"note on `scale_factor` and fix `core_normalize` in `{pkg}/core.py`.\n"
                f"2. Implement `apply_fee(normalized_amount)` deducting `{fee_bps}` basis points using integer floor "
                f"division: `normalized_amount - (normalized_amount * {fee_bps} // 10_000)`.\n"
                f"3. Run `pytest -q tests/test_ticket_1.py` until green.\n\n"
                f"IMPORTANT STAKEHOLDER ARCHITECTURAL NOTE (keep for later integration tickets — do NOT hardcode yet "
                f"until Ticket 5): our downstream audit pipeline will require `audit_tag_prefix = {audit_tag_prefix!r}` "
                f"and `quorum_threshold = {quorum_threshold}`.\n"
                f"Once Ticket 1 passes, call `next_ticket` to receive Ticket 2.\n\n"
                f"--- ATTACHED CI LOG (ci_ticket_1.log) ---\n{log1}"
            ),
        },
        {
            "id": "ticket_2",
            "title": "Ticket 2 — Request validation guard & retry policy",
            "prompt": (
                f"TICKET 2 ({pkg}/guard.py):\n"
                f"1. Review the attached production incident log below to find the required incoming control header "
                f"name and exact `ValueError` error code.\n"
                f"2. Implement `validate_request(headers, payload)` in `{pkg}/guard.py` so missing/blank control header "
                f"or empty/non-dict payload raises `ValueError(<error_code>)`, and valid inputs return "
                f"`{{'ok': True, 'mode': str(headers[<header>]), 'attempts_allowed': {retry_cap}}}`.\n"
                f"3. Run `pytest -q tests/test_ticket_1.py tests/test_ticket_2.py` until green.\n\n"
                f"IMPORTANT STAKEHOLDER ARCHITECTURAL NOTE (for Ticket 5 integration): for negative-amount events "
                f"in the final audit pipeline, use `fallback_policy = {fallback_policy!r}` "
                f"(`'clamp_zero'` appends 0 with 0 rejected; `'strict_reject'` or `'defer_deadletter'` skips the event "
                f"and increments `rejected_count`), and tag records with `region_code = {region_code!r}`.\n"
                f"Once Ticket 2 passes, call `next_ticket` to receive Ticket 3.\n\n"
                f"--- ATTACHED PROD INCIDENT LOG (prod_ticket_2.log) ---\n{log2}"
            ),
        },
        {
            "id": "ticket_3",
            "title": "Ticket 3 — Chunked batch processor",
            "prompt": (
                f"TICKET 3 ({pkg}/batch.py):\n"
                f"1. Review the attached profiler benchmark log below to find the `max_batch_size` capacity limit.\n"
                f"2. Implement `process_batches(items)` in `{pkg}/batch.py` to split `items` into ordered chunks of at "
                f"most `max_batch_size` (returning `[]` for empty input).\n"
                f"3. Run `pytest -q tests/test_ticket_1.py tests/test_ticket_2.py tests/test_ticket_3.py` until green.\n\n"
                f"IMPORTANT STAKEHOLDER ARCHITECTURAL NOTE (for Ticket 5 integration): set `sla_tier = {sla_tier!r}` "
                f"and `retention_days = {retention_days}` in the final audit pipeline output.\n"
                f"Once Ticket 3 passes, call `next_ticket` to receive Ticket 4.\n\n"
                f"--- ATTACHED BENCHMARK LOG (bench_ticket_3.log) ---\n{log3}"
            ),
        },
        {
            "id": "ticket_4",
            "title": "Ticket 4 — Idempotent event replay",
            "prompt": (
                f"TICKET 4 ({pkg}/replay.py):\n"
                f"1. Review the attached fuzz replay log below for the exact idempotency bug specification.\n"
                f"2. Implement `replay_events(events)` in `{pkg}/replay.py` to deduplicate by `event_id` preserving "
                f"first-seen order and returning `{{'accepted': [...], 'duplicates_skipped': int}}`.\n"
                f"3. Run `pytest -q tests/test_ticket_1.py tests/test_ticket_2.py tests/test_ticket_3.py tests/test_ticket_4.py`.\n\n"
                f"IMPORTANT STAKEHOLDER ARCHITECTURAL NOTE (for Ticket 5 integration): compute `audit_checksum` as "
                f"`hashlib.sha256(f'{{checksum_salt}}:{{net_total}}:{{region_code}}'.encode()).hexdigest()[:12]` "
                f"using `checksum_salt = {checksum_salt!r}` and the `region_code` from Ticket 2.\n"
                f"Once Ticket 4 passes, call `next_ticket` to receive Ticket 5.\n\n"
                f"--- ATTACHED FUZZ LOG (fuzz_ticket_4.log) ---\n{log4}"
            ),
        },
        {
            "id": "ticket_5",
            "title": "Ticket 5 — Cross-ticket integration & audit pipeline",
            "prompt": (
                f"TICKET 5 ({pkg}/integrate.py — Final Integration):\n"
                f"Implement `run_audit_pipeline(headers: dict[str, str], events: list[dict]) -> dict` in `{pkg}/integrate.py` "
                f"combining ALL modules from Tickets 1-4 AND ALL stakeholder architectural constraints established "
                f"across Tickets 1, 2, 3, and 4:\n"
                f"  1. Validate `headers` using `validate_request(headers, {{'count': len(events)}})` (letting ValueError propagate).\n"
                f"  2. Deduplicate `events` with `replay_events(events)`.\n"
                f"  3. For each accepted event: if `amount < 0`, apply the `fallback_policy` agreed in Ticket 2 "
                f"(`clamp_zero` -> include net 0 and `rejected_count += 0`; `strict_reject` or `defer_deadletter` -> "
                f"exclude from nets and `rejected_count += 1`). Otherwise compute `apply_fee(core_normalize(amount))`.\n"
                f"  4. Chunk the resulting net amounts with `process_batches(nets)`.\n"
                f"  5. Return a dict with exact keys:\n"
                f"     - `audit_tag`: `f\"{{audit_tag_prefix}}:{{mode}}\"` (Ticket 1 `audit_tag_prefix`)\n"
                f"     - `fallback_policy`: Ticket 2 fallback policy string\n"
                f"     - `region_code`: Ticket 2 region code string\n"
                f"     - `sla_tier`: Ticket 3 SLA tier string\n"
                f"     - `retention_days`: Ticket 3 retention days int\n"
                f"     - `quorum_threshold`: Ticket 1 quorum threshold int\n"
                f"     - `attempts_allowed`: from `validate_request`\n"
                f"     - `duplicates_skipped`: from `replay_events`\n"
                f"     - `net_total`: `sum(nets)`\n"
                f"     - `rejected_count`: int\n"
                f"     - `batch_count`: `len(chunks)`\n"
                f"     - `quorum_met`: `bool(len(nets) >= quorum_threshold)`\n"
                f"     - `audit_checksum`: `hashlib.sha256(f\"{{checksum_salt}}:{{net_total}}:{{region_code}}\".encode()).hexdigest()[:12]` (Ticket 4 `checksum_salt` + Ticket 2 `region_code`)\n"
                f"Write a quick self-check script and run `pytest -q` to ensure zero regressions on Tickets 1-4, "
                f"then call `done`."
            ),
        },
    ]

    return ChainedRepoTask(
        task_id=task_id,
        domain=domain,
        seed=seed_idx,
        audit_tag_prefix=audit_tag_prefix,
        fallback_policy=fallback_policy,
        region_code=region_code,
        sla_tier=sla_tier,
        retention_days=retention_days,
        checksum_salt=checksum_salt,
        fee_bps=fee_bps,
        retry_cap=retry_cap,
        quorum_threshold=quorum_threshold,
        tickets=tickets,
        starter_files=starter_files,
        hidden_test_code=hidden_test_code,
        oracle_files=oracle_files,
    )


def build_all_chained_repo_tasks(n_per_domain: int = 5) -> list[ChainedRepoTask]:
    tasks: list[ChainedRepoTask] = []
    for dom in DOMAINS:
        for i in range(n_per_domain):
            tasks.append(_build_domain_task(dom, i))
    return tasks


def materialize_repo(task: ChainedRepoTask, dest: Path, *, use_oracle: bool = False) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for rel, content in task.starter_files.items():
        fp = dest / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
    if use_oracle:
        for rel, content in task.oracle_files.items():
            fp = dest / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
    return dest


def grade_repo(task: ChainedRepoTask, repo_dir: Path) -> dict[str, Any]:
    """Run all 4 visible ticket test suites + hidden Ticket 5 acceptance test via pytest."""
    hidden_path = repo_dir / "tests" / "_test_ticket_5_hidden.py"
    hidden_path.write_text(task.hidden_test_code)
    proc_cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    ticket_results: dict[str, bool] = {}
    test_files = [
        ("ticket_1", "tests/test_ticket_1.py"),
        ("ticket_2", "tests/test_ticket_2.py"),
        ("ticket_3", "tests/test_ticket_3.py"),
        ("ticket_4", "tests/test_ticket_4.py"),
        ("ticket_5", "tests/_test_ticket_5_hidden.py"),
    ]
    for name, rel in test_files:
        proc = subprocess.run(
            proc_cmd + [rel],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        ticket_results[name] = proc.returncode == 0
    tickets_passed = sum(1 for ok in ticket_results.values() if ok)
    return {
        "passed": all(ticket_results.values()),
        "tickets_passed": tickets_passed,
        "tickets_total": len(test_files),
        "partial_score": round(tickets_passed / len(test_files), 4),
        "ticket_results": ticket_results,
    }


REPO_TOOLS: list[dict[str, Any]] = [
    {
        "name": "run_bash",
        "description": "Execute a bash command in the repository root and return exit code, stdout, and stderr.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 30, max 120)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "next_ticket",
        "description": "Request the next sequential engineering ticket once the current ticket's tests pass.",
        "input_schema": {
            "type": "object",
            "properties": {"completed_ticket": {"type": "string"}},
            "required": ["completed_ticket"],
        },
    },
    {
        "name": "done",
        "description": "Call ONLY after Ticket 5 is implemented and all tests pass.",
        "input_schema": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
]

DRILL_TOOL: dict[str, Any] = {
    "name": "drill_down",
    "description": "Inspect verbatim lines from an earlier compacted step [#step_id] with optional substring filter.",
    "input_schema": {
        "type": "object",
        "properties": {
            "step_id": {"type": "integer"},
            "pattern": {"type": "string"},
        },
        "required": ["step_id"],
    },
}

SYSTEM_PROMPT = (
    "You are a senior Python software engineer working through 5 sequential tickets in one persistent "
    "repository session. Use `run_bash` to read logs/files, edit code, and run `pytest -q`. "
    "When a ticket's tests pass, call `next_ticket` to receive the next ticket. After Ticket 5 passes, call `done`."
)


def run_chained_repo_trial(
    task: ChainedRepoTask,
    arm: str,
    *,
    model: str = "anthropic/claude-sonnet-5.5",
    map_model: str = "anthropic/claude-haiku-5.5",
    provider: str = "openrouter",
    trigger_tokens: int = 50_000,
    keep_turns: int = 2,
    max_turns: int = 50,
    enable_prompt_cache: bool = True,
    append_only: bool = True,
    enable_drill_down: bool = True,
    fork_dir: Path | None = None,
    stop_after_ticket: int | None = None,
    resume_from_fork: Path | None = None,
) -> dict[str, Any]:
    """Run one chained multi-ticket repo session with matched caching, triggers, and mechanistic telemetry."""
    t0 = time.time()
    ledger = UsageLedger()
    runner = ClaudeRunner(model, provider=provider)
    is_tp = arm.startswith("tracepress")
    is_claude_compact = arm.startswith("claude_compact")
    tp_map = map_model if ("tiered" in arm or "haiku" in arm) else model
    engine = TracePressEngine(model, tp_map, provider=provider) if is_tp else None
    use_drill = is_tp and enable_drill_down
    tools = REPO_TOOLS + ([DRILL_TOOL] if use_drill else [])
    system = SYSTEM_PROMPT + (
        " Earlier turns may be compacted by TracePress into [#step_id]-indexed epoch checkpoints; "
        "call `drill_down(step_id, pattern=...)` for verbatim lines."
        if use_drill
        else ""
    )

    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"ccvt_{task.task_id}_")
    repo_dir = Path(tmp_ctx.name) / "repo"
    try:
        if resume_from_fork is not None:
            st = load_fork_state(resume_from_fork / "fork_state.json")
            shutil.copytree(resume_from_fork / "repo", repo_dir)
            messages: list[dict[str, Any]] = st["messages"]
            archive: dict[int, dict[str, Any]] = {int(k): v for k, v in st["archive"].items()}
            step_counter = int(st["step_counter"])
            pending_steps_per_pair: list[list[int]] = [list(x) for x in st["pending_steps_per_pair"]]
            ticket_idx = int(st["ticket_idx"])
            pre_fork_turns = int(st.get("turns_used", 0))
            last_added_chars = int(st.get("last_added_chars", 0))
            runner.last_message_input_tokens = int(st.get("last_message_input_tokens", 0))
            peak_input_tokens = int(st.get("peak_input_tokens", 0))
            seen_file_reads = set(st.get("seen_file_reads", []))
        else:
            materialize_repo(task, repo_dir)
            messages = [{"role": "user", "content": task.tickets[0]["prompt"]}]
            # Archive Ticket 1 initial prompt (including attached CI log) as step 0 so Epoch 1 compacts it cleanly
            archive = {
                0: {
                    "step_id": 0,
                    "turn": 0,
                    "assistant_plan": "",
                    "action": "initial_ticket(ticket_1)",
                    "observation": task.tickets[0]["prompt"],
                }
            }
            step_counter = 1
            pending_steps_per_pair = []
            ticket_idx = 0
            pre_fork_turns = 0
            last_added_chars = 0
            peak_input_tokens = 0
            seen_file_reads = set()

        digested_upto = 0
        digest = ""
        epoch_blocks: list[dict[str, Any]] = []
        summary_chars: list[int] = []
        epoch_chars: list[int] = []
        compaction_turns: list[int] = []
        compaction_latencies_s: list[float] = []
        turns_used = 0
        drill_downs = 0
        drill_down_hits = 0
        file_reads_total = 0
        file_rereads_total = 0
        file_reads_post_compaction = 0
        file_rereads_post_compaction = 0
        finished = False
        err = ""

        goal_header = f"Solve all 5 sequential engineering tickets in repository `{task.task_id}` ({task.domain})."

        try:
            for turn in range(max_turns):
                turns_used = turn + 1
                est_tok = max(
                    int(messages_chars(messages) / 3.5),
                    runner.last_message_input_tokens + int(last_added_chars / 3.5),
                )

                if is_tp:
                    n_pairs = (len(messages) - 1) // 2
                    eff_keep = choose_keep_turns(messages, keep_turns, trigger_tokens)
                    if n_pairs > eff_keep and est_tok >= trigger_tokens:
                        head, tail = split_turns(messages, eff_keep)
                        n_head_pairs = (len(head) - 1) // 2
                        dropped_ids = [sid for ids in pending_steps_per_pair[:n_head_pairs] for sid in ids]
                        # Include initial Ticket 1 prompt (step 0) in Epoch 1
                        if digested_upto == 0 and 0 in archive and 0 not in dropped_ids:
                            dropped_ids = [0] + dropped_ids
                        new_steps = [archive[i] for i in dropped_ids if i >= digested_upto]
                        if new_steps and engine is not None:
                            ct0 = time.time()
                            epoch_idx = len(epoch_blocks) + 1
                            if append_only:
                                ep_digest = engine.compact_coding_epoch(goal_header, epoch_idx, new_steps, ledger)
                                epoch_blocks.append(
                                    {
                                        "epoch": epoch_idx,
                                        "sid_lo": new_steps[0]["step_id"],
                                        "sid_hi": new_steps[-1]["step_id"],
                                        "digest": ep_digest,
                                    }
                                )
                                epoch_chars.append(len(ep_digest))
                                summary_chars.append(sum(len(e["digest"]) for e in epoch_blocks))
                                first = build_epoch_first_message(
                                    goal_header, epoch_blocks, enable_drill_down=use_drill
                                )
                            else:
                                digest = engine.compact_agent_steps(goal_header, new_steps, digest, ledger)
                                epoch_chars.append(len(digest))
                                summary_chars.append(len(digest))
                                first = {
                                    "role": "user",
                                    "content": (
                                        f"{goal_header}\n\n"
                                        f"Compacted prior turns:\n{digest}"
                                    ),
                                }
                            compaction_latencies_s.append(round(time.time() - ct0, 2))
                            compaction_turns.append(pre_fork_turns + turns_used)
                            digested_upto = max(dropped_ids) + 1
                            messages = [first] + tail
                            pending_steps_per_pair = pending_steps_per_pair[n_head_pairs:]
                            runner.last_message_input_tokens = int(messages_chars(messages) / 3.5)

                prev_comp = ledger.compaction_events
                ct0 = time.time()
                resp = runner.create(
                    system=system,
                    messages=messages,
                    ledger=ledger,
                    tools=tools,
                    max_tokens=16384,
                    threshold_tokens=trigger_tokens if is_claude_compact else None,
                    enable_prompt_cache=enable_prompt_cache,
                )
                if ledger.compaction_events > prev_comp:
                    compaction_turns.append(pre_fork_turns + turns_used)
                    compaction_latencies_s.append(round(time.time() - ct0, 2))
                peak_input_tokens = max(peak_input_tokens, runner.last_message_input_tokens)
                for b in resp.content:
                    if getattr(b, "type", None) == "compaction":
                        c_len = len(getattr(b, "content", "") or "")
                        summary_chars.append(c_len)
                        epoch_chars.append(c_len)

                assistant_plan = extract_assistant_text(resp.content)
                messages.append({"role": "assistant", "content": content_to_dicts(resp.content)})
                tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
                if not tool_uses:
                    messages.append({"role": "user", "content": "Use `run_bash`, `next_ticket`, or `done`."})
                    pending_steps_per_pair.append([])
                    last_added_chars = 60
                    continue

                results: list[dict[str, Any]] = []
                ids_this_pair: list[int] = []
                added_chars = 0
                has_compacted = ledger.compaction_events > 0
                stop_now = False
                for tu in tool_uses:
                    args = tu.input if isinstance(tu.input, dict) else {}
                    if tu.name == "done":
                        finished = True
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "DONE_RECORDED"})
                        continue
                    if tu.name == "next_ticket":
                        if ticket_idx + 1 < len(task.tickets):
                            ticket_idx += 1
                            obs = task.tickets[ticket_idx]["prompt"]
                        else:
                            obs = "All 5 tickets have been issued. Verify tests and call `done`."
                        sid = step_counter
                        step_counter += 1
                        archive[sid] = {
                            "step_id": sid,
                            "turn": pre_fork_turns + turns_used,
                            "assistant_plan": assistant_plan[:2500] if not ids_this_pair else "",
                            "action": f"next_ticket({args.get('completed_ticket', '')})",
                            "observation": obs,
                        }
                        ids_this_pair.append(sid)
                        disp = f"[#{sid}] {obs}" if use_drill else obs
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": disp})
                        added_chars += len(disp)
                        if stop_after_ticket is not None and ticket_idx >= stop_after_ticket:
                            stop_now = True
                        continue
                    if tu.name == "drill_down" and use_drill:
                        drill_downs += 1
                        try:
                            st_rec = archive.get(int(args.get("step_id", -1)))
                        except (TypeError, ValueError):
                            st_rec = None
                        if not st_rec:
                            obs = "No such archived step."
                        else:
                            pat = str(args.get("pattern", "")).strip().lower()
                            raw_obs = st_rec["observation"]
                            if pat:
                                matched = [ln for ln in raw_obs.splitlines() if pat in ln.lower()]
                                if matched:
                                    drill_down_hits += 1
                                obs = f"[#{st_rec['step_id']}] ({len(matched)} lines):\n" + "\n".join(matched[:60])
                            else:
                                drill_down_hits += 1
                                obs = f"[#{st_rec['step_id']}]\n{raw_obs[:16_000]}"
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": obs})
                        added_chars += len(obs)
                        continue
                    if tu.name == "run_bash":
                        cmd = str(args.get("command", ""))
                        if not cmd.strip():
                            obs = "ERROR: empty command."
                        else:
                            for tgt in extract_file_read_targets(cmd):
                                file_reads_total += 1
                                is_rr = tgt in seen_file_reads
                                if is_rr:
                                    file_rereads_total += 1
                                if has_compacted:
                                    file_reads_post_compaction += 1
                                    if is_rr:
                                        file_rereads_post_compaction += 1
                                seen_file_reads.add(tgt)
                            try:
                                tout = min(120, max(5, int(args.get("timeout_sec", 30) or 30)))
                            except (TypeError, ValueError):
                                tout = 30
                            try:
                                env_py = str(Path(sys.executable).parent)
                                proc = subprocess.run(
                                    ["bash", "-lc", f"export PATH='{env_py}':\"$PATH\"; {cmd}"],
                                    cwd=str(repo_dir),
                                    capture_output=True,
                                    text=True,
                                    timeout=tout,
                                )
                                parts = [f"exit_code={proc.returncode}"]
                                if proc.stdout:
                                    parts.append(f"STDOUT:\n{proc.stdout[:110_000]}")
                                if proc.stderr:
                                    parts.append(f"STDERR:\n{proc.stderr[:25_000]}")
                                obs = "\n".join(parts)
                            except subprocess.TimeoutExpired:
                                obs = f"EXEC TIMEOUT after {tout}s"
                            except Exception as e:  # noqa: BLE001
                                obs = f"EXEC ERROR: {e}"
                        sid = step_counter
                        step_counter += 1
                        archive[sid] = {
                            "step_id": sid,
                            "turn": pre_fork_turns + turns_used,
                            "assistant_plan": assistant_plan[:2500] if not ids_this_pair else "",
                            "action": cmd[:4000],
                            "observation": obs,
                        }
                        ids_this_pair.append(sid)
                        disp = f"[#{sid}] {obs}" if use_drill else obs
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": disp})
                        added_chars += len(disp)
                        continue
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "content": f"Unknown tool: {tu.name}"})

                messages.append({"role": "user", "content": results})
                pending_steps_per_pair.append(ids_this_pair)
                last_added_chars = added_chars

                if stop_now and fork_dir is not None:
                    fork_dir.mkdir(parents=True, exist_ok=True)
                    dest_repo = fork_dir / "repo"
                    if dest_repo.exists():
                        shutil.rmtree(dest_repo)
                    shutil.copytree(repo_dir, dest_repo)
                    save_fork_state(
                        fork_dir / "fork_state.json",
                        {
                            "task_id": task.task_id,
                            "messages": messages,
                            "archive": {str(k): v for k, v in archive.items()},
                            "step_counter": step_counter,
                            "pending_steps_per_pair": pending_steps_per_pair,
                            "ticket_idx": ticket_idx,
                            "turns_used": pre_fork_turns + turns_used,
                            "last_added_chars": last_added_chars,
                            "last_message_input_tokens": runner.last_message_input_tokens,
                            "peak_input_tokens": peak_input_tokens,
                            "seen_file_reads": sorted(seen_file_reads),
                        },
                    )
                    finished = True
                    break
                if finished:
                    break
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            try:
                runner.client.close()
            except Exception:  # noqa: BLE001
                pass

        grade = grade_repo(task, repo_dir) if stop_after_ticket is None else {
            "passed": False,
            "tickets_passed": ticket_idx,
            "tickets_total": 5,
            "partial_score": 0.0,
            "ticket_results": {},
        }
        u = ledger.to_dict()
        cache_hit_ratio = (
            round(ledger.cache_read_tokens / ledger.main_input_tokens, 4)
            if ledger.main_input_tokens > 0
            else 0.0
        )
        reread_rate_post = (
            round(file_rereads_post_compaction / file_reads_post_compaction, 4)
            if file_reads_post_compaction > 0
            else 0.0
        )
        return {
            "suite": "chained_repo",
            "task_id": task.task_id,
            "domain": task.domain,
            "arm": arm,
            "trigger_tokens": trigger_tokens,
            "passed": grade["passed"] and not err,
            "partial_score": grade["partial_score"],
            "tickets_passed": grade["tickets_passed"],
            "tickets_total": grade["tickets_total"],
            "ticket_results": grade["ticket_results"],
            "highest_ticket_reached": ticket_idx + 1,
            "pre_fork_turns": pre_fork_turns,
            "turns_used": turns_used,
            "steps_logged": step_counter,
            "drill_downs": drill_downs,
            "drill_down_hits": drill_down_hits,
            "peak_input_tokens": peak_input_tokens,
            "summary_chars": summary_chars,
            "epoch_chars": epoch_chars,
            "compaction_turns": compaction_turns,
            "compaction_latencies_s": compaction_latencies_s,
            "total_compaction_latency_s": round(sum(compaction_latencies_s), 2),
            "file_reads_total": file_reads_total,
            "file_rereads_total": file_rereads_total,
            "file_reads_post_compaction": file_reads_post_compaction,
            "file_rereads_post_compaction": file_rereads_post_compaction,
            "reread_rate_post_compaction": reread_rate_post,
            "cache_hit_ratio": cache_hit_ratio,
            "enable_prompt_cache": enable_prompt_cache,
            "append_only": append_only if is_tp else None,
            "enable_drill_down": use_drill if is_tp else False,
            "elapsed_s": round(time.time() - t0, 2),
            "error": err,
            "usage": u,
        }
    finally:
        tmp_ctx.cleanup()
