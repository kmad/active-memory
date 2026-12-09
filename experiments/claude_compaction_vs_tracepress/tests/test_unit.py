"""Offline unit tests (no network, no LLM calls)."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from ccvt.analyze import load, paired, summarize, wilson_ci
from ccvt.claude_client import (
    ClaudeRunner,
    has_compaction_block,
    messages_chars,
    normalize_model,
    rebuild_with_compaction,
    split_turns,
)
from ccvt.config import UsageLedger, estimate_tokens
from ccvt.live_tasks import build_all_tasks, exec_env_tool
from ccvt.runner import load_completed_keys
from ccvt.tasks_attribution import (
    DEFAULT_DATA,
    build_multisession_tasks,
    load_traces,
    normalize_agent,
    score_prediction,
    to_steps,
)
from ccvt.tasks_live_agent import _norm, select_live_tasks
from ccvt.tasks_telephone import build_all_telephone_tasks, _norm_accounts, _norm_code


# ---------- ledger & OpenRouter billing ----------
def test_ledger_splits_iterations_with_openrouter_cost():
    led = UsageLedger()
    usage = NS(
        input_tokens=129,
        output_tokens=256,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        cost=0.10,
        iterations=[
            NS(type="compaction", input_tokens=100_000, output_tokens=1000, cache_read_input_tokens=0, cache_creation_input_tokens=0),
            NS(type="message", input_tokens=1000, output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0),
        ],
    )
    assert led.add_usage("anthropic/claude-sonnet-5.5", usage) is True
    assert led.compact_input_tokens == 100_000 and led.main_input_tokens == 1000
    assert led.total_cost_usd == pytest.approx(0.10)
    assert led.compact_cost_usd > led.main_cost_usd


def test_ledger_list_price_fallback():
    led = UsageLedger()
    usage = NS(
        input_tokens=1000,
        output_tokens=100,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        iterations=None,
    )
    assert led.add_usage("anthropic/claude-sonnet-5.5", usage) is False
    assert led.main_cost_usd == pytest.approx((1000 * 2.0 + 100 * 10.0) / 1e6)
    assert estimate_tokens("a" * 350) == 100


# ---------- claude client helpers ----------
def test_normalize_model():
    assert normalize_model("claude-sonnet-5-5", "openrouter") == "anthropic/claude-sonnet-5.5"
    assert normalize_model("anthropic/claude-sonnet-5.5", "openrouter") == "anthropic/claude-sonnet-5.5"
    assert normalize_model("anthropic/claude-sonnet-5.5", "anthropic") == "claude-sonnet-5.5"


def _conv(n_pairs: int):
    msgs = [{"role": "user", "content": "task"}]
    for i in range(n_pairs):
        msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "x", "input": {}}]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": f"obs{i}"}]})
    return msgs


def test_split_turns_keeps_pairs_intact():
    msgs = _conv(5)
    head, tail = split_turns(msgs, keep_turns=2)
    assert head[0]["role"] == "user" and head[-1]["role"] == "user"
    assert len(head) == 1 + 2 * 3 and len(tail) == 4
    uses = {b["id"] for m in tail if m["role"] == "assistant" for b in m["content"]}
    res = {b["tool_use_id"] for m in tail if m["role"] == "user" for b in m["content"]}
    assert res <= uses
    assert head + tail == msgs


def test_rebuild_alternates_roles_and_detects_compaction():
    msgs = _conv(4)
    _, tail = split_turns(msgs, 2)
    blocks = [{"type": "compaction", "content": "sum", "signature": "sig"}]
    new = rebuild_with_compaction(blocks, "continue", tail)
    assert [m["role"] for m in new] == ["user", "assistant", "user", "assistant", "user"]
    assert has_compaction_block(new) and not has_compaction_block(msgs)
    assert messages_chars(new) > 0


class _FakeMessages:
    def __init__(self, store):
        self.store = store

    def create(self, **kw):
        self.store.append(("plain", kw))
        return NS(content=[], usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0, iterations=None), stop_reason="end_turn")


class _FakeBetaMessages(_FakeMessages):
    def create(self, **kw):
        self.store.append(("beta", kw))
        if "context_management" in kw:
            usage = NS(
                input_tokens=500,
                output_tokens=20,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                cost=0.21,
                iterations=[
                    NS(type="compaction", input_tokens=60000, output_tokens=1500, cache_read_input_tokens=0, cache_creation_input_tokens=0),
                    NS(type="message", input_tokens=500, output_tokens=20, cache_read_input_tokens=0, cache_creation_input_tokens=0),
                ],
            )
            return NS(content=[], usage=usage, stop_reason="end_turn")
        usage = NS(input_tokens=60, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0, iterations=None)
        return NS(content=[], usage=usage, stop_reason="end_turn")


def test_runner_openrouter_threshold_and_tracking():
    calls = []
    client = NS(messages=_FakeMessages(calls), beta=NS(messages=_FakeBetaMessages(calls)))
    r = ClaudeRunner("anthropic/claude-sonnet-5.5", provider="openrouter", client=client)
    led = UsageLedger()
    r.create(system="s", messages=[{"role": "user", "content": "hi"}], ledger=led, threshold_tokens=50_000)
    kw = calls[-1][1]
    assert kw["betas"] == ["compact-2026-01-12"]
    assert kw["max_tokens"] == 4096
    assert led.compaction_events == 1 and led.total_cost_usd == pytest.approx(0.21)
    assert r.last_message_input_tokens == 500
    with pytest.raises(RuntimeError):
        r.compact(system="s", messages=[{"role": "user", "content": "hi"}], ledger=led)
    with pytest.raises(ValueError):
        r.create(system="s", messages=[{"role": "user", "content": "hi"}], ledger=led, threshold_tokens=5000)


# ---------- multi-session attribution ----------
def test_scoring_and_normalization():
    assert normalize_agent("Orchestrator (thought)") == "orchestrator"
    s = score_prediction(9, "WebSurfer", 8, "Websurfer")
    assert s["step_within_1"] and not s["step_exact"] and s["agent_exact"] and s["joint_pass"]
    assert not score_prediction(None, "x", 1, "y")["joint_pass"]


@pytest.mark.skipif(not DEFAULT_DATA.exists(), reason="Who&When parquet not present")
def test_multisession_builder():
    df = load_traces()
    tasks = build_multisession_tasks(df, n=20, min_steps=20, min_total_chars=215_000)
    assert len(tasks) == 20
    assert len({t.task_id for t in tasks}) == 20
    for t in tasks:
        assert t.total_chars >= 215_000
        assert t.sessions[0]["session_id"] == "session_1"
        qids = [s["question_id"] for s in t.sessions]
        assert len(qids) == len(set(qids)), "no duplicate session inside one bundle"
    steps = to_steps(df.iloc[0]["history"])
    assert steps[0]["step_id"] == 0


# ---------- verbose live tasks ----------
def test_verbose_live_tasks_preserve_ground_truth_and_scale_logs():
    base = build_all_tasks(2, verbose_logs=False)
    verb = build_all_tasks(2, verbose_logs=True)
    assert [(t.task_id, t.expected_primary, t.expected_secondary) for t in base] == [
        (t.task_id, t.expected_primary, t.expected_secondary) for t in verb
    ]
    # Background lines are realistically verbose (>= 600 chars)
    bg_len = len(verb[0].logs["gateway.log"][0])
    assert bg_len >= 600
    out_read = exec_env_tool(verb[0], "read_log", {"filename": "gateway.log", "start_line": 0, "num_lines": 60})
    assert len(out_read) >= 35_000
    out_search = exec_env_tool(verb[0], "search_log", {"filename": "reconciler.log", "pattern": "AUDIT_FINAL"})
    assert "AUDIT_FINAL" in out_search and ">>>" in out_search
    assert _norm("$1,234 ") == "1234"
    assert len(select_live_tasks(["billing_00", "incident_00"], 1, verbose_logs=True)) == 2


# ---------- resume & analysis ----------
def _row(task, arm, passed, cost, comp=1, error=""):
    return {
        "suite": "live_agent",
        "task_id": task,
        "arm": arm,
        "passed": passed,
        "elapsed_s": 1.0,
        "error": error,
        "usage": {
            "main_input_tokens": 100,
            "compact_input_tokens": 50,
            "total_input_tokens": 150,
            "total_output_tokens": 10,
            "total_cost_usd": cost,
            "compaction_events": comp,
        },
    }


def test_resume_and_dedupe_analysis(tmp_path):
    p = tmp_path / "run.jsonl"
    rows = [
        _row("t0", "claude_compact", False, 0.01, 0, error="TimeoutError"),
        _row("t0", "claude_compact", True, 0.02, 1, error=""),
        _row("t1", "claude_compact", False, 0.02, 1, error=""),
        _row("t0", "tracepress_compact", True, 0.01, 1, error=""),
        _row("t1", "tracepress_compact", True, 0.01, 1, error=""),
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    done = load_completed_keys(p)
    assert ("t0", "claude_compact") in done and ("t1", "tracepress_compact") in done
    loaded = load([p])
    assert len(loaded) == 4  # errored t0 replaced by clean retry
    s = summarize(loaded)
    assert s["claude_compact"]["passed"] == 1 and s["tracepress_compact"]["passed"] == 2
    pr = paired(loaded, "claude_compact", "tracepress_compact")
    assert pr["n_pairs"] == 2 and pr["a_only"] == 0 and pr["b_only"] == 1
    lo, hi = wilson_ci(1, 2)
    assert 0.05 < lo < 0.5 < hi < 0.95


def test_telephone_task_generator():
    ts = build_all_telephone_tasks(4, n_shards=6, records_per_shard=12, noise_lines_per_shard=80)
    assert len(ts) == 4
    for t in ts:
        assert len(t.records) == 72
        assert len(t.expected_matching_accounts) >= 2
        assert t.expected_earliest_code.startswith("APR-")
        assert t.expected_total_cents > 0
        for rec in t.records:
            p = t.shard_payloads[rec.shard_id]
            assert len(p) >= 120_000
            assert f"approval_code={rec.approval_code}" in p
            assert "AUDIT_SHARD_RECORD" in p
    assert _norm_accounts("acct-02, ACCT-01") == ["ACCT-01", "ACCT-02"]
    assert _norm_code(" apr-1234-ab12 ") == "APR-1234-AB12"
