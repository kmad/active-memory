"""Offline unit tests (no network, no LLM calls)."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from ccvt.analyze import load, paired, summarize, wilson_ci
from ccvt.claude_client import (
    ClaudeRunner,
    apply_prompt_cache_breakpoints,
    choose_keep_turns,
    has_compaction_block,
    messages_chars,
    normalize_model,
    rebuild_with_compaction,
    split_turns,
)
from ccvt.config import UsageLedger, estimate_tokens
from ccvt.harbor_agent import (
    build_epoch_first_message,
    extract_assistant_text,
    extract_file_read_targets,
    load_fork_state,
    save_fork_state,
)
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
from ccvt.tasks_chained_repo import (
    DOMAINS,
    build_all_chained_repo_tasks,
    grade_repo,
    materialize_repo,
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


# ---------- Step 1 rigorous live-compaction harness upgrades ----------
def test_prompt_cache_breakpoints_non_mutating_and_bounded():
    sys_txt = "System instructions"
    tools = [{"name": "run_bash", "input_schema": {}}, {"name": "done", "input_schema": {}}]
    m0 = build_epoch_first_message(
        "Solve task X",
        [{"epoch": 1, "sid_lo": 0, "sid_hi": 4, "digest": "Epoch 1 summary"}],
    )
    msgs = [
        m0,
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "Plan: inspect tests"},
                {"type": "tool_use", "id": "t1", "name": "run_bash", "input": {"command": "ls"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
        },
    ]
    orig_snapshot = json.dumps(msgs)
    csys, cmsgs, ctools = apply_prompt_cache_breakpoints(sys_txt, msgs, tools)
    # Never mutates caller structures
    assert json.dumps(msgs) == orig_snapshot
    assert "cache_control" not in tools[-1]
    # System + last tool + m0 epoch boundary + last user message = 4 breakpoints (Anthropic cap)
    assert isinstance(csys, list) and csys[-1]["cache_control"] == {"type": "ephemeral"}
    assert ctools is not None and ctools[-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in ctools[0]
    assert cmsgs[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert cmsgs[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    # Thinking blocks never tagged
    assert "cache_control" not in cmsgs[1]["content"][0]

    # Count total breakpoints <= 4
    def _count_cc(obj):
        if isinstance(obj, dict):
            return (1 if "cache_control" in obj else 0) + sum(_count_cc(v) for v in obj.values())
        if isinstance(obj, list):
            return sum(_count_cc(x) for x in obj)
        return 0

    assert _count_cc([csys, cmsgs, ctools]) == 4


def test_runner_tracks_cached_input_tokens_in_last_message_size():
    calls = []

    class _CachedMessages:
        def create(self, **kw):
            calls.append(kw)
            return NS(
                content=[],
                usage=NS(
                    input_tokens=400,
                    output_tokens=50,
                    cache_read_input_tokens=80_000,
                    cache_creation_input_tokens=2_000,
                    iterations=None,
                ),
                stop_reason="end_turn",
            )

    client = NS(messages=_CachedMessages(), beta=NS(messages=_CachedMessages()))
    r = ClaudeRunner("anthropic/claude-sonnet-5.5", provider="openrouter", client=client)
    led = UsageLedger()
    r.create(
        system="sys",
        messages=[{"role": "user", "content": "hi"}],
        ledger=led,
        enable_prompt_cache=True,
    )
    assert r.last_message_input_tokens == 82_400
    assert led.cache_read_tokens == 80_000 and led.cache_creation_tokens == 2_000
    assert isinstance(calls[-1]["system"], list) and calls[-1]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_extract_assistant_text_and_epoch_message_immutability():
    content = [
        NS(type="thinking", thinking="internal"),
        NS(type="text", text="Step 1: check Cargo.toml"),
        NS(type="tool_use", id="u1", name="run_bash", input={"command": "cat Cargo.toml"}),
        {"type": "text", "text": "Step 2: patch parser"},
    ]
    assert extract_assistant_text(content) == "Step 1: check Cargo.toml\nStep 2: patch parser"

    e1 = {"epoch": 1, "sid_lo": 0, "sid_hi": 9, "digest": "Files: src/a.rs [#2]"}
    e2 = {"epoch": 2, "sid_lo": 10, "sid_hi": 18, "digest": "Tests: 5/6 passed [#17]"}
    m1 = build_epoch_first_message("Build X", [e1])
    m2 = build_epoch_first_message("Build X", [e1, e2])
    # Prefix blocks 0 and 1 remain byte-identical when epoch 2 is appended (prompt-cache friendly!)
    assert m1["content"][0] == m2["content"][0]
    assert m1["content"][1] == m2["content"][1]
    assert len(m2["content"]) == 3 and "EPOCH 2" in m2["content"][2]["text"]


def test_extract_file_read_targets_ignores_writes_and_heredocs():
    reads = extract_file_read_targets("cd /app && sed -n 1,400p app.rb; cat src/types.rs src/decode.rs")
    assert reads == ["app.rb:1,400p", "src/types.rs", "src/decode.rs"]
    # Writes and sed -i must NOT be counted as reads
    writes = extract_file_read_targets(
        "cat > /app/foo.rs <<'EOF'\ncat should_not_count.rs\nEOF\nsed -i 's/a/b/' /app/bar.rs"
    )
    assert writes == []


def test_fork_state_checkpoint_roundtrip(tmp_path):
    fp = tmp_path / "ckpt" / "fork_state.json"
    payload = {
        "instruction": "Port app",
        "messages": _conv(2),
        "archive": {"0": {"step_id": 0, "assistant_plan": "inspect", "action": "ls", "observation": "ok"}},
        "step_counter": 1,
        "pending_steps_per_pair": [[0]],
        "turns_used": 2,
        "seen_file_reads": ["app.rb:1,400p"],
    }
    save_fork_state(fp, payload)
    loaded = load_fork_state(fp)
    assert loaded == payload


# ---------- Phase 2.3 & 3.2: Fork driver & Chained multi-ticket repo benchmark ----------
def test_chained_repo_generator_and_starter_vs_oracle(tmp_path):
    tasks = build_all_chained_repo_tasks(n_per_domain=5)
    assert len(tasks) == 20
    assert len({t.task_id for t in tasks}) == 20
    assert {t.domain for t in tasks} == set(DOMAINS)

    # Verify one task per domain with real pytest: starter fails all 5 tickets, oracle passes all 5!
    for dom in DOMAINS:
        t = next(x for x in tasks if x.domain == dom)
        assert len(t.tickets) == 5
        for log_name in ("logs/ci_ticket_1.log", "logs/prod_ticket_2.log", "logs/bench_ticket_3.log", "logs/fuzz_ticket_4.log"):
            assert len(t.starter_files[log_name]) >= 80_000

        starter_dir = materialize_repo(t, tmp_path / f"{t.task_id}_starter", use_oracle=False)
        g_start = grade_repo(t, starter_dir)
        assert g_start["passed"] is False
        assert g_start["tickets_passed"] == 0

        oracle_dir = materialize_repo(t, tmp_path / f"{t.task_id}_oracle", use_oracle=True)
        g_oracle = grade_repo(t, oracle_dir)
        assert g_oracle["passed"] is True
        assert g_oracle["tickets_passed"] == 5
        assert g_oracle["partial_score"] == 1.0


def test_fork_driver_checkpoint_discovery(tmp_path):
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from run_forked_eval import find_latest_fork_checkpoint, task_slug

    assert task_slug("abundant/stripe-clone") == "stripe-clone"
    ckpt = tmp_path / "prefix_capture" / "2026-12-12" / "stripe-clone__abc" / "agent" / "fork_state.json"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("{}")
    assert find_latest_fork_checkpoint(tmp_path, "abundant/stripe-clone") == ckpt
    assert find_latest_fork_checkpoint(tmp_path, "abundant/ruby-rust-port") is None


def test_choose_keep_turns_avoids_tail_overflow_double_compaction():
    # Small recent turns -> keeps full keep_turns=2
    small = _conv(4)
    assert choose_keep_turns(small, max_keep_turns=2, trigger_tokens=50_000) == 2

    # Giant 160K-char observation in the latest turn -> drops to k=0 so it compacts in one shot
    big_latest = _conv(3)
    big_latest[-1]["content"][0]["content"] = "x" * 160_000
    assert choose_keep_turns(big_latest, max_keep_turns=2, trigger_tokens=50_000) == 0

    # Giant observation in turn -2, small latest turn -> keeps k=1 (fresh tip intact!) and compacts the giant turn
    big_prev = _conv(3)
    big_prev[-3]["content"][0]["content"] = "x" * 160_000
    assert choose_keep_turns(big_prev, max_keep_turns=2, trigger_tokens=50_000) == 1
