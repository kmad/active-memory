"""Suite 2: High-volume closed-loop multi-turn investigation agent (SQLite + verbose OTel service logs).

Clean 1-vs-1 head-to-head on OpenRouter (identical Claude backbone, identical 50,000-token compaction trigger):
  * `claude_compact`     : native OpenRouter/Anthropic server-side compaction `compact-2026-01-12`
                           at `trigger = 50,000` input tokens.
  * `tracepress_compact` : real TracePress `lm_map -> lm_reduce` triggered at the exact same `50,000`-token
                           budget (keeping last `keep_turns=2` turns verbatim + `drill_down(step_id)` archive).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from ccvt.claude_client import ClaudeRunner, content_to_dicts, messages_chars, split_turns
from ccvt.config import UsageLedger
from ccvt.live_tasks import InvestigationTask, build_all_tasks, exec_env_tool
from ccvt.tracepress_engine import TracePressEngine

LIVE_ARMS = ["claude_compact", "tracepress_compact"]

BASE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_artifacts",
        "description": "List all SQLite tables (with columns) and available log filenames (with line counts).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_sql",
        "description": "Execute a read-only SQL SELECT query on the investigation SQLite database (max 80 rows).",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "name": "read_log",
        "description": "Read a slice of lines from a log file (up to 80 lines).",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string"},
                "start_line": {"type": "integer"},
                "num_lines": {"type": "integer"},
            },
            "required": ["filename", "start_line"],
        },
    },
    {
        "name": "search_log",
        "description": "Case-insensitive substring search in one log file; returns matching lines with surrounding context.",
        "input_schema": {
            "type": "object",
            "properties": {"filename": {"type": "string"}, "pattern": {"type": "string"}},
            "required": ["filename", "pattern"],
        },
    },
    {
        "name": "submit_answer",
        "description": "Submit the final verified answer once all evidence is gathered.",
        "input_schema": {
            "type": "object",
            "properties": {
                "primary_answer": {"type": "string"},
                "secondary_answer": {"type": "string"},
                "explanation": {"type": "string"},
            },
            "required": ["primary_answer", "secondary_answer"],
        },
    },
]
DRILL_TOOL = {
    "name": "drill_down",
    "description": "Return the verbatim tool call + output of an earlier archived step by its [#step_id].",
    "input_schema": {"type": "object", "properties": {"step_id": {"type": "integer"}}, "required": ["step_id"]},
}

SYSTEM = (
    "You are an autonomous forensic investigation agent. Use the SQLite and log tools methodically to gather all "
    "evidence, inspect relevant service logs thoroughly (including checking for overrides, revocations, red herrings, "
    "or log-recorded adjustments that invalidate earlier assumptions), then call submit_answer. "
    "Do not guess; verify every number and identifier from the database and logs."
)


def _with_final_note(content: Any) -> Any:
    note = {"type": "text", "text": "This is your FINAL turn: you MUST call submit_answer now with your best verified answer."}
    if isinstance(content, str):
        return [{"type": "text", "text": content}, note]
    return list(content) + [note]


def _norm(s: str) -> str:
    return re.sub(r"[\s,$]+", "", str(s).strip().lower())


def select_live_tasks(
    ids: list[str] | None,
    n_per_archetype: int = 6,
    *,
    verbose_logs: bool = True,
) -> list[InvestigationTask]:
    tasks = build_all_tasks(n_per_archetype, verbose_logs=verbose_logs)
    if ids:
        tasks = [t for t in tasks if t.task_id in ids]
    return tasks


def _step_archive_text(step: dict[str, Any]) -> str:
    return f"[#{step['step_id']}] {step['action']}\n{step['observation']}"


def run_live_agent_trial(
    task: InvestigationTask,
    arm: str,
    runner: ClaudeRunner,
    engine: TracePressEngine | None,
    *,
    max_turns: int = 20,
    trigger_tokens: int = 50_000,
    keep_turns: int = 2,
) -> dict[str, Any]:
    t0 = time.time()
    ledger = UsageLedger()
    tools = BASE_TOOLS + ([DRILL_TOOL] if arm == "tracepress_compact" else [])
    system = SYSTEM + (
        " Older tool turns may be replaced by a TracePress digest whose facts cite [#step_id]; "
        "call drill_down(step_id) to inspect the verbatim output of any archived step."
        if arm == "tracepress_compact"
        else ""
    )
    first_user = f"TASK OBJECTIVE:\n{task.goal}\n\nBegin your investigation."
    messages: list[dict[str, Any]] = [{"role": "user", "content": first_user}]
    archive: dict[int, dict[str, Any]] = {}
    step_counter = 0
    digested_upto = 0
    digest = ""
    pending_steps_per_pair: list[list[int]] = []
    submitted: tuple[str, str] | None = None
    err = ""
    turns_used = 0
    drill_downs = 0
    summary_chars: list[int] = []
    peak_input_tokens = 0
    last_added_chars = 0

    def maybe_compact_tracepress() -> None:
        nonlocal messages, digest, digested_upto, pending_steps_per_pair
        if arm != "tracepress_compact":
            return
        n_pairs = (len(messages) - 1) // 2
        if n_pairs <= keep_turns:
            return
        est_tok = max(
            int(messages_chars(messages) / 3.5),
            runner.last_message_input_tokens + int(last_added_chars / 3.5),
        )
        if est_tok < trigger_tokens:
            return
        head, tail = split_turns(messages, keep_turns)
        n_head_pairs = (len(head) - 1) // 2
        assert engine is not None
        dropped_ids = [sid for ids in pending_steps_per_pair[:n_head_pairs] for sid in ids]
        new_steps = [archive[i] for i in dropped_ids if i >= digested_upto]
        digest = engine.compact_agent_steps(task.goal, new_steps, digest, ledger)
        digested_upto = (max(dropped_ids) + 1) if dropped_ids else digested_upto
        summary_chars.append(len(digest))
        first = {
            "role": "user",
            "content": (
                f"TASK OBJECTIVE:\n{task.goal}\n\n"
                "Earlier tool turns were compacted by TracePress into this digest (facts cite the source step as "
                f"[#step_id]; use drill_down(step_id) for verbatim output):\n\n{digest}\n\n"
                "Continue your investigation."
            ),
        }
        messages = [first] + tail
        pending_steps_per_pair = pending_steps_per_pair[n_head_pairs:]
        runner.last_message_input_tokens = int(messages_chars(messages) / 3.5)

    try:
        for turn in range(max_turns):
            turns_used = turn + 1
            maybe_compact_tracepress()
            last = turn == max_turns - 1
            send_msgs = (
                messages
                if not last
                else messages[:-1] + [{"role": "user", "content": _with_final_note(messages[-1]["content"])}]
            )
            resp = runner.create(
                system=system,
                messages=send_msgs,
                ledger=ledger,
                tools=[BASE_TOOLS[-1]] if last else tools,
                max_tokens=4096,
                threshold_tokens=trigger_tokens if arm == "claude_compact" else None,
            )
            peak_input_tokens = max(peak_input_tokens, runner.last_message_input_tokens)
            # Check if native compaction happened and record its summary size
            for b in resp.content:
                if getattr(b, "type", None) == "compaction":
                    summary_chars.append(len(getattr(b, "content", "") or ""))
            # Preserve all blocks (including compaction & thinking blocks) verbatim for multi-turn replay
            messages.append({"role": "assistant", "content": content_to_dicts(resp.content)})
            tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                messages.append({"role": "user", "content": "Continue: call a tool, or submit_answer when done."})
                pending_steps_per_pair.append([])
                last_added_chars = 60
                continue
            results: list[dict[str, Any]] = []
            ids_this_pair: list[int] = []
            added_chars = 0
            for tu in tool_uses:
                args = tu.input if isinstance(tu.input, dict) else {}
                if tu.name == "submit_answer":
                    submitted = (str(args.get("primary_answer", "")), str(args.get("secondary_answer", "")))
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "SUBMITTED"})
                    continue
                if tu.name == "drill_down" and arm == "tracepress_compact":
                    drill_downs += 1
                    st = archive.get(int(args.get("step_id", -1)))
                    obs = _step_archive_text(st)[:12_000] if st else "No such step."
                else:
                    obs = exec_env_tool(task, tu.name, args)
                    sid = step_counter
                    step_counter += 1
                    archive[sid] = {
                        "step_id": sid,
                        "action": f"{tu.name}({json.dumps(args, sort_keys=True)})",
                        "observation": obs,
                    }
                    ids_this_pair.append(sid)
                    obs = f"[#{sid}] {obs}" if arm == "tracepress_compact" else obs
                added_chars += len(obs)
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": obs})
            messages.append({"role": "user", "content": results})
            pending_steps_per_pair.append(ids_this_pair)
            last_added_chars = added_chars
            if submitted is not None:
                break
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:300]}"

    sp, ss = submitted or ("", "")
    p_ok = _norm(sp) == _norm(task.expected_primary)
    s_ok = _norm(ss) == _norm(task.expected_secondary)
    return {
        "suite": "live_agent",
        "task_id": task.task_id,
        "archetype": task.archetype,
        "arm": arm,
        "passed": bool(p_ok and s_ok and not err),
        "primary_ok": p_ok,
        "secondary_ok": s_ok,
        "expected": [task.expected_primary, task.expected_secondary],
        "submitted": [sp, ss],
        "turns_used": turns_used,
        "steps_logged": step_counter,
        "drill_downs": drill_downs,
        "summary_chars": summary_chars,
        "peak_input_tokens": peak_input_tokens,
        "final_context_chars": messages_chars(messages),
        "error": err,
        "usage": ledger.to_dict(),
        "elapsed_s": round(time.time() - t0, 2),
    }
