"""Harbor BaseAgent wrapping Active Memory arms (raw_log, sliding_window, shaped_context, rlm_sqlite_shaped)
for parallel Terminal-Bench 2.0 evaluation on Daytona sandboxes."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from active_memory.live import build_live_context, is_live_arm
from active_memory.llm import UsageTracker, chat_completion, make_openrouter_client
from active_memory.scorer import JevStepScorer
from active_memory.shaper import (
    RLMShaperConfig,
    RLMSqliteShapedContext,
    RawLogContext,
    ShapedContext,
    ShaperConfig,
    SlidingWindowContext,
)

_SHARED_SCORER: JevStepScorer | None = None


def _get_scorer() -> JevStepScorer:
    global _SHARED_SCORER
    if _SHARED_SCORER is None:
        _SHARED_SCORER = JevStepScorer(model="jev-latest", cache_path="data/jev_score_cache.sqlite")
    return _SHARED_SCORER


BASH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": (
                "Execute a bash command inside the Linux container sandbox and return exit code, stdout, and stderr. "
                "Use this for ALL container work (reading files, editing code, running builds/tests/python3). "
                "Each call runs in a fresh shell (use `cd ... && ...` if needed)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute inside the container"},
                    "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 60, max 180)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Call this ONLY when you have finished the task and verified your solution in the container.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of what was completed and verified"},
                },
                "required": ["summary"],
            },
        },
    },
]

DRILL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "drill_down",
            "description": "Retrieve full verbatim L2 output of an earlier collapsed/truncated step by integer step_id.",
            "parameters": {
                "type": "object",
                "properties": {"step_id": {"type": "integer"}},
                "required": ["step_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drill_down_group",
            "description": "Expand a collapsed lineage group (e.g. 'G1') to inspect member steps.",
            "parameters": {
                "type": "object",
                "properties": {"group_id": {"type": "string"}},
                "required": ["group_id"],
            },
        },
    },
]

REPL_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "python_repl",
            "description": (
                "ONLY for searching or inspecting `[L2 SPILLED]` or collapsed older command outputs stored in the external "
                "SQLite+FTS5 `trace` (`trace.fts(q)`, `trace.sql(...)`, `trace.obs(step_id)`, `trace.span(a, b)`). "
                "NEVER use `python_repl` to solve the container task or run code against container files — it does NOT have "
                "access to the container filesystem; always use `run_bash` for container work."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Short Python snippet over `trace` (last expression auto-echoed)"}},
                "required": ["code"],
            },
        },
    },
]


_BASE_AGENT_KWARGS = frozenset({
    "logger",
    "mcp_servers",
    "skills_dir",
    "extra_env",
    "base_url",
    "model_api_key_name",
    "model_api_format",
    "skip_model_parsing",
    "load_trajectory",
    "environment_logs_dir",
    "override_setup_timeout_sec",
})


def _coerce_override_value(val: Any) -> Any:
    """Coerce string CLI kwargs ('true', 'false', ints, floats) for LiveMemoryConfig overrides."""
    if not isinstance(val, str):
        return val
    low = val.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


class ActiveMemoryAgent(BaseAgent):
    """Harbor custom agent comparing raw_log, sliding_window, shaped_context, and rlm_sqlite_shaped."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        arm: str = "rlm_sqlite_shaped",
        max_turns: int = 28,
        max_l2_turns: int = 8,
        max_output_tokens: int = 4096,
        spill_chars: int = 2400,
        fresh_k: int = 1,
        fresh_max_chars: int = 18000,
        engage_chars: int = 24000,
        fold_every: int = 5,
        fold_model: str = "openai/gpt-6-luna",
        **kwargs: Any,
    ) -> None:
        base_kwargs = {k: v for k, v in kwargs.items() if k in _BASE_AGENT_KWARGS}
        self.extra_kwargs: dict[str, Any] = {k: v for k, v in kwargs.items() if k not in _BASE_AGENT_KWARGS}
        super().__init__(logs_dir=logs_dir, model_name=model_name, **base_kwargs)
        self.arm = str(arm)
        self.max_turns = int(max_turns)
        self.max_l2_turns = int(max_l2_turns)
        self.max_output_tokens = int(max_output_tokens)
        self.spill_chars = int(spill_chars)
        self.fresh_k = int(fresh_k)
        self.fresh_max_chars = int(fresh_max_chars)
        self.engage_chars = int(engage_chars)
        self.fold_every = int(fold_every)
        self.fold_model = str(fold_model)
        m = model_name or "openai/gpt-6-luna"
        if m.startswith("openrouter/"):
            m = m[len("openrouter/") :]
        self.llm_model = m

    @staticmethod
    def name() -> str:
        return "active-memory"

    def version(self) -> str | None:
        return "0.5.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        t0 = time.time()
        client = make_openrouter_client()
        tracker = UsageTracker()
        live_arm = is_live_arm(self.arm)
        scorer = _get_scorer() if (self.arm in ("shaped_context", "rlm_sqlite_shaped") or live_arm) else None

        if self.arm == "raw_log":
            ctx: Any = RawLogContext(goal=instruction, max_total_chars=180_000)
        elif self.arm == "sliding_window":
            ctx = SlidingWindowContext(
                goal=instruction,
                client=client,
                compaction_model=self.llm_model,
                recent_k=6,
                compact_every=4,
                max_verbatim_step_chars=4000,
            )
        elif self.arm == "shaped_context":
            assert scorer is not None
            ctx = ShapedContext(
                goal=instruction,
                scorer=scorer,
                config=ShaperConfig(
                    recent_k=6,
                    engage_chars=self.engage_chars,
                    pin_adv_thresh=0.65,
                    pin_inv_thresh=0.58,
                    dead_end_thresh=0.65,
                    immediate_trim_dead_thresh=0.80,
                    immediate_trim_chars=self.spill_chars,
                    max_pins=10,
                    min_group_span=3,
                    max_group_span=8,
                    max_verbatim_step_chars=self.spill_chars,
                ),
            )
        elif self.arm == "rlm_sqlite_shaped":
            ctx = RLMSqliteShapedContext(
                goal=instruction,
                scorer=scorer,
                fold_client=client,
                config=RLMShaperConfig(
                    recent_k=6,
                    fresh_k=self.fresh_k,
                    fresh_max_chars=self.fresh_max_chars,
                    engage_chars=self.engage_chars,
                    spill_chars=self.spill_chars,
                    pin_adv_thresh=0.65,
                    pin_inv_thresh=0.58,
                    dead_end_thresh=0.65,
                    max_pins=6,
                    min_group_span=3,
                    max_group_span=8,
                    eager_score=False,
                    fold_every=self.fold_every,
                    fold_model=self.fold_model,
                ),
            )
        elif live_arm:
            live_overrides: dict[str, Any] = {
                "fresh_k": self.fresh_k,
                "fresh_max_chars": self.fresh_max_chars,
                "engage_chars": self.engage_chars,
                "spill_chars": self.spill_chars,
                "fold_every": self.fold_every,
                "fold_model": self.fold_model,
            }
            for k, v in self.extra_kwargs.items():
                live_overrides[k] = _coerce_override_value(v)
            ctx = await asyncio.to_thread(
                build_live_context,
                self.arm,
                instruction,
                scorer=scorer,
                client=client,
                overrides=live_overrides,
                tracker=tracker,
            )
        else:
            raise ValueError(f"Unknown arm: {self.arm}")

        can_drill = self.arm == "shaped_context"
        can_repl = (self.arm == "rlm_sqlite_shaped") or live_arm

        sys_prompt = (
            "You are an expert Linux/software engineering terminal agent operating inside a sandboxed container. "
            "Solve the user's task thoroughly using `run_bash`, verify your work against all requirements, "
            "and call `done` once verified. Avoid interactive commands (vim, less, top); use non-interactive CLI tools "
            "or python heredocs inside `run_bash` to edit files cleanly."
            + (
                " Once history grows large, older steps are dynamically shaped (high-signal discoveries/invalidations pinned, "
                "dead-end dumps collapsed into tombstones/groups). Use `drill_down(step_id)` or `drill_down_group(group_id)` "
                "only when you need exact collapsed output."
                if can_drill
                else (
                    f" Very large command outputs (>{self.spill_chars:,} chars) are spilled to an external L2 SQLite+FTS5 "
                    "store (`trace`). Use `python_repl` ONLY to inspect `[L2 SPILLED]` or collapsed older trace outputs "
                    "(`trace.fts(q)`, `trace.obs(step_id)`, `trace.span(a, b)`). Always use `run_bash` for all container work."
                    + (
                        " Your working context also maintains live structured sections (ACTIVE WORKING SET of pinned hot "
                        "resources (files, URLs, outputs), LIVE WORLD STATE & REQUIREMENT CHECKLIST, and/or LEARNED TASK "
                        "RULES & HYPOTHESIS LEDGER): follow learned rules, resolve any flagged hazards, verify all "
                        "requirements before calling `done`, and do not re-read resources already shown dense in your "
                        "working set."
                        if live_arm
                        else ""
                    )
                    if can_repl
                    else ""
                )
            )
        )

        step_id = 0
        action_turns = 0
        l2_turns = 0
        total_llm_turns = 0
        finished = False
        trace_log: list[dict[str, Any]] = []

        while action_turns < self.max_turns and total_llm_turns < (self.max_turns + self.max_l2_turns):
            total_llm_turns += 1
            allow_l2 = l2_turns < self.max_l2_turns
            tools = (
                BASH_TOOLS
                + (DRILL_TOOLS if (can_drill and allow_l2) else [])
                + (REPL_TOOL if (can_repl and allow_l2) else [])
            )

            working_ctx = ctx.render()
            remaining = self.max_turns - action_turns
            user_msg = (
                f"TASK INSTRUCTION:\n{instruction}\n\n"
                f"ACTION TURN {action_turns + 1}/{self.max_turns} (L2 lookups used: {l2_turns}/{self.max_l2_turns})\n\n"
                f"WORKING CONTEXT:\n{working_ctx}\n\n"
                + (
                    "This is your FINAL action turn — finish any last verification or call `done` now."
                    if remaining <= 1
                    else "Choose your next tool call(s)."
                )
            )
            resp = await asyncio.to_thread(
                chat_completion,
                client,
                self.llm_model,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                tracker,
                tools,
                0.0,
                max_tokens=self.max_output_tokens,
            )
            choice = resp.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            msg = choice.message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:
                txt = (msg.content or "").strip()
                if finish_reason == "length":
                    obs_txt = (
                        "OUTPUT TRUNCATED (hit max_output_tokens): Your response ended before emitting a tool call. "
                        "Keep thoughts brief and emit a tool call directly."
                    )
                    if txt:
                        obs_txt = f"{obs_txt}\n[Partial output]: {txt[:400]}"
                    thought_meta: dict[str, Any] = {"finish_reason": finish_reason, "truncated": True}
                else:
                    obs_txt = txt[:800]
                    thought_meta = {"finish_reason": finish_reason}
                await asyncio.to_thread(ctx.add_step, step_id, "agent", "thought", obs_txt, thought_meta, tracker)
                trace_log.append({
                    "turn": total_llm_turns,
                    "step": step_id,
                    "tool": "thought",
                    "chars": len(txt),
                    "finish_reason": finish_reason,
                    "truncated": finish_reason == "length",
                })
                step_id += 1
                action_turns += 1
                continue

            reasoning = (msg.content or "").strip()[:800]
            turn_had_action = False
            turn_had_l2 = False

            for tc_idx, tc in enumerate(tool_calls):
                fn = tc.function.name
                json_parse_error = False
                try:
                    parsed_args = json.loads(tc.function.arguments or "{}")
                    if isinstance(parsed_args, dict):
                        args = parsed_args
                    else:
                        args = {}
                        json_parse_error = True
                except Exception:
                    args = {}
                    json_parse_error = True

                step_meta: dict[str, Any] = {"finish_reason": finish_reason}
                thought_prefix = ""
                if tc_idx == 0 and reasoning:
                    step_meta["reasoning"] = reasoning
                    thought_prefix = f"[THOUGHT] {reasoning[:400]}\n"

                if fn == "done":
                    summary = str(args.get("summary", "")).strip()
                    await asyncio.to_thread(
                        ctx.add_step,
                        step_id,
                        "agent",
                        f"{thought_prefix}done()",
                        summary[:500],
                        step_meta,
                        tracker,
                    )
                    trace_log.append({
                        "turn": total_llm_turns,
                        "step": step_id,
                        "tool": "done",
                        "chars": len(summary),
                        "finish_reason": finish_reason,
                    })
                    step_id += 1
                    turn_had_action = True
                    finished = True
                    break
                elif fn == "run_bash":
                    cmd = str(args.get("command", "") or "").strip()
                    if json_parse_error or not cmd:
                        reason = (
                            f"malformed/truncated JSON arguments (finish_reason={finish_reason})"
                            if json_parse_error
                            else f"empty command argument (finish_reason={finish_reason})"
                        )
                        obs = (
                            f"TOOL CALL ERROR: `run_bash` was NOT executed due to {reason}. "
                            "Your tool call was empty or truncated (likely invalid JSON escaping or hitting max_output_tokens). "
                            "Retry with valid JSON; if writing a large file or script, write it in smaller chunks."
                        )
                        step_meta["malformed_tool"] = True
                        step_meta["json_parse_error"] = json_parse_error
                        await asyncio.to_thread(
                            ctx.add_step,
                            step_id,
                            "bash",
                            f"{thought_prefix}run_bash(<malformed/empty>)",
                            obs,
                            step_meta,
                            tracker,
                        )
                        trace_log.append({
                            "turn": total_llm_turns,
                            "step": step_id,
                            "tool": "run_bash",
                            "cmd": cmd[:140],
                            "cmd_len": len(cmd),
                            "exit_code": None,
                            "finish_reason": finish_reason,
                            "malformed_tool": True,
                            "chars": len(obs),
                            "spilled": False,
                        })
                        step_id += 1
                        turn_had_action = True
                        continue

                    try:
                        tout = min(180, max(5, int(args.get("timeout_sec", 60) or 60)))
                    except (TypeError, ValueError):
                        tout = 60
                    exit_code: int | None = None
                    try:
                        res = await environment.exec(cmd, timeout_sec=tout)
                        exit_code = res.return_code
                        out_parts = [f"exit_code={res.return_code}"]
                        if res.stdout:
                            out_parts.append(f"STDOUT:\n{res.stdout[:24000]}")
                        if res.stderr:
                            out_parts.append(f"STDERR:\n{res.stderr[:12000]}")
                        obs = "\n".join(out_parts)
                    except Exception as e:
                        obs = f"EXEC ERROR: {e}"
                        step_meta["exec_error"] = str(e)[:200]
                    step_meta["exit_code"] = exit_code
                    action_str = f"{thought_prefix}{cmd[:12000]}"
                    await asyncio.to_thread(ctx.add_step, step_id, "bash", action_str, obs, step_meta, tracker)
                    trace_log.append({
                        "turn": total_llm_turns,
                        "step": step_id,
                        "tool": "run_bash",
                        "cmd": cmd[:140],
                        "cmd_len": len(cmd),
                        "exit_code": exit_code,
                        "finish_reason": finish_reason,
                        "chars": len(obs),
                        "spilled": can_repl and len(obs) > self.spill_chars,
                    })
                    step_id += 1
                    turn_had_action = True
                elif fn == "drill_down" and can_drill:
                    try:
                        sid = int(args.get("step_id", 0))
                    except (TypeError, ValueError):
                        sid = -1
                    obs = ctx.store.drill_down(sid, max_chars=3600)
                    await asyncio.to_thread(
                        ctx.add_step,
                        step_id,
                        "drill_down",
                        f"{thought_prefix}drill_down({sid})",
                        obs,
                        step_meta,
                        tracker,
                    )
                    trace_log.append({
                        "turn": total_llm_turns,
                        "step": step_id,
                        "tool": "drill_down",
                        "target": sid,
                        "chars": len(obs),
                        "finish_reason": finish_reason,
                    })
                    step_id += 1
                    turn_had_l2 = True
                elif fn == "drill_down_group" and can_drill:
                    gid = str(args.get("group_id", ""))
                    obs = ctx.store.drill_down_group(gid)
                    await asyncio.to_thread(
                        ctx.add_step,
                        step_id,
                        "drill_down",
                        f"{thought_prefix}drill_down_group({gid})",
                        obs,
                        step_meta,
                        tracker,
                    )
                    trace_log.append({
                        "turn": total_llm_turns,
                        "step": step_id,
                        "tool": "drill_down_group",
                        "target": gid,
                        "chars": len(obs),
                        "finish_reason": finish_reason,
                    })
                    step_id += 1
                    turn_had_l2 = True
                elif fn == "python_repl" and can_repl:
                    code = str(args.get("code", ""))
                    obs = ctx.repl.run(code)
                    await asyncio.to_thread(
                        ctx.add_step,
                        step_id,
                        "python_repl",
                        f"{thought_prefix}python_repl({code[:140]})",
                        obs,
                        step_meta,
                        tracker,
                    )
                    trace_log.append({
                        "turn": total_llm_turns,
                        "step": step_id,
                        "tool": "python_repl",
                        "code": code[:100],
                        "chars": len(obs),
                        "finish_reason": finish_reason,
                    })
                    step_id += 1
                    turn_had_l2 = True
                else:
                    await asyncio.to_thread(
                        ctx.add_step,
                        step_id,
                        "tool",
                        f"{thought_prefix}{fn}",
                        f"Unknown tool: {fn}",
                        step_meta,
                        tracker,
                    )
                    trace_log.append({
                        "turn": total_llm_turns,
                        "step": step_id,
                        "tool": fn,
                        "chars": len(f"Unknown tool: {fn}"),
                        "finish_reason": finish_reason,
                    })
                    step_id += 1
                    turn_had_action = True

            # Decoupled turn accounting: pure L2 lookup turns do not consume container action_turns
            if turn_had_action:
                action_turns += 1
            elif turn_had_l2:
                l2_turns += 1
            else:
                action_turns += 1

            if finished:
                break

        elapsed = round(time.time() - t0, 2)
        u = tracker.to_dict()
        st = ctx.stats()

        context.n_input_tokens = tracker.total_input_tokens
        context.n_output_tokens = tracker.completion_tokens + tracker.compaction_completion_tokens
        context.cost_usd = round(tracker.total_cost_usd, 6)
        context.metadata = {
            "arm": self.arm,
            "version": self.version(),
            "model": self.llm_model,
            "turns_used": action_turns,
            "l2_turns_used": l2_turns,
            "total_llm_turns": total_llm_turns,
            "steps_logged": step_id,
            "finished": finished,
            "elapsed_s": elapsed,
            "config": {
                "max_turns": self.max_turns,
                "max_l2_turns": self.max_l2_turns,
                "max_output_tokens": self.max_output_tokens,
                "spill_chars": self.spill_chars,
                "engage_chars": self.engage_chars,
                "extra_kwargs": self.extra_kwargs,
            },
            "usage": u,
            "ctx_stats": st,
        }

        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "active_memory_metrics.json").write_text(json.dumps(context.metadata, indent=2))
            (self.logs_dir / "trace_summary.json").write_text(json.dumps(trace_log, indent=2))
        except Exception:
            pass
        finally:
            try:
                client.close()
            except Exception:
                pass
            try:
                conn = getattr(getattr(ctx, "store", None), "_conn", None)
                if conn is not None:
                    conn.close()
            except Exception:
                pass
