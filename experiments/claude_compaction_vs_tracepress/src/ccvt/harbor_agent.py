"""Harbor 0.28 BaseAgent comparing Claude native compaction vs. TracePress on Terminal-Bench 2.0 (OpenRouter).

Arms (same backbone model `anthropic/claude-sonnet-5.5` on OpenRouter, identical `run_bash` + `done` tools):
  * `claude_compact`    : native OpenRouter `compact-2026-01-12` (trigger=50,000 input tokens).
  * `tracepress_tiered` : real TracePress (`Haiku 5.5` lm_map -> `Sonnet 5.5` lm_reduce) triggered at the
                          exact same 50,000-token threshold (keeping last `keep_turns=2` turns verbatim +
                          lossless `drill_down(step_id, pattern=...)` over archived bash outputs).
  * `tracepress_compact`: same-model Sonnet 5.5 TracePress variant (optional).

Thread-safety: Harbor runs `-n 4` trials concurrently via asyncio inside one process; a module-level lock
guards `TracePressEngine.compact_agent_steps` + `tp.last_run()` so every trial gets exact usage accounting.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from ccvt.claude_client import ClaudeRunner, content_to_dicts, messages_chars, split_turns
from ccvt.config import UsageLedger
from ccvt.tracepress_engine import TracePressEngine

_TP_LOCK = threading.Lock()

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

BASH_TOOLS: list[dict[str, Any]] = [
    {
        "name": "run_bash",
        "description": (
            "Execute a bash command inside the Linux container sandbox and return exit code, stdout, and stderr. "
            "Use this for ALL container work (reading files, editing code, running builds/tests/python3). "
            "Each call runs in a fresh shell (use `cd ... && ...` if needed)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute inside the container"},
                "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 90, max 240)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "done",
        "description": "Call this ONLY when you have finished the task and verified your solution in the container.",
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Brief summary of what was completed and verified"},
            },
            "required": ["summary"],
        },
    },
]

DRILL_TOOL: dict[str, Any] = {
    "name": "drill_down",
    "description": (
        "Inspect verbatim lines from an earlier compacted container command output [#step_id]. "
        "Pass optional `pattern` (case-insensitive substring) to filter long build/test logs cleanly."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "step_id": {"type": "integer"},
            "pattern": {"type": "string", "description": "Optional substring filter"},
        },
        "required": ["step_id"],
    },
}

SYSTEM = (
    "You are an expert Linux systems & software engineering agent solving a Terminal-Bench task inside a real "
    "Docker container. Use `run_bash` methodically to inspect files, implement fixes, compile, and run tests. "
    "Always verify your final solution against all task requirements before calling `done`."
)


class CCVTHarborAgent(BaseAgent):
    """Harbor custom agent comparing Claude native compaction vs. TracePress on Terminal-Bench 2.0."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        arm: str = "claude_compact",
        max_turns: int = 50,
        trigger_tokens: int = 50_000,
        keep_turns: int = 2,
        map_model: str = "anthropic/claude-haiku-5.5",
        **kwargs: Any,
    ) -> None:
        base_kwargs = {k: v for k, v in kwargs.items() if k in _BASE_AGENT_KWARGS}
        super().__init__(logs_dir=logs_dir, model_name=model_name, **base_kwargs)
        self.arm = str(arm)
        self.max_turns = int(max_turns)
        self.trigger_tokens = int(trigger_tokens)
        self.keep_turns = int(keep_turns)
        self.map_model = str(map_model)
        m = model_name or "anthropic/claude-sonnet-5.5"
        if m.startswith("openrouter/"):
            m = m[len("openrouter/") :]
        self.llm_model = m

    @staticmethod
    def name() -> str:
        return "ccvt-harbor"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        t0 = time.time()
        ledger = UsageLedger()
        runner = ClaudeRunner(self.llm_model, provider="openrouter")
        is_tp = self.arm.startswith("tracepress")
        is_claude_compact = self.arm.startswith("claude_compact")
        tp_map = self.map_model if self.arm in ("tracepress_tiered", "tracepress_haiku_map") else self.llm_model
        engine = TracePressEngine(self.llm_model, tp_map, provider="openrouter") if is_tp else None

        tools = BASH_TOOLS + ([DRILL_TOOL] if is_tp else [])
        system = SYSTEM + (
            " Older bash command outputs may be compacted by TracePress into a [#step_id]-indexed digest; "
            "call `drill_down(step_id, pattern=...)` whenever you need exact verbatim lines from an earlier command."
            if is_tp
            else ""
        )

        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"TASK INSTRUCTION:\n{instruction}\n\nBegin solving the task in the container."}
        ]
        archive: dict[int, dict[str, Any]] = {}
        step_counter = 0
        digested_upto = 0
        digest = ""
        pending_steps_per_pair: list[list[int]] = []
        turns_used = 0
        drill_downs = 0
        finished = False
        err = ""
        summary_chars: list[int] = []
        last_added_chars = 0
        peak_input_tokens = 0
        trace_log: list[dict[str, Any]] = []

        def _compact_tp_sync(new_steps: list[dict[str, Any]], prior: str) -> str:
            assert engine is not None
            with _TP_LOCK:
                return engine.compact_agent_steps(
                    f"Solve this Linux/coding task:\n{instruction[:1200]}\n"
                    "Preserve exact file paths, code changes, command exit codes, compiler/test errors, "
                    "key findings, and ruled-out dead ends citing [#step_id].",
                    new_steps,
                    prior,
                    ledger,
                )

        try:
            for turn in range(self.max_turns):
                turns_used = turn + 1
                # TracePress history compaction at the exact same 50K-token trigger
                if is_tp:
                    n_pairs = (len(messages) - 1) // 2
                    est_tok = max(
                        int(messages_chars(messages) / 3.5),
                        runner.last_message_input_tokens + int(last_added_chars / 3.5),
                    )
                    if n_pairs > self.keep_turns and est_tok >= self.trigger_tokens:
                        head, tail = split_turns(messages, self.keep_turns)
                        n_head_pairs = (len(head) - 1) // 2
                        dropped_ids = [sid for ids in pending_steps_per_pair[:n_head_pairs] for sid in ids]
                        new_steps = [archive[i] for i in dropped_ids if i >= digested_upto]
                        if new_steps:
                            digest = await asyncio.to_thread(_compact_tp_sync, new_steps, digest)
                            digested_upto = max(dropped_ids) + 1
                            summary_chars.append(len(digest))
                            first = {
                                "role": "user",
                                "content": (
                                    f"TASK INSTRUCTION:\n{instruction}\n\n"
                                    "Earlier container turns were compacted by TracePress (facts cite [#step_id]; "
                                    f"use drill_down(step_id, pattern=...) for verbatim output):\n\n{digest}\n\n"
                                    "Continue solving and verifying the task."
                                ),
                            }
                            messages = [first] + tail
                            pending_steps_per_pair = pending_steps_per_pair[n_head_pairs:]
                            runner.last_message_input_tokens = int(messages_chars(messages) / 3.5)

                resp = await asyncio.to_thread(
                    runner.create,
                    system=system,
                    messages=messages,
                    ledger=ledger,
                    tools=tools,
                    max_tokens=16384,
                    threshold_tokens=self.trigger_tokens if is_claude_compact else None,
                )
                peak_input_tokens = max(peak_input_tokens, runner.last_message_input_tokens)
                for b in resp.content:
                    if getattr(b, "type", None) == "compaction":
                        summary_chars.append(len(getattr(b, "content", "") or ""))
                messages.append({"role": "assistant", "content": content_to_dicts(resp.content)})
                tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
                if not tool_uses:
                    messages.append(
                        {"role": "user", "content": "Continue using `run_bash` or call `done` once verified."}
                    )
                    pending_steps_per_pair.append([])
                    last_added_chars = 80
                    continue

                results: list[dict[str, Any]] = []
                ids_this_pair: list[int] = []
                added_chars = 0
                for tu in tool_uses:
                    args = tu.input if isinstance(tu.input, dict) else {}
                    if tu.name == "done":
                        finished = True
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "DONE_RECORDED"})
                        trace_log.append({"turn": turns_used, "tool": "done"})
                        continue
                    if tu.name == "drill_down" and is_tp:
                        drill_downs += 1
                        st = archive.get(int(args.get("step_id", -1)))
                        if not st:
                            obs = "No such archived step."
                        else:
                            pat = str(args.get("pattern", "")).strip().lower()
                            raw_obs = st["observation"]
                            if pat:
                                matched = [ln for ln in raw_obs.splitlines() if pat in ln.lower()]
                                obs = (
                                    f"[#{st['step_id']}] {st['action'][:200]} (filtered '{pat}', {len(matched)} lines):\n"
                                    + "\n".join(matched[:60])
                                )[:16_000]
                            else:
                                obs = f"[#{st['step_id']}] {st['action'][:200]}\n{raw_obs[:16_000]}"
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": obs})
                        added_chars += len(obs)
                        trace_log.append({"turn": turns_used, "tool": "drill_down", "chars": len(obs)})
                        continue

                    if tu.name == "run_bash":
                        cmd = str(args.get("command", ""))
                        if not cmd.strip():
                            obs = (
                                "ERROR: empty `command` received (likely due to max_tokens truncation of a very "
                                "large tool call). Split large file writes into smaller commands."
                            )
                        else:
                            try:
                                tout = min(240, max(5, int(args.get("timeout_sec", 90) or 90)))
                            except (TypeError, ValueError):
                                tout = 90
                            try:
                                res = await asyncio.wait_for(
                                    environment.exec(cmd, timeout_sec=tout),
                                    timeout=tout + 30,
                                )
                                parts = [f"exit_code={res.return_code}"]
                                if res.stdout:
                                    parts.append(f"STDOUT:\n{res.stdout[:60_000]}")
                                if res.stderr:
                                    parts.append(f"STDERR:\n{res.stderr[:25_000]}")
                                obs = "\n".join(parts)
                            except TimeoutError:
                                obs = f"EXEC TIMEOUT after {tout}s"
                            except Exception as e:  # noqa: BLE001
                                obs = f"EXEC ERROR: {e}"
                        sid = step_counter
                        step_counter += 1
                        step_rec = {"step_id": sid, "action": cmd[:4000], "observation": obs}
                        archive[sid] = step_rec
                        ids_this_pair.append(sid)
                        display_obs = f"[#{sid}] {obs}" if is_tp else obs
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": display_obs})
                        added_chars += len(display_obs)
                        trace_log.append(
                            {
                                "turn": turns_used,
                                "step": sid,
                                "tool": "run_bash",
                                "cmd": cmd[:120],
                                "stop_reason": getattr(resp, "stop_reason", None),
                                "chars": len(obs),
                            }
                        )
                    else:
                        obs = f"Unknown tool: {tu.name}"
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": obs})
                        added_chars += len(obs)

                messages.append({"role": "user", "content": results})
                pending_steps_per_pair.append(ids_this_pair)
                last_added_chars = added_chars
                if finished:
                    break
        except asyncio.CancelledError:
            err = "CancelledError: agent run cancelled (timeout)"
            raise
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            try:
                runner.client.close()
            except Exception:  # noqa: BLE001
                pass
            elapsed = round(time.time() - t0, 2)
            u = ledger.to_dict()
            context.n_input_tokens = ledger.total_input_tokens
            context.n_output_tokens = ledger.total_output_tokens
            context.cost_usd = round(ledger.total_cost_usd, 6)
            context.metadata = {
                "arm": self.arm,
                "model": self.llm_model,
                "map_model": tp_map if is_tp else None,
                "turns_used": turns_used,
                "steps_logged": step_counter,
                "drill_downs": drill_downs,
                "finished": finished,
                "peak_input_tokens": peak_input_tokens,
                "summary_chars": summary_chars,
                "elapsed_s": elapsed,
                "error": err,
                "usage": u,
            }
            try:
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                (self.logs_dir / "ccvt_metrics.json").write_text(json.dumps(context.metadata, indent=2))
                (self.logs_dir / "trace_summary.json").write_text(json.dumps(trace_log, indent=2))
            except Exception:  # noqa: BLE001
                pass
