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
import re
import threading
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from ccvt.claude_client import ClaudeRunner, choose_keep_turns, content_to_dicts, messages_chars, split_turns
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


def _as_bool(v: Any, default: bool = True) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def extract_assistant_text(content: Any) -> str:
    """Extract assistant reasoning/plan text blocks (excluding thinking, compaction, and tool_use)."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for b in content:
        btype = b.get("type") if isinstance(b, dict) else getattr(b, "type", None)
        if btype == "text":
            txt = b.get("text") if isinstance(b, dict) else getattr(b, "text", "")
            if txt and str(txt).strip():
                parts.append(str(txt).strip())
    return "\n".join(parts)


_HEREDOC_OR_WRITE_RE = re.compile(r"(?:<<|>>?)\s*\S")
_READ_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)"
    r"(?P<cmd>cat|sed|head|tail|nl|less)\b"
    r"(?P<rest>[^;&|\n]*)"
)
_SED_RANGE_RE = re.compile(r"\b(\d+,\d+p|\d+p)\b")
_FLAG_WITH_ARG = frozenset({"-n", "-c", "-e", "-f"})


def extract_file_read_targets(cmd: str) -> list[str]:
    """Deterministically parse read-only file targets from bash commands for amnesia/re-read telemetry.

    Returns canonical keys like `path` or `path:1,400p`. Skips shell redirection writes (`cat > f`, `cat <<EOF`).
    """
    if not cmd or not cmd.strip():
        return []
    targets: list[str] = []
    # Strip heredoc bodies so code inside `cat > foo <<'EOF' ... EOF` is never scanned as read commands
    first_line_segments = []
    in_heredoc = False
    delim = ""
    for line in cmd.splitlines():
        if in_heredoc:
            if line.strip() == delim:
                in_heredoc = False
            continue
        m_hd = re.search(r"<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?", line)
        if m_hd:
            in_heredoc = True
            delim = m_hd.group(1)
            continue
        first_line_segments.append(line)
    cleaned = "\n".join(first_line_segments)

    for m in _READ_CMD_RE.finditer(cleaned):
        c = m.group("cmd")
        rest = m.group("rest")
        # Ignore write/edit invocations (`cat > foo`, `sed -i ...`)
        if _HEREDOC_OR_WRITE_RE.search(rest):
            continue
        if c == "sed" and re.search(r"(?:^|\s)-i\b", rest):
            continue
        tokens = rest.split()
        slice_tag = ""
        if c == "sed":
            sm = _SED_RANGE_RE.search(rest)
            if sm:
                slice_tag = sm.group(1)
        skip_next = False
        for tok in tokens:
            if skip_next:
                skip_next = False
                continue
            if tok in _FLAG_WITH_ARG:
                skip_next = True
                continue
            if tok.startswith("-"):
                continue
            # Skip sed expressions like '1,400p' or 's/a/b/'
            t = tok.strip("'\"")
            if not t or t.startswith("$") or "=" in t:
                continue
            if c == "sed" and (_SED_RANGE_RE.fullmatch(t) or t.startswith("s/") or t.endswith("p")):
                continue
            if "/" in t or "." in t:
                key = f"{t}:{slice_tag}" if slice_tag else t
                targets.append(key)
    return targets


def build_epoch_first_message(
    instruction: str,
    epoch_blocks: list[dict[str, Any]],
    *,
    enable_drill_down: bool = True,
) -> dict[str, Any]:
    """Build messages[0] with immutable instruction + append-only epoch blocks for prefix caching."""
    drill_hint = (
        " Earlier epochs cite [#step_id]; call `drill_down(step_id, pattern=...)` for exact verbatim lines."
        if enable_drill_down
        else ""
    )
    blocks: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"TASK INSTRUCTION:\n{instruction}\n\n"
                f"Earlier container turns have been compacted into immutable epoch checkpoints below.{drill_hint}"
            ),
        }
    ]
    for ep in epoch_blocks:
        blocks.append(
            {
                "type": "text",
                "text": (
                    f"=== COMPACTED EPOCH {ep['epoch']} (steps #{ep['sid_lo']}..#{ep['sid_hi']}) ===\n"
                    f"{ep['digest']}"
                ),
            }
        )
    return {"role": "user", "content": blocks}


def save_fork_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2))


def load_fork_state(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


class CCVTHarborAgent(BaseAgent):
    """Harbor custom agent comparing Claude native compaction vs. TracePress on container benchmarks."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        arm: str = "claude_compact",
        max_turns: int = 50,
        trigger_tokens: int = 50_000,
        keep_turns: int = 2,
        map_model: str = "anthropic/claude-haiku-5.5",
        enable_prompt_cache: bool | str = True,
        append_only: bool | str = True,
        enable_drill_down: bool | str = True,
        stop_at_tokens: int | str | None = None,
        fork_state_path: str | None = None,
        fork_workspace_tar: str | None = None,
        **kwargs: Any,
    ) -> None:
        base_kwargs = {k: v for k, v in kwargs.items() if k in _BASE_AGENT_KWARGS}
        super().__init__(logs_dir=logs_dir, model_name=model_name, **base_kwargs)
        self.arm = str(arm)
        self.max_turns = int(max_turns)
        self.trigger_tokens = int(trigger_tokens)
        self.keep_turns = int(keep_turns)
        self.map_model = str(map_model)
        self.enable_prompt_cache = _as_bool(enable_prompt_cache, default=True)
        self.append_only = _as_bool(append_only, default=True)
        self.enable_drill_down = _as_bool(enable_drill_down, default=True)
        self.stop_at_tokens = int(stop_at_tokens) if stop_at_tokens not in (None, "", "None") else None
        self.fork_state_path = str(fork_state_path) if fork_state_path not in (None, "", "None") else None
        self.fork_workspace_tar = str(fork_workspace_tar) if fork_workspace_tar not in (None, "", "None") else None
        m = model_name or "anthropic/claude-sonnet-5.5"
        if m.startswith("openrouter/"):
            m = m[len("openrouter/") :]
        self.llm_model = m

    @staticmethod
    def name() -> str:
        return "ccvt-harbor"

    def version(self) -> str | None:
        return "0.2.0"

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
        is_prefix_capture = self.arm == "prefix_capture"
        is_tp = self.arm.startswith("tracepress")
        is_claude_compact = self.arm.startswith("claude_compact")
        tp_map = self.map_model if ("tiered" in self.arm or "haiku" in self.arm) else self.llm_model
        engine = TracePressEngine(self.llm_model, tp_map, provider="openrouter") if is_tp else None

        use_drill = is_tp and self.enable_drill_down
        tools = BASH_TOOLS + ([DRILL_TOOL] if use_drill else [])
        system = SYSTEM + (
            " Older bash command outputs may be compacted by TracePress into [#step_id]-indexed epoch checkpoints; "
            "call `drill_down(step_id, pattern=...)` whenever you need exact verbatim lines from an earlier command."
            if use_drill
            else ""
        )

        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"TASK INSTRUCTION:\n{instruction}\n\nBegin solving the task in the container."}
        ]
        archive: dict[int, dict[str, Any]] = {}
        step_counter = 0
        digested_upto = 0
        digest = ""
        epoch_blocks: list[dict[str, Any]] = []
        pending_steps_per_pair: list[list[int]] = []
        turns_used = 0
        pre_fork_turns = 0
        drill_downs = 0
        drill_down_hits = 0
        finished = False
        err = ""
        summary_chars: list[int] = []
        epoch_chars: list[int] = []
        compaction_turns: list[int] = []
        compaction_latencies_s: list[float] = []
        last_added_chars = 0
        peak_input_tokens = 0
        trace_log: list[dict[str, Any]] = []
        seen_file_reads: set[str] = set()
        file_reads_total = 0
        file_rereads_total = 0
        file_reads_post_compaction = 0
        file_rereads_post_compaction = 0
        checkpoint_saved = False
        workspace_restored = False

        # Optional counterfactual fork resume: both arms start from identical container + message prefix
        if self.fork_state_path:
            fork_path = Path(self.fork_state_path)
            st = load_fork_state(fork_path)
            messages = st["messages"]
            archive = {int(k): v for k, v in st["archive"].items()}
            step_counter = int(st["step_counter"])
            pending_steps_per_pair = [list(x) for x in st["pending_steps_per_pair"]]
            pre_fork_turns = int(st.get("turns_used", 0))
            last_added_chars = int(st.get("last_added_chars", 0))
            runner.last_message_input_tokens = int(st.get("last_message_input_tokens", 0))
            peak_input_tokens = int(st.get("peak_input_tokens", 0))
            seen_file_reads = set(st.get("seen_file_reads", []))
            trace_log = list(st.get("trace_log", []))
            ws_tar_cand = (
                Path(self.fork_workspace_tar)
                if self.fork_workspace_tar
                else (
                    Path(st["workspace_tar"])
                    if st.get("workspace_tar")
                    else fork_path.parent / "fork_workspace.tar.gz"
                )
            )
            if ws_tar_cand.exists():
                await environment.upload_file(ws_tar_cand, "/tmp/_ccvt_fork_ws.tar.gz")
                await asyncio.wait_for(
                    environment.exec("tar -xzf /tmp/_ccvt_fork_ws.tar.gz -C / && rm -f /tmp/_ccvt_fork_ws.tar.gz", timeout_sec=120),
                    timeout=150,
                )
                workspace_restored = True

        def _compact_tp_sync(new_steps: list[dict[str, Any]], prior: str, epoch_idx: int) -> str:
            assert engine is not None
            with _TP_LOCK:
                if self.append_only:
                    return engine.compact_coding_epoch(
                        instruction[:1500],
                        epoch_idx,
                        new_steps,
                        ledger,
                    )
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
                est_tok = max(
                    int(messages_chars(messages) / 3.5),
                    runner.last_message_input_tokens + int(last_added_chars / 3.5),
                )

                # Optional prefix-capture checkpoint mode (stop BEFORE first compaction so both arms can fork identically)
                if (is_prefix_capture or self.stop_at_tokens is not None) and self.stop_at_tokens:
                    if est_tok >= self.stop_at_tokens and turns_used > 1:
                        ws_tar_local = self.logs_dir / "fork_workspace.tar.gz"
                        ws_tar_str = ""
                        try:
                            snap_cmd = (
                                "DIRS=''; for d in /app /workspace; do [ -d \"$d\" ] && DIRS=\"$DIRS ${d#/}\"; done; "
                                "if [ -n \"$DIRS\" ]; then "
                                "tar -czf /tmp/_ccvt_fork_ws.tar.gz -C / "
                                "--exclude='__pycache__' --exclude='target/debug' --exclude='target/release/incremental' "
                                "$DIRS && echo SNAP_OK; fi"
                            )
                            sres = await asyncio.wait_for(environment.exec(snap_cmd, timeout_sec=120), timeout=150)
                            if sres.return_code == 0 and "SNAP_OK" in (sres.stdout or ""):
                                self.logs_dir.mkdir(parents=True, exist_ok=True)
                                await environment.download_file("/tmp/_ccvt_fork_ws.tar.gz", ws_tar_local)
                                ws_tar_str = str(ws_tar_local)
                        except Exception:  # noqa: BLE001
                            ws_tar_str = ""
                        save_fork_state(
                            self.logs_dir / "fork_state.json",
                            {
                                "instruction": instruction,
                                "messages": messages,
                                "archive": {str(k): v for k, v in archive.items()},
                                "step_counter": step_counter,
                                "pending_steps_per_pair": pending_steps_per_pair,
                                "turns_used": pre_fork_turns + turns_used - 1,
                                "last_added_chars": last_added_chars,
                                "last_message_input_tokens": runner.last_message_input_tokens,
                                "peak_input_tokens": peak_input_tokens,
                                "seen_file_reads": sorted(seen_file_reads),
                                "trace_log": trace_log,
                                "workspace_tar": ws_tar_str,
                            },
                        )
                        checkpoint_saved = True
                        finished = True
                        break

                # TracePress history compaction at the matched token threshold
                if is_tp:
                    n_pairs = (len(messages) - 1) // 2
                    eff_keep = choose_keep_turns(messages, self.keep_turns, self.trigger_tokens)
                    if n_pairs > eff_keep and est_tok >= self.trigger_tokens:
                        head, tail = split_turns(messages, eff_keep)
                        n_head_pairs = (len(head) - 1) // 2
                        dropped_ids = [sid for ids in pending_steps_per_pair[:n_head_pairs] for sid in ids]
                        new_steps = [archive[i] for i in dropped_ids if i >= digested_upto]
                        if new_steps:
                            ct0 = time.time()
                            epoch_idx = len(epoch_blocks) + 1
                            ep_digest = await asyncio.to_thread(_compact_tp_sync, new_steps, digest, epoch_idx)
                            compaction_latencies_s.append(round(time.time() - ct0, 2))
                            compaction_turns.append(pre_fork_turns + turns_used)
                            digested_upto = max(dropped_ids) + 1
                            if self.append_only:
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
                                    instruction, epoch_blocks, enable_drill_down=use_drill
                                )
                            else:
                                digest = ep_digest
                                epoch_chars.append(len(digest))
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

                prev_comp_events = ledger.compaction_events
                call_t0 = time.time()
                resp = await asyncio.to_thread(
                    runner.create,
                    system=system,
                    messages=messages,
                    ledger=ledger,
                    tools=tools,
                    max_tokens=16384,
                    threshold_tokens=self.trigger_tokens if is_claude_compact else None,
                    enable_prompt_cache=self.enable_prompt_cache,
                )
                call_elapsed = round(time.time() - call_t0, 2)
                if ledger.compaction_events > prev_comp_events:
                    compaction_turns.append(pre_fork_turns + turns_used)
                    compaction_latencies_s.append(call_elapsed)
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
                    messages.append(
                        {"role": "user", "content": "Continue using `run_bash` or call `done` once verified."}
                    )
                    pending_steps_per_pair.append([])
                    last_added_chars = 80
                    continue

                results: list[dict[str, Any]] = []
                ids_this_pair: list[int] = []
                added_chars = 0
                has_compacted_so_far = ledger.compaction_events > 0
                for tu in tool_uses:
                    args = tu.input if isinstance(tu.input, dict) else {}
                    if tu.name == "done":
                        finished = True
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "DONE_RECORDED"})
                        trace_log.append({"turn": pre_fork_turns + turns_used, "tool": "done"})
                        continue
                    if tu.name == "drill_down" and use_drill:
                        drill_downs += 1
                        try:
                            st = archive.get(int(args.get("step_id", -1)))
                        except (TypeError, ValueError):
                            st = None
                        if not st:
                            obs = "No such archived step."
                        else:
                            pat = str(args.get("pattern", "")).strip().lower()
                            raw_obs = st["observation"]
                            if pat:
                                matched = [ln for ln in raw_obs.splitlines() if pat in ln.lower()]
                                if matched:
                                    drill_down_hits += 1
                                obs = (
                                    f"[#{st['step_id']}] {st['action'][:200]} (filtered '{pat}', {len(matched)} lines):\n"
                                    + "\n".join(matched[:60])
                                )[:16_000]
                            else:
                                drill_down_hits += 1
                                obs = f"[#{st['step_id']}] {st['action'][:200]}\n{raw_obs[:16_000]}"
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": obs})
                        added_chars += len(obs)
                        trace_log.append({"turn": pre_fork_turns + turns_used, "tool": "drill_down", "chars": len(obs)})
                        continue

                    if tu.name == "run_bash":
                        cmd = str(args.get("command", ""))
                        if not cmd.strip():
                            obs = (
                                "ERROR: empty `command` received (likely due to max_tokens truncation of a very "
                                "large tool call). Split large file writes into smaller commands."
                            )
                        else:
                            # Track file-read & post-compaction re-read telemetry identically across all arms
                            for tgt in extract_file_read_targets(cmd):
                                file_reads_total += 1
                                is_reread = tgt in seen_file_reads
                                if is_reread:
                                    file_rereads_total += 1
                                if has_compacted_so_far:
                                    file_reads_post_compaction += 1
                                    if is_reread:
                                        file_rereads_post_compaction += 1
                                seen_file_reads.add(tgt)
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
                        step_rec = {
                            "step_id": sid,
                            "turn": pre_fork_turns + turns_used,
                            "assistant_plan": assistant_plan[:2500] if not ids_this_pair else "",
                            "action": cmd[:4000],
                            "observation": obs,
                        }
                        archive[sid] = step_rec
                        ids_this_pair.append(sid)
                        display_obs = f"[#{sid}] {obs}" if use_drill else obs
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "content": display_obs})
                        added_chars += len(display_obs)
                        trace_log.append(
                            {
                                "turn": pre_fork_turns + turns_used,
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
            context.metadata = {
                "arm": self.arm,
                "model": self.llm_model,
                "map_model": tp_map if is_tp else None,
                "trigger_tokens": self.trigger_tokens,
                "enable_prompt_cache": self.enable_prompt_cache,
                "append_only": self.append_only if is_tp else None,
                "enable_drill_down": use_drill if is_tp else False,
                "forked_from": self.fork_state_path,
                "workspace_restored": workspace_restored,
                "checkpoint_saved": checkpoint_saved,
                "pre_fork_turns": pre_fork_turns,
                "turns_used": turns_used,
                "steps_logged": step_counter,
                "drill_downs": drill_downs,
                "drill_down_hits": drill_down_hits,
                "finished": finished,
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
