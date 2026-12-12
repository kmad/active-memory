"""TracePress pipelines (real `tracepress` library) routed via OpenRouter or direct Anthropic.

Accounting: DSPy's request caches are disabled so every call is paid for and counted. Token usage & exact
OpenRouter cost are read from `tp.last_run()` (RunStats) after each `collect()`.
"""

from __future__ import annotations

import re
from typing import Any

import dspy
import pandas as pd
import tracepress as tp

from ccvt.claude_client import normalize_model
from ccvt.config import UsageLedger


def _clip(text: str, n: int) -> str:
    text = text or ""
    if len(text) <= n:
        return text
    h = int(n * 0.65)
    return text[:h] + f"\n...[{len(text) - n} chars clipped]...\n" + text[-(n - h):]


def _tp_spec(model: str, provider: str) -> str:
    norm = normalize_model(model, provider)
    if provider == "openrouter":
        return f"openrouter:{norm}"
    return f"anthropic/{norm}"


class TracePressEngine:
    def __init__(
        self,
        model: str = "anthropic/claude-sonnet-5.5",
        map_model: str | None = None,
        *,
        provider: str = "openrouter",
        per_step_chars: int = 8000,
        max_concurrency: int = 12,
    ) -> None:
        try:
            dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
        except Exception:  # noqa: BLE001
            pass
        self.provider = provider
        self.model = normalize_model(model, provider)
        self.map_model = normalize_model(map_model or model, provider)
        self.per_step_chars = per_step_chars
        reduce_spec = _tp_spec(self.model, provider)
        map_spec = _tp_spec(self.map_model, provider)
        tp.configure(
            lm=reduce_spec,
            telemetry=False,
            max_concurrency=max_concurrency,
            request_timeout=60.0,
            reduce_timeout=180.0,
        )
        # Note: omit temperature (Claude 5.5 deprecates temperature); pass high max_tokens so default thinking never truncates.
        self._reduce_lm = tp.LM(reduce_spec, max_tokens=16384)
        self._map_lm = tp.LM(map_spec, max_tokens=8192)

    # ---- accounting ----
    def _record(self, ledger: UsageLedger, stats: Any) -> dict[str, Any]:
        info = {
            "tp_calls": stats.calls,
            "tp_errors": stats.errors,
            "tp_fallbacks": stats.fallbacks,
            "tp_timeouts": stats.timeouts,
        }
        for name, ms in stats.by_model.items():
            cost_override = float(ms.cost_usd) if (ms.cost_usd is not None and ms.cost_usd > 0) else None
            ledger.add(
                name.split("/")[-1],
                ms.prompt_tokens,
                ms.completion_tokens,
                compaction=True,
                cost_override=cost_override,
            )
            ledger.compact_calls += max(0, ms.calls - 1)
        if stats.calls > 0 and stats.errors >= stats.calls:
            raise RuntimeError(f"TracePress failed all {stats.errors}/{stats.calls} LM calls")
        ledger.compaction_events += 1
        return info

    # ---- Suite 1: blind multi-session map -> reduce digest ----
    def compress_multisession_traces(
        self,
        sessions: list[dict[str, Any]],
        ledger: UsageLedger,
        *,
        window_steps: int = 5,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        """Phase 1 (blind to which session will be queried): map windows across ALL sessions -> reduce per session.

        Returns ({session_id: structured_digest}, tp_stats_info).
        """
        rows = []
        for sess in sessions:
            sid_label = str(sess["session_id"])
            goal = _clip(str(sess["question"]), 1000)
            steps = sess["steps"]
            for w_idx, i in enumerate(range(0, len(steps), window_steps)):
                grp = steps[i : i + window_steps]
                span = f"{grp[0]['step_id']}..{grp[-1]['step_id']}"
                body = "\n\n".join(
                    f"[Step {s['step_id']} | {s['actor']}]\n{_clip(s['content'], self.per_step_chars)}"
                    for s in grp
                )
                rows.append(
                    {
                        "session": sid_label,
                        "window": w_idx,
                        "session_goal": goal,
                        "step_span": span,
                        "window_text": body,
                    }
                )
        table = tp.from_pandas(pd.DataFrame(rows), levels=["session", "window"])
        mapped = table.lm_map(
            "session_goal, step_span, window_text -> window_summary, candidate_mistakes",
            instructions=(
                "Summarize this consecutive window of steps from a FAILED multi-agent trace. "
                "Keep concrete facts, tool outputs, and exact step numbers [#k] + base agent names. "
                "In `candidate_mistakes`, list any pivotal errors (wrong plan/delegation, bad search/action, "
                "wrong assumption, unrecovered failure) citing exact [#step_id] and base agent name, or 'none'."
            ),
            lm=self._map_lm,
        )
        reduced = mapped.group_by("session").lm_reduce(
            "step_span, window_summary, candidate_mistakes -> session_digest, top_mistake_candidates",
            instructions=(
                "Synthesize the full failed multi-agent session from its window summaries. "
                "In `session_digest`, write a concise chronological timeline citing [#step_id] and agent names. "
                "In `top_mistake_candidates`, rank the top 3 earliest pivotal errors that derailed the task, "
                "each with exact integer [#step_id], base agent name (e.g. Orchestrator, WebSurfer, FileSurfer, "
                "Coder, ComputerTerminal, Assistant), and a one-sentence justification."
            ),
            lm=self._reduce_lm,
        )
        out_rows = reduced.collect(lineage=False)
        stats = tp.last_run()
        info = self._record(ledger, stats)
        digests: dict[str, str] = {}
        for r in out_rows:
            d = r.to_dict()
            digests[str(d["session"])] = (
                f"### Session {d['session']} Digest\n{d.get('session_digest', '')}\n\n"
                f"### Top Mistake Candidates\n{d.get('top_mistake_candidates', '')}"
            )
        return digests, info

    # ---- Legacy single-trace map -> reduce attribution (kept for compatibility) ----
    def run_attribution_mapreduce(
        self, question: str, steps: list[dict[str, Any]], ledger: UsageLedger
    ) -> dict[str, Any]:
        df = pd.DataFrame(
            [
                {
                    "trial": "t",
                    "step": s["step_id"],
                    "sid": s["step_id"],
                    "actor": s["actor"],
                    "content": _clip(s["content"], self.per_step_chars),
                }
                for s in steps
            ]
        )
        table = tp.from_pandas(df, levels=["trial", "step"])
        goal_note = f"The task the agents were trying to solve: {_clip(question, 1500)}"
        noted = table.lm_map(
            "sid, actor, content -> summary, is_mistake_candidate: bool, issue",
            instructions=(
                goal_note
                + "\nSummarize this single step of a multi-agent trace in one or two sentences, keeping any concrete "
                "facts/numbers. Set is_mistake_candidate=true if the step contains an error and say what in `issue`."
            ),
            lm=self._map_lm,
        )
        reduced = noted.group_by("trial").lm_reduce(
            "sid, actor, summary, is_mistake_candidate, issue -> mistake_step: int, mistake_agent, reason",
            instructions=(
                goal_note
                + "\nGiven per-step notes for a FAILED run, identify the single decisive mistake: the earliest pivotal "
                "error that derailed the task. `mistake_step` must be one of the given sid values; `mistake_agent` "
                "is the base name of the responsible agent."
            ),
            lm=self._reduce_lm,
        )
        rows = reduced.collect(lineage=False)
        stats = tp.last_run()
        info = self._record(ledger, stats)
        if not rows:
            return {"pred_step": None, "pred_agent": "", "reason": "", **info, "error": "empty reduce"}
        r = rows[0].to_dict()
        return {
            "pred_step": _as_int(r.get("mistake_step")),
            "pred_agent": str(r.get("mistake_agent") or ""),
            "reason": str(r.get("reason") or "")[:400],
            **info,
        }

    # ---- Suite 2 & 3: live-agent compaction (lossless chunking — never clips middle of large observations) ----
    def compact_agent_steps(
        self,
        goal: str,
        new_steps: list[dict[str, Any]],
        prior_summary: str,
        ledger: UsageLedger,
        *,
        chunk_chars: int = 24_000,
    ) -> str:
        """Compact newly-archived tool steps into a lineage-indexed working summary.

        Large observations are split cleanly on line boundaries into chunks (no mid-observation truncation),
        mapped in parallel via `lm_map`, dead-end noise chunks are filtered out before `lm_reduce`, and every
        surviving fact retains its `[#step_id]` for lossless `drill_down(step_id)`.
        """
        if not new_steps:
            return prior_summary
        rows: list[dict[str, Any]] = []
        for s in new_steps:
            obs = str(s["observation"] or "")
            if len(obs) <= chunk_chars:
                chunks = [obs]
            else:
                chunks = []
                cur: list[str] = []
                cur_len = 0
                for ln in obs.splitlines(keepends=True):
                    if cur and cur_len + len(ln) > chunk_chars:
                        chunks.append("".join(cur))
                        cur = [ln]
                        cur_len = len(ln)
                    else:
                        cur.append(ln)
                        cur_len += len(ln)
                if cur:
                    chunks.append("".join(cur))
            for ci, ch in enumerate(chunks):
                rows.append(
                    {
                        "trial": "t",
                        "step": s["step_id"],
                        "chunk": ci,
                        "sid": s["step_id"],
                        "tool_call": s["action"],
                        "observation": ch,
                    }
                )
        table = tp.from_pandas(pd.DataFrame(rows), levels=["trial", "step", "chunk"])
        facts = table.lm_map(
            "sid, tool_call, observation -> key_facts, is_dead_end: bool",
            instructions=(
                f"Investigation goal: {_clip(goal, 1200)}\n"
                "Extract ONLY the facts from this tool output chunk that matter for the goal: exact identifiers, "
                "codes, numbers, dates, flags, rules, overrides, contradictions, or authoritative records. "
                "Ignore routine background telemetry noise. Preserve exact verbatim values and codes. "
                "Set is_dead_end=true if this chunk contains ONLY routine telemetry noise/empty/error with zero relevant facts."
            ),
            lm=self._map_lm,
        )
        useful = facts.filter(lambda r: not bool(r.get("is_dead_end", False)))
        merged = useful.group_by("trial").lm_reduce(
            "sid, tool_call, key_facts -> digest",
            instructions=(
                f"Investigation goal: {_clip(goal, 1200)}\n"
                + (
                    f"PRIOR DIGEST (preserve ALL previously recorded authoritative facts/records verbatim unless explicitly superseded):\n{prior_summary}\n\n"
                    if prior_summary
                    else ""
                )
                + "Write an updated working digest as a clean structured bullet list. Cite the source step for every "
                "fact as [#sid]. Preserve EVERY exact identifier, approval code, numeric value, and attribute verbatim."
            ),
            lm=self._reduce_lm,
        )
        out_rows = merged.collect()
        stats = tp.last_run()
        self._record(ledger, stats)
        if not out_rows:
            return prior_summary
        return str(out_rows[0].to_dict().get("digest") or prior_summary)

    # ---- Live coding/container agent: append-only, plan-preserving, domain-neutral epoch compactor ----
    def compact_coding_epoch(
        self,
        goal: str,
        epoch_index: int,
        new_steps: list[dict[str, Any]],
        ledger: UsageLedger,
        *,
        chunk_chars: int = 24_000,
    ) -> str:
        """Compact one newly-archived epoch of coding/container turns into an immutable digest.

        Key properties for defensible live compaction:
          * Append-only: summarizes ONLY `new_steps` (never re-summarizes prior epochs -> zero recursive drift
            and earlier epoch blocks remain prefix-cacheable).
          * Plan-preserving: includes each turn's `assistant_plan` (reasoning/checklist) alongside tool calls
            and observations so plans survive compaction just like in native compaction.
          * Domain-neutral coding schema with `[#sid]` citations for lossless `drill_down(step_id, pattern=...)`.
        """
        if not new_steps:
            return ""
        sid_lo = new_steps[0]["step_id"]
        sid_hi = new_steps[-1]["step_id"]
        rows: list[dict[str, Any]] = []
        for s in new_steps:
            obs = str(s.get("observation") or "")
            plan = _clip(str(s.get("assistant_plan") or ""), 2000)
            action = _clip(str(s.get("action") or ""), 3000)
            for ci, ch in enumerate(_chunk_lines(obs, chunk_chars)):
                rows.append(
                    {
                        "trial": f"e{epoch_index}",
                        "step": s["step_id"],
                        "chunk": ci,
                        "sid": s["step_id"],
                        "assistant_plan": plan if ci == 0 else "",
                        "tool_call": action,
                        "observation": ch,
                    }
                )
        table = tp.from_pandas(pd.DataFrame(rows), levels=["trial", "step", "chunk"])
        facts = table.lm_map(
            "sid, assistant_plan, tool_call, observation -> key_facts, is_dead_end: bool",
            instructions=(
                f"Task goal: {_clip(goal, 1200)}\n"
                "Extract the concrete engineering state from this agent step chunk: exact file paths read/created/"
                "modified, key symbol names/APIs/schemas/line numbers discovered, build or test outcomes with exact "
                "failing test names or compiler/runtime errors, ruled-out approaches, and the assistant's explicit "
                "plan or next steps. Ignore routine verbose logs or redundant output. "
                "Set is_dead_end=true ONLY if this chunk has zero useful state, plan, or error information."
            ),
            lm=self._map_lm,
        )
        useful = facts.filter(lambda r: not bool(r.get("is_dead_end", False)))
        merged = useful.group_by("trial").lm_reduce(
            "sid, assistant_plan, tool_call, key_facts -> digest",
            instructions=(
                f"Task goal: {_clip(goal, 1200)}\n"
                f"Produce a concise, self-contained engineering checkpoint for Epoch {epoch_index} "
                f"(steps #{sid_lo}..#{sid_hi}). Organize into short bullet sections:\n"
                "- **Files & State Modified**: exact paths created/edited and current state\n"
                "- **Verified Codebase Facts & Contracts**: key structs, routes, CLI flags, schemas, invariants\n"
                "- **Build/Test Status & Open Errors**: exact passing/failing counts and verbatim error messages\n"
                "- **Ruled-Out Dead Ends**: approaches that failed and why\n"
                "- **Active Plan / Next Steps**: what the agent planned to do next at the end of this epoch\n"
                "Cite the source step as [#sid] on every concrete fact or error so the agent can call "
                "`drill_down(step_id, pattern=...)` if exact verbatim lines are needed."
            ),
            lm=self._reduce_lm,
        )
        out_rows = merged.collect()
        stats = tp.last_run()
        self._record(ledger, stats)
        if not out_rows:
            return f"Epoch {epoch_index} (#{sid_lo}..#{sid_hi}): no high-signal state extracted (use drill_down)."
        return str(out_rows[0].to_dict().get("digest") or "").strip()


def _chunk_lines(text: str, chunk_chars: int) -> list[str]:
    """Split text cleanly on line boundaries without mid-observation truncation."""
    if len(text) <= chunk_chars:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in text.splitlines(keepends=True):
        if cur and cur_len + len(ln) > chunk_chars:
            chunks.append("".join(cur))
            cur = [ln]
            cur_len = len(ln)
        else:
            cur.append(ln)
            cur_len += len(ln)
    if cur:
        chunks.append("".join(cur))
    return chunks


def _as_int(v: Any) -> int | None:
    try:
        return int(v)
    except Exception:  # noqa: BLE001
        m = re.search(r"-?\d+", str(v))
        return int(m.group(0)) if m else None
