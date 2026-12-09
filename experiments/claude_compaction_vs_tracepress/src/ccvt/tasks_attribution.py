"""Suite 1: Multi-Session Who&When Hand-Crafted failure attribution (>50K tokens per task).

Clean 1-vs-1 head-to-head on OpenRouter (same backbone model `anthropic/claude-sonnet-5.5`):
  * Every task streams 1 target Who&When trace (`Session 1`) plus 0-2 distinct real Who&When traces
    (`Session 2..k`) appended AFTER `Session 1` until total trace volume >= 210,000 chars (~60K-85K tokens),
    guaranteeing Anthropic's native `compact-2026-01-12` (50K-token floor) actually fires over `Session 1`.
  * Both arms compress/ingest the FULL multi-session stream BLIND to which session will be queried,
    then answer the attribution question for `Session 1` using the exact same `submit_attribution` tool:
      - `claude_compact`       : native server-side `compact-2026-01-12` (trigger=50,000 tokens) via OpenRouter.
      - `tracepress_mapreduce` : real TracePress `lm_map` (window_steps=5) -> `group_by("session").lm_reduce`
                                 via OpenRouter, then one Claude call over ONLY the TracePress digest.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ccvt.claude_client import ClaudeRunner, content_to_dicts
from ccvt.config import UsageLedger
from ccvt.tracepress_engine import TracePressEngine

ATTRIBUTION_ARMS = ["claude_compact", "tracepress_mapreduce"]
DEFAULT_DATA = Path(__file__).resolve().parents[4] / "data" / "who_and_when" / "Hand-Crafted.parquet"

SUBMIT_TOOL = {
    "name": "submit_attribution",
    "description": "Submit the final failure attribution for the requested session.",
    "input_schema": {
        "type": "object",
        "properties": {
            "mistake_step": {"type": "integer", "description": "0-based step index of the decisive mistake in the requested session"},
            "mistake_agent": {"type": "string", "description": "Base name of the responsible agent"},
            "reason": {"type": "string"},
        },
        "required": ["mistake_step", "mistake_agent", "reason"],
    },
}

SYSTEM = (
    "You are a failure-attribution analyst reviewing archived multi-agent execution sessions. "
    "During ingestion, multiple failed sessions arrive in sequence; retain key facts, exact 0-based step numbers, "
    "and responsible base agent names across all sessions. When asked to attribute a specific session, identify the "
    "single DECISIVE mistake: the earliest pivotal error (wrong delegation/plan, faulty search or action, wrong "
    "assumption, or unrecovered tool failure) that derailed that session, and call submit_attribution."
)


@dataclass
class MultiSessionTask:
    task_id: str
    target_session_id: str
    sessions: list[dict[str, Any]]  # each: {session_id, question_id, question, steps, chars}
    gt_step: int
    gt_agent: str
    target_n_steps: int
    target_chars: int
    total_chars: int


def normalize_agent(name: str) -> str:
    s = (name or "").strip().lower()
    return re.sub(r"\s*\(.*?\)", "", s).strip()


def score_prediction(pred_step: int | None, pred_agent: str, gt_step: int, gt_agent: str) -> dict[str, bool]:
    exact = pred_step is not None and pred_step == gt_step
    within1 = pred_step is not None and abs(pred_step - gt_step) <= 1
    agent = bool(gt_agent) and normalize_agent(pred_agent) == normalize_agent(gt_agent)
    return {"step_exact": exact, "step_within_1": within1, "agent_exact": agent, "joint_pass": within1 and agent}


def load_traces(path: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path or DEFAULT_DATA).copy()
    df["n_steps"] = df["history"].apply(len)
    df["chars"] = df["history"].apply(lambda h: sum(len(str(m.get("content", ""))) for m in h))
    return df


def to_steps(history: Any) -> list[dict[str, Any]]:
    return [
        {
            "step_id": i,
            "actor": str(m.get("role") or m.get("name") or "agent"),
            "content": str(m.get("content") or ""),
        }
        for i, m in enumerate(history)
    ]


def build_multisession_tasks(
    df: pd.DataFrame,
    *,
    n: int = 20,
    min_steps: int = 20,
    min_total_chars: int = 215_000,
    ids: list[str] | None = None,
) -> list[MultiSessionTask]:
    """Deterministically construct N multi-session attribution tasks, each >= min_total_chars (~60K+ tokens).

    Target trace is always `Session 1`. If `Session 1` is below `min_total_chars`, 1-2 distinct real traces
    from `df` are appended AFTER `Session 1` so native 50K-token compaction genuinely compresses `Session 1`.
    """
    eligible = df[df["n_steps"] >= min_steps].sort_values("chars", ascending=False).reset_index(drop=True)
    if ids:
        targets = eligible[eligible["question_ID"].astype(str).apply(lambda q: any(q.startswith(i) for i in ids))]
    else:
        targets = eligible.head(n)

    # Pool of real distractor traces sorted by chars descending (mid-to-large traces make compact 2-session bundles)
    pool = eligible.reset_index(drop=True)
    tasks: list[MultiSessionTask] = []
    for idx, (_, trow) in enumerate(targets.iterrows()):
        tq = str(trow["question_ID"])
        t_steps = to_steps(trow["history"])
        t_chars = int(trow["chars"])
        sessions = [
            {
                "session_id": "session_1",
                "question_id": tq[:12],
                "question": str(trow["question"]),
                "steps": t_steps,
                "chars": t_chars,
            }
        ]
        used = {tq}
        total = t_chars
        # Deterministically pick distinct distractor sessions cycling from the opposite end of top-25 pool
        pool_n = len(pool)
        cursor = (idx * 3 + 7) % pool_n
        while total < min_total_chars and len(used) < pool_n:
            cand = pool.iloc[cursor]
            cursor = (cursor + 1) % pool_n
            cq = str(cand["question_ID"])
            if cq in used:
                continue
            used.add(cq)
            c_chars = int(cand["chars"])
            sessions.append(
                {
                    "session_id": f"session_{len(sessions) + 1}",
                    "question_id": cq[:12],
                    "question": str(cand["question"]),
                    "steps": to_steps(cand["history"]),
                    "chars": c_chars,
                }
            )
            total += c_chars
        tasks.append(
            MultiSessionTask(
                task_id=tq[:12],
                target_session_id="session_1",
                sessions=sessions,
                gt_step=int(trow["mistake_step"]),
                gt_agent=str(trow["mistake_agent"]),
                target_n_steps=len(t_steps),
                target_chars=t_chars,
                total_chars=total,
            )
        )
    return tasks


def render_step(s: dict[str, Any], max_chars: int | None = None) -> str:
    c = s["content"]
    if max_chars and len(c) > max_chars:
        c = c[:max_chars] + f"... [{len(c) - max_chars} chars truncated]"
    return f"[Step {s['step_id']} | {s['actor']}]\n{c}"


def render_session_block(sess: dict[str, Any]) -> str:
    steps = sess["steps"]
    actors = sorted({normalize_agent(s["actor"]) for s in steps})
    body = "\n\n".join(render_step(s) for s in steps)
    return (
        f"=== {sess['session_id'].upper()} (id={sess['question_id']}, {len(steps)} steps: 0..{len(steps) - 1}) ===\n"
        f"TASK OBJECTIVE: {sess['question']}\n"
        f"AGENTS PRESENT: {', '.join(actors)}\n\n"
        f"{body}\n"
        f"=== END {sess['session_id'].upper()} ==="
    )


def _extract(resp: Any) -> tuple[int | None, str, str, str]:
    for b in resp.content:
        if getattr(b, "type", None) == "tool_use" and b.name == "submit_attribution":
            a = b.input if isinstance(b.input, dict) else {}
            try:
                st = int(a.get("mistake_step"))
            except Exception:  # noqa: BLE001
                st = None
            return st, str(a.get("mistake_agent", "")), str(a.get("reason", ""))[:400], ""
    text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
    m = re.search(r"mistake_step\D{0,10}(\d+)", text)
    ag = re.search(r"mistake_agent\W{0,6}([A-Za-z_ ]+)", text)
    return (int(m.group(1)) if m else None), (ag.group(1).strip() if ag else ""), text[:300], "no_tool_call"


def _final_ask(
    runner: ClaudeRunner,
    system: str,
    messages: list[dict[str, Any]],
    ledger: UsageLedger,
    threshold_tokens: int | None = None,
) -> Any:
    resp = runner.create(
        system=system,
        messages=messages,
        ledger=ledger,
        tools=[SUBMIT_TOOL],
        max_tokens=4096,
        threshold_tokens=threshold_tokens,
    )
    if not any(getattr(b, "type", None) == "tool_use" for b in resp.content):
        follow = messages + [
            {"role": "assistant", "content": content_to_dicts(resp.content)},
            {"role": "user", "content": "Call submit_attribution now with mistake_step, mistake_agent, and reason."},
        ]
        resp = runner.create(
            system=system,
            messages=follow,
            ledger=ledger,
            tools=[SUBMIT_TOOL],
            max_tokens=4096,
            threshold_tokens=threshold_tokens,
        )
    return resp


def run_attribution_trial(
    task: MultiSessionTask,
    arm: str,
    runner: ClaudeRunner,
    engine: TracePressEngine | None,
    *,
    threshold_tokens: int = 50_000,
    window_steps: int = 5,
) -> dict[str, Any]:
    t0 = time.time()
    ledger = UsageLedger()
    target = task.sessions[0]
    target_actors = sorted({normalize_agent(s["actor"]) for s in target["steps"]})
    query_prompt = (
        f"Now analyze ONLY {task.target_session_id.upper()} (id={target['question_id']}, "
        f"{len(target['steps'])} steps: 0..{len(target['steps']) - 1}, agents: {', '.join(target_actors)}).\n"
        f"Target task objective: {target['question']}\n\n"
        "Identify the single decisive mistake step (0-based integer step index from session_1) and the base agent "
        "name responsible for the failure, and call submit_attribution."
    )

    extra: dict[str, Any] = {
        "n_sessions": len(task.sessions),
        "total_chars": task.total_chars,
    }
    err = ""
    pred_step: int | None = None
    pred_agent = ""
    reason = ""
    try:
        if arm == "claude_compact":
            # Phase 1: stream all sessions blind to which session will be queried; trigger native 50K compaction
            messages: list[dict[str, Any]] = []
            for i, sess in enumerate(task.sessions):
                prefix = (
                    "Ingest this archived failed agent session for later forensic review. "
                    "Reply briefly acknowledging ingestion.\n\n"
                )
                messages.append({"role": "user", "content": prefix + render_session_block(sess)})
                if i < len(task.sessions) - 1:
                    messages.append({"role": "assistant", "content": f"Ingested {sess['session_id']}. Ready for next session."})
            # Trigger server-side compaction (compact-2026-01-12 at 50K tokens) on the full >55K-token archive
            ingest_resp = runner.create(
                system=SYSTEM,
                messages=messages,
                ledger=ledger,
                max_tokens=4096,
                threshold_tokens=threshold_tokens,
            )
            messages.append({"role": "assistant", "content": content_to_dicts(ingest_resp.content)})
            extra["post_ingest_input_tokens"] = runner.last_message_input_tokens
            # Phase 2: query on Session 1 from the compacted memory
            messages.append({"role": "user", "content": query_prompt})
            resp = _final_ask(runner, SYSTEM, messages, ledger, threshold_tokens=threshold_tokens)
            pred_step, pred_agent, reason, err = _extract(resp)

        elif arm == "tracepress_mapreduce":
            assert engine is not None
            # Phase 1: blind TracePress map->reduce across ALL sessions in the archive
            digests, tp_info = engine.compress_multisession_traces(
                task.sessions, ledger, window_steps=window_steps
            )
            extra.update(tp_info)
            archive_digest = "\n\n---\n\n".join(
                digests.get(s["session_id"], f"### {s['session_id']}\n(empty)") for s in task.sessions
            )
            extra["digest_chars"] = len(archive_digest)
            # Phase 2: query on Session 1 reading ONLY the TracePress digests
            messages = [
                {
                    "role": "user",
                    "content": (
                        "Below are TracePress hierarchical map-reduce digests of all archived failed sessions.\n\n"
                        f"{archive_digest}\n\n"
                        f"{query_prompt}"
                    ),
                }
            ]
            resp = _final_ask(runner, SYSTEM, messages, ledger, threshold_tokens=None)
            pred_step, pred_agent, reason, err = _extract(resp)

        else:
            raise ValueError(f"Unknown attribution arm: {arm!r}")
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:300]}"

    scores = score_prediction(pred_step, pred_agent, task.gt_step, task.gt_agent)
    return {
        "suite": "attribution",
        "task_id": task.task_id,
        "arm": arm,
        "n_steps": task.target_n_steps,
        "raw_chars": task.target_chars,
        "gt_step": task.gt_step,
        "gt_agent": task.gt_agent,
        "pred_step": pred_step,
        "pred_agent": pred_agent,
        "reason": reason,
        **scores,
        "passed": bool(scores["joint_pass"]) and not err,
        "error": err,
        "usage": ledger.to_dict(),
        "elapsed_s": round(time.time() - t0, 2),
        **extra,
    }
