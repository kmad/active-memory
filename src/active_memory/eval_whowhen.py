"""Evaluation 1: Who&When Hand-Crafted Streaming Failure Attribution.

Streams real long multi-agent failure trajectories (>=20 turns, up to 130 turns / 305K chars)
turn-by-turn through:
  1. raw_log        (verbatim history baseline)
  2. sliding_window (standard blind rolling-summary compaction baseline)
  3. shaped_context (live Jev scoring + TracePress lineage groups + Shape decay + drill_down)

Then runs an attribution agent (openai/gpt-6-luna) to predict (mistake_step, mistake_agent).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from active_memory.llm import UsageTracker, chat_completion, make_openrouter_client
from active_memory.scorer import JevStepScorer
from active_memory.shaper import RLMSqliteShapedContext, RLMShaperConfig, RawLogContext, ShapedContext, ShaperConfig, SlidingWindowContext
from active_memory.stats import mcnemar_exact, paired_ratio_summary, wilson_ci


def normalize_agent(name: str) -> str:
    s = (name or "").strip().lower()
    # Strip parenthetical suffixes like "Orchestrator (thought)" or "Orchestrator (-> WebSurfer)"
    s = re.sub(r"\s*\(.*?\)", "", s).strip()
    return s


def extract_prediction(text: str) -> tuple[int | None, str]:
    """Parse JSON or structured text prediction for mistake_step and mistake_agent."""
    # Try JSON block first
    m = re.search(r'\{[^{}]*"mistake_step"[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            step = obj.get("mistake_step")
            agent = str(obj.get("mistake_agent", "")).strip()
            return (int(step) if step is not None else None, agent)
        except Exception:
            pass
    # Fallback regex
    ms = re.search(r"mistake_step\D{0,10}(\d+)", text, re.IGNORECASE)
    ma = re.search(r"mistake_agent\s*[:=]\s*[\"']?([A-Za-z0-9_\- ]+)", text, re.IGNORECASE)
    return (int(ms.group(1)) if ms else None, ma.group(1).strip() if ma else "")


DRILL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "drill_down",
            "description": "Retrieve the full verbatim L2 text of a specific collapsed or truncated step by its integer step_id.",
            "parameters": {
                "type": "object",
                "properties": {"step_id": {"type": "integer", "description": "0-based step number to inspect"}},
                "required": ["step_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drill_down_group",
            "description": "Expand a collapsed lineage group (e.g. 'G1') to see all member step IDs, actors, Jev scores, and previews.",
            "parameters": {
                "type": "object",
                "properties": {"group_id": {"type": "string", "description": "Group ID such as 'G1'"}},
                "required": ["group_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_attribution",
            "description": "Submit the final failure attribution once you have identified the decisive mistake step and responsible agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mistake_step": {"type": "integer", "description": "0-based integer step index where the decisive mistake occurred"},
                    "mistake_agent": {"type": "string", "description": "Base name of the responsible agent (e.g. WebSurfer, Orchestrator, FileSurfer, Coder, ComputerTerminal)"},
                    "reason": {"type": "string", "description": "One-sentence explanation of why this step caused the failure"},
                },
                "required": ["mistake_step", "mistake_agent", "reason"],
            },
        },
    },
]

SUBMIT_ONLY_TOOL = [DRILL_TOOLS[2]]

REPL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python_repl",
            "description": (
                "Execute Python in a persistent REPL bound to the full external L2 SQLite+FTS5 trace (`trace`). "
                "Methods: `trace.fts(query, limit=10)` (FTS5 search), "
                "`trace.sql('SELECT step_id, actor, is_dead_end, advances_goal, char_len FROM steps WHERE ...')`, "
                "`trace.step(step_id)` (full raw text), `trace.span(a, b, max_per_step=500)` (inspect range), "
                "`trace.group(group_id)` (expand group). Last expression is auto-echoed."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    DRILL_TOOLS[2],
]


def run_one_item(
    row: dict[str, Any],
    arm: str,
    model: str,
    scorer: JevStepScorer | None,
    max_drill_turns: int = 4,
) -> dict[str, Any]:
    t0 = time.time()
    client = make_openrouter_client()
    tracker = UsageTracker()

    qid = str(row["question_ID"])
    question = str(row["question"])
    history = list(row["history"])
    gt_step = int(row["mistake_step"])
    gt_agent = str(row["mistake_agent"])
    actors_present = sorted({normalize_agent(str(m.get("role", "unknown"))) for m in history})

    # 1. Stream the trajectory turn-by-turn into the context manager
    if arm == "raw_log":
        ctx: Any = RawLogContext(goal=question, max_total_chars=160_000)
    elif arm == "sliding_window":
        ctx = SlidingWindowContext(
            goal=question,
            client=client,
            compaction_model=model,
            recent_k=5,
            compact_every=6,
            max_verbatim_step_chars=2000,
        )
    elif arm == "shaped_context":
        assert scorer is not None
        ctx = ShapedContext(
            goal=question,
            scorer=scorer,
            config=ShaperConfig(
                recent_k=5,
                pin_adv_thresh=0.62,
                pin_inv_thresh=0.58,
                dead_end_thresh=0.65,
                max_pins=10,
                min_group_span=3,
                max_group_span=8,
                max_verbatim_step_chars=2000,
            ),
        )
    elif arm == "rlm_sqlite_shaped":
        ctx = RLMSqliteShapedContext(
            goal=question,
            scorer=scorer,
            config=RLMShaperConfig(
                recent_k=5,
                engage_chars=0,
                spill_chars=900,
                pin_adv_thresh=0.62,
                pin_inv_thresh=0.58,
                dead_end_thresh=0.65,
                max_pins=8,
                min_group_span=3,
                max_group_span=8,
                eager_score=True,
            ),
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    for idx, msg in enumerate(history):
        actor = str(msg.get("role") or msg.get("name") or "agent")
        content = str(msg.get("content") or "")
        ctx.add_step(step_id=idx, actor=actor, action="", observation=content, tracker=tracker)

    if arm == "sliding_window":
        ctx.flush_compaction(tracker=tracker)

    rendered = ctx.render()
    ctx_stats = ctx.stats()

    # 2. Attribution agent inspects the working context (drill_down in shaped_context, python_repl in rlm_sqlite_shaped)
    can_drill = arm == "shaped_context"
    can_repl = arm == "rlm_sqlite_shaped"
    sys_prompt = (
        "You are a failure-attribution analyst reviewing a failed multi-agent execution trace. "
        "Your job is to identify the single DECISIVE mistake step (0-based integer step index) "
        "and the base agent name responsible for the failure. "
        "Note: the decisive mistake is the earliest pivotal error (wrong delegation, faulty search/action, "
        "wrong assumption, or unrecovered tool failure) that derailed the task.\n"
        f"Agents present in this run: {', '.join(actors_present)}.\n"
        + (
            "You are viewing a goal-conditioned shaped context with pinned discoveries/invalidations, "
            "1-line dead-end tombstones, collapsed lineage groups (e.g. G1), and the dense recent tail. "
            "Use drill_down_group(group_id) and drill_down(step_id) to inspect exact L2 steps before calling submit_attribution."
            if can_drill
            else (
                "The full raw trace is stored externally in SQLite+FTS5 (`trace`), and you see a compact Shape map below. "
                "Use `python_repl` to query `trace.sql(...)`, `trace.fts(...)`, `trace.span(a, b)`, and `trace.step(k)` "
                "to pinpoint the earliest decisive mistake step and exact responsible agent (note: check Orchestrator thoughts/delegations "
                "as well as worker actions!), then call `submit_attribution`."
                if can_repl
                else "Review the trajectory carefully and call submit_attribution with your final answer."
            )
        )
    )
    user_prompt = (
        f"TASK OBJECTIVE:\n{question}\n\n"
        f"TOTAL STEPS IN TRACE: {len(history)} (step IDs 0..{len(history) - 1})\n\n"
        f"WORKING CONTEXT:\n{rendered}"
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    tools = DRILL_TOOLS if can_drill else (REPL_TOOLS if can_repl else SUBMIT_ONLY_TOOL)

    pred_step: int | None = None
    pred_agent: str = ""
    pred_reason: str = ""

    max_turns = max_drill_turns if (can_drill or can_repl) else 2
    for turn in range(max_turns):
        # Force submission on last turn
        use_tools = SUBMIT_ONLY_TOOL if turn == max_turns - 1 else tools
        resp = chat_completion(client, model, messages, tracker=tracker, tools=use_tools, temperature=0.0, max_tokens=600)
        msg_out = resp.choices[0].message
        tool_calls = getattr(msg_out, "tool_calls", None) or []

        if not tool_calls:
            txt = msg_out.content or ""
            pred_step, pred_agent = extract_prediction(txt)
            pred_reason = txt[:240]
            if pred_step is not None:
                break
            messages.append({"role": "assistant", "content": txt})
            messages.append({"role": "user", "content": "Please call submit_attribution now with mistake_step and mistake_agent."})
            continue

        messages.append(
            {
                "role": "assistant",
                "content": msg_out.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ],
            }
        )

        done = False
        for tc in tool_calls:
            fn = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            if fn == "submit_attribution":
                try:
                    pred_step = int(args.get("mistake_step"))
                except Exception:
                    pred_step = None
                pred_agent = str(args.get("mistake_agent", "")).strip()
                pred_reason = str(args.get("reason", "")).strip()
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": "Recorded."})
                done = True
            elif fn == "drill_down" and can_drill:
                sid = int(args.get("step_id", 0))
                res = ctx.store.drill_down(sid, max_chars=2800)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": res})
            elif fn == "drill_down_group" and can_drill:
                gid = str(args.get("group_id", ""))
                res = ctx.store.drill_down_group(gid)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": res})
            elif fn == "python_repl" and can_repl:
                code = str(args.get("code", ""))
                res = ctx.repl.run(code)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": res})
            else:
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": f"Unknown tool {fn}"})
        if done:
            break

    step_exact = pred_step is not None and pred_step == gt_step
    step_within_1 = pred_step is not None and abs(pred_step - gt_step) <= 1
    step_within_2 = pred_step is not None and abs(pred_step - gt_step) <= 2
    agent_exact = normalize_agent(pred_agent) == normalize_agent(gt_agent) and bool(gt_agent)
    joint_pass = agent_exact and step_within_1

    return {
        "question_id": qid,
        "arm": arm,
        "n_steps": len(history),
        "raw_chars": sum(len(str(m.get("content", ""))) for m in history),
        "rendered_chars": ctx_stats.get("rendered_chars", len(rendered)),
        "gt_step": gt_step,
        "gt_agent": gt_agent,
        "pred_step": pred_step,
        "pred_agent": pred_agent,
        "pred_reason": pred_reason[:240],
        "step_exact": step_exact,
        "step_within_1": step_within_1,
        "step_within_2": step_within_2,
        "agent_exact": agent_exact,
        "joint_pass": joint_pass,
        "drill_downs": len(ctx.store.drill_downs),
        "ctx_stats": ctx_stats,
        "usage": tracker.to_dict(),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--min-steps", type=int, default=20)
    ap.add_argument("--model", type=str, default="openai/gpt-6-luna")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default="results/whowhen_30.jsonl")
    ap.add_argument("--arms", nargs="+", default=["raw_log", "sliding_window", "shaped_context"])
    args = ap.parse_args()

    df = pd.read_parquet("data/who_and_when/Hand-Crafted.parquet")
    df["n_steps"] = df["history"].apply(len)
    df_sub = df[df["n_steps"] >= args.min_steps].sort_values("question_ID").head(args.n).reset_index(drop=True)
    rows = df_sub.to_dict(orient="records")
    print(f"Loaded {len(rows)} Who&When Hand-Crafted trajectories (>= {args.min_steps} steps)")

    scorer = JevStepScorer(model="jev-latest", cache_path="data/jev_score_cache.sqlite")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing completed (question_id, arm) pairs to allow clean resume
    done_keys: set[tuple[str, str]] = set()
    existing_records: list[dict[str, Any]] = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_records.append(rec)
                done_keys.add((rec["question_id"], rec["arm"]))

    jobs = [(r, arm) for r in rows for arm in args.arms if (str(r["question_ID"]), arm) not in done_keys]
    print(f"Running {len(jobs)} jobs ({len(done_keys)} cached) with {args.workers} workers...")

    with out_path.open("a") as f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(run_one_item, r, arm, args.model, scorer if arm in ("shaped_context", "rlm_sqlite_shaped") else None): (str(r["question_ID"]), arm)
                for r, arm in jobs
            }
            for fut in as_completed(futs):
                qid, arm = futs[fut]
                try:
                    rec = fut.result()
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    existing_records.append(rec)
                    print(
                        f"[{arm:14s}] q={qid[:8]} steps={rec['n_steps']:3d} "
                        f"gt=({rec['gt_step']},{rec['gt_agent']}) pred=({rec['pred_step']},{rec['pred_agent']}) "
                        f"agent={int(rec['agent_exact'])} step±1={int(rec['step_within_1'])} "
                        f"in_tok={rec['usage']['total_input_tokens']} jev_tok={rec['usage']['jev_prompt_tokens']} "
                        f"drill={rec['drill_downs']} ${rec['usage']['total_cost_usd']:.4f}"
                    )
                except Exception as e:
                    print(f"[ERROR {arm} {qid[:8]}]: {e}")

    # Print paired summary
    by_arm: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in args.arms}
    for rec in existing_records:
        if rec["arm"] in by_arm:
            by_arm[rec["arm"]][rec["question_id"]] = rec
    common_ids = sorted(set.intersection(*(set(by_arm[a].keys()) for a in args.arms))) if args.arms else []
    print(f"\n=== WHO&WHEN SUMMARY (paired N={len(common_ids)}) ===")
    for arm in args.arms:
        recs = [by_arm[arm][q] for q in common_ids]
        n = len(recs)
        if n == 0:
            continue
        ag = sum(r["agent_exact"] for r in recs)
        s1 = sum(r["step_within_1"] for r in recs)
        se = sum(r["step_exact"] for r in recs)
        jp = sum(r["joint_pass"] for r in recs)
        in_tok = sum(r["usage"]["total_input_tokens"] for r in recs)
        tot_cost = sum(r["usage"]["total_cost_usd"] for r in recs)
        drills = sum(r["drill_downs"] for r in recs) / n
        print(
            f"{arm:15s}: agent={ag}/{n} ({ag/n*100:.1f}%) | step±1={s1}/{n} ({s1/n*100:.1f}%) | "
            f"step_exact={se}/{n} ({se/n*100:.1f}%) | joint={jp}/{n} ({jp/n*100:.1f}%) | "
            f"llm_in_tok={in_tok:,} | cost=${tot_cost:.4f} | drills/q={drills:.2f}"
        )

    if "shaped_context" in by_arm and len(common_ids) > 0:
        for base in ["raw_log", "sliding_window"]:
            if base not in by_arm:
                continue
            for metric in ["agent_exact", "step_within_1", "joint_pass"]:
                a_v = [bool(by_arm["shaped_context"][q][metric]) for q in common_ids]
                b_v = [bool(by_arm[base][q][metric]) for q in common_ids]
                mc = mcnemar_exact(a_v, b_v)
                print(
                    f"McNemar shaped vs {base:14s} [{metric:13s}]: "
                    f"diff={mc['diff_pp']:+.1f}pp (shaped_only={mc['a_only']}, base_only={mc['b_only']}, p={mc['p_value']:.4f})"
                )
            tok_s = paired_ratio_summary(
                [by_arm["shaped_context"][q]["usage"]["total_input_tokens"] for q in common_ids],
                [by_arm[base][q]["usage"]["total_input_tokens"] for q in common_ids],
            )
            cost_s = paired_ratio_summary(
                [by_arm["shaped_context"][q]["usage"]["total_cost_usd"] for q in common_ids],
                [by_arm[base][q]["usage"]["total_cost_usd"] for q in common_ids],
            )
            print(
                f"Resources shaped vs {base:14s}: llm_in_tok {tok_s['total_pct_change']:+.1f}% (p={tok_s['wilcoxon_p']:.4f}) | "
                f"total_cost {cost_s['total_pct_change']:+.1f}% (p={cost_s['wilcoxon_p']:.4f})"
            )


if __name__ == "__main__":
    main()
