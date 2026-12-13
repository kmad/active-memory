"""Process-parallel, resumable CLI for Claude Compaction vs. TracePress on OpenRouter."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from ccvt.claude_client import ClaudeRunner
from ccvt.tasks_attribution import (
    ATTRIBUTION_ARMS,
    MultiSessionTask,
    build_multisession_tasks,
    load_traces,
    run_attribution_trial,
)
from ccvt.tasks_chained_repo import build_all_chained_repo_tasks, run_chained_repo_trial
from ccvt.tasks_live_agent import LIVE_ARMS, run_live_agent_trial, select_live_tasks
from ccvt.tasks_telephone import TELEPHONE_ARMS, build_all_telephone_tasks, run_telephone_trial
from ccvt.tracepress_engine import TracePressEngine

RESULTS = Path(__file__).resolve().parents[2] / "results"
console = Console()


def load_completed_keys(path: Path) -> set[tuple[str, str]]:
    """Return (task_id, arm) pairs that already succeeded cleanly in `path` so re-runs skip them."""
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if not row.get("error"):
            done.add((str(row["task_id"]), str(row["arm"])))
    return done


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")
        f.flush()


def _summary(rows: list[dict[str, Any]], title: str) -> None:
    t = Table(title=title)
    for c in ["task", "arm", "ok", "comp", "main_in", "comp_in", "total_$", "secs", "error"]:
        t.add_column(c)
    for r in rows:
        u = r["usage"]
        t.add_row(
            str(r["task_id"]),
            r["arm"],
            "PASS" if r["passed"] else "fail",
            str(u["compaction_events"]),
            str(u["main_input_tokens"]),
            str(u["compact_input_tokens"]),
            f"{u['total_cost_usd']:.4f}",
            f"{r['elapsed_s']:.0f}",
            (r.get("error") or "")[:36],
        )
    console.print(t)


def _worker_attribution(payload: dict[str, Any]) -> dict[str, Any]:
    task: MultiSessionTask = payload["task"]
    runner = ClaudeRunner(payload["model"], provider=payload["provider"])
    engine = (
        TracePressEngine(
            payload["model"],
            payload["tp_map_model"],
            provider=payload["provider"],
        )
        if payload["arm"].startswith("tracepress")
        else None
    )
    return run_attribution_trial(
        task,
        payload["arm"],
        runner,
        engine,
        threshold_tokens=payload["threshold_tokens"],
        window_steps=payload["window_steps"],
    )


def _worker_live(payload: dict[str, Any]) -> dict[str, Any]:
    tasks = select_live_tasks(
        [payload["task_id"]],
        n_per_archetype=payload["n_per_archetype"],
        verbose_logs=payload["verbose_logs"],
    )
    if not tasks:
        raise ValueError(f"Unknown live task_id: {payload['task_id']}")
    runner = ClaudeRunner(payload["model"], provider=payload["provider"])
    engine = (
        TracePressEngine(
            payload["model"],
            payload["tp_map_model"],
            provider=payload["provider"],
        )
        if payload["arm"].startswith("tracepress")
        else None
    )
    return run_live_agent_trial(
        tasks[0],
        payload["arm"],
        runner,
        engine,
        max_turns=payload["max_turns"],
        trigger_tokens=payload["threshold_tokens"],
        keep_turns=payload["keep_turns"],
    )


def _worker_telephone(payload: dict[str, Any]) -> dict[str, Any]:
    tasks = build_all_telephone_tasks(
        n=payload["n_telephone"],
        n_shards=payload["n_shards"],
        noise_lines_per_shard=payload["noise_lines_per_shard"],
    )
    task = next((t for t in tasks if t.task_id == payload["task_id"]), None)
    if task is None:
        raise ValueError(f"Unknown telephone task_id: {payload['task_id']}")
    runner = ClaudeRunner(payload["model"], provider=payload["provider"])
    arm = payload["arm"]
    map_model = (
        payload["tiered_map_model"]
        if arm == "tracepress_tiered"
        else payload["tp_map_model"]
    )
    engine = (
        TracePressEngine(payload["model"], map_model, provider=payload["provider"])
        if arm.startswith("tracepress")
        else None
    )
    return run_telephone_trial(
        task,
        arm,
        runner,
        engine,
        max_turns=payload["max_turns"],
        trigger_tokens=payload["threshold_tokens"],
        keep_turns=payload["keep_turns"],
    )


def _dispatch(jobs: list[dict[str, Any]], fn: Any, out_path: Path, workers: int, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not jobs:
        console.print(f"[green]{label}: all jobs already completed in {out_path}[/]")
        return rows
    if workers <= 1:
        for job in jobs:
            console.print(f"[cyan]{label}[/] {job['job_label']}")
            r = fn(job)
            append_row(out_path, r)
            rows.append(r)
            console.print(
                f"  -> {r['task_id']} {r['arm']} ok={r['passed']} comp={r['usage']['compaction_events']} "
                f"${r['usage']['total_cost_usd']:.4f} {r['elapsed_s']:.0f}s {r.get('error', '')[:40]}"
            )
        return rows

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            r = fut.result()
            append_row(out_path, r)
            rows.append(r)
            console.print(
                f"[cyan]{label}[/] {r['task_id']} {r['arm']} ok={r['passed']} "
                f"comp={r['usage']['compaction_events']} ${r['usage']['total_cost_usd']:.4f} "
                f"{r['elapsed_s']:.0f}s {r.get('error', '')[:40]}"
            )
    return rows


def run_attribution_suite(args: argparse.Namespace) -> list[dict[str, Any]]:
    df = load_traces(args.data_path)
    tasks = build_multisession_tasks(
        df,
        n=args.n_attribution,
        min_steps=args.min_steps,
        min_total_chars=args.min_total_chars,
        ids=args.task_ids or None,
    )
    arms = [a for a in (args.arms or ATTRIBUTION_ARMS) if a in ATTRIBUTION_ARMS]
    out_path = Path(args.out_attribution) if args.out_attribution else (Path(args.out_dir) / f"openrouter_attribution_{len(tasks)}.jsonl")
    done = set() if args.no_resume else load_completed_keys(out_path)
    jobs = []
    for task in tasks:
        for arm in arms:
            if (task.task_id, arm) in done:
                continue
            jobs.append(
                {
                    "task": task,
                    "arm": arm,
                    "model": args.model,
                    "tp_map_model": args.tp_map_model,
                    "provider": args.provider,
                    "threshold_tokens": args.threshold_tokens,
                    "window_steps": args.window_steps,
                    "job_label": f"{task.task_id} {arm} ({len(task.sessions)} sess, {task.total_chars} chars)",
                }
            )
    rows = _dispatch(jobs, _worker_attribution, out_path, args.workers, "attribution")
    if rows:
        _summary(rows, f"Suite 1: attribution ({out_path.name})")
    return rows


def run_live_suite(args: argparse.Namespace) -> list[dict[str, Any]]:
    tasks = select_live_tasks(
        args.task_ids or None,
        n_per_archetype=args.n_per_archetype,
        verbose_logs=not args.compact_logs,
    )
    arms = [a for a in (args.arms or LIVE_ARMS) if a in LIVE_ARMS]
    out_path = Path(args.out_live) if args.out_live else (Path(args.out_dir) / f"openrouter_live_agent_{len(tasks)}.jsonl")
    done = set() if args.no_resume else load_completed_keys(out_path)
    jobs = []
    for task in tasks:
        for arm in arms:
            if (task.task_id, arm) in done:
                continue
            jobs.append(
                {
                    "task_id": task.task_id,
                    "arm": arm,
                    "model": args.model,
                    "tp_map_model": args.tp_map_model,
                    "provider": args.provider,
                    "n_per_archetype": args.n_per_archetype,
                    "verbose_logs": not args.compact_logs,
                    "max_turns": args.max_turns,
                    "threshold_tokens": args.threshold_tokens,
                    "keep_turns": args.keep_turns,
                    "job_label": f"{task.task_id} {arm}",
                }
            )
    rows = _dispatch(jobs, _worker_live, out_path, args.workers, "live")
    if rows:
        _summary(rows, f"Suite 2: live agent ({out_path.name})")
    return rows


def run_telephone_suite(args: argparse.Namespace) -> list[dict[str, Any]]:
    tasks = build_all_telephone_tasks(
        n=args.n_telephone,
        n_shards=args.n_shards,
        noise_lines_per_shard=args.noise_lines_per_shard,
    )
    if args.task_ids:
        tasks = [t for t in tasks if t.task_id in args.task_ids]
    arms = [a for a in (args.arms or TELEPHONE_ARMS) if a in TELEPHONE_ARMS]
    out_path = (
        Path(args.out_telephone)
        if args.out_telephone
        else (Path(args.out_dir) / f"openrouter_telephone_{len(tasks)}.jsonl")
    )
    done = set() if args.no_resume else load_completed_keys(out_path)
    jobs = []
    for task in tasks:
        for arm in arms:
            if (task.task_id, arm) in done:
                continue
            jobs.append(
                {
                    "task_id": task.task_id,
                    "arm": arm,
                    "model": args.model,
                    "tp_map_model": args.tp_map_model,
                    "tiered_map_model": args.tiered_map_model,
                    "provider": args.provider,
                    "n_telephone": args.n_telephone,
                    "n_shards": args.n_shards,
                    "noise_lines_per_shard": args.noise_lines_per_shard,
                    "max_turns": args.max_turns,
                    "threshold_tokens": args.threshold_tokens,
                    "keep_turns": 1,
                    "job_label": f"{task.task_id} {arm}",
                }
            )
    rows = _dispatch(jobs, _worker_telephone, out_path, args.workers, "telephone")
    if rows:
        _summary(rows, f"Suite 3: telephone ({out_path.name})")
    return rows


CHAINED_REPO_ARMS = [
    "claude_compact_50k",
    "tracepress_haiku_50k",
    "tracepress_sonnet_50k",
    "claude_compact_150k",
    "tracepress_haiku_150k",
    "tracepress_sonnet_150k",
]


def _worker_chained_repo(payload: dict[str, Any]) -> dict[str, Any]:
    tasks = build_all_chained_repo_tasks(n_per_domain=payload["n_per_domain"])
    task = next((t for t in tasks if t.task_id == payload["task_id"]), None)
    if task is None:
        raise ValueError(f"Unknown chained_repo task_id: {payload['task_id']}")
    arm = payload["arm"]
    trig = 150_000 if arm.endswith("150k") else payload["threshold_tokens"]
    return run_chained_repo_trial(
        task,
        arm,
        model=payload["model"],
        map_model=payload["tiered_map_model"],
        provider=payload["provider"],
        trigger_tokens=trig,
        keep_turns=payload["keep_turns"],
        max_turns=payload["max_turns"],
        enable_prompt_cache=payload["enable_prompt_cache"],
        append_only=payload["append_only"],
        enable_drill_down=payload["enable_drill_down"],
    )


def run_chained_repo_suite(args: argparse.Namespace) -> list[dict[str, Any]]:
    tasks = build_all_chained_repo_tasks(n_per_domain=args.n_per_domain)
    if args.task_ids:
        tasks = [t for t in tasks if t.task_id in args.task_ids]
    default_arms = ["claude_compact_50k", "tracepress_haiku_50k"]
    arms = [a for a in (args.arms or default_arms) if a in CHAINED_REPO_ARMS]
    out_path = (
        Path(args.out_chained_repo)
        if args.out_chained_repo
        else (Path(args.out_dir) / f"openrouter_chained_repo_{len(tasks)}.jsonl")
    )
    done = set() if args.no_resume else load_completed_keys(out_path)
    jobs = []
    for task in tasks:
        for arm in arms:
            if (task.task_id, arm) in done:
                continue
            jobs.append(
                {
                    "task_id": task.task_id,
                    "arm": arm,
                    "model": args.model,
                    "tiered_map_model": args.tiered_map_model,
                    "provider": args.provider,
                    "n_per_domain": args.n_per_domain,
                    "max_turns": max(args.max_turns, 45),
                    "threshold_tokens": args.threshold_tokens,
                    "keep_turns": args.keep_turns,
                    "enable_prompt_cache": not args.no_prompt_cache,
                    "append_only": not args.recursive_tp,
                    "enable_drill_down": not args.no_drill_down,
                    "job_label": f"{task.task_id} {arm}",
                }
            )
    rows = _dispatch(jobs, _worker_chained_repo, out_path, args.workers, "chained_repo")
    if rows:
        _summary(rows, f"Suite 4: chained repo ({out_path.name})")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        choices=["attribution", "live_agent", "telephone", "chained_repo", "all"],
        default="all",
    )
    p.add_argument("--provider", choices=["openrouter", "anthropic"], default="openrouter")
    p.add_argument("--model", default="anthropic/claude-sonnet-5.5")
    p.add_argument("--tp-map-model", default=None)
    p.add_argument("--tiered-map-model", default="anthropic/claude-haiku-5.5")
    p.add_argument("--arms", nargs="*", default=None)
    p.add_argument("--task-ids", nargs="*", default=None)
    p.add_argument("--data-path", default=None)
    p.add_argument("--n-attribution", type=int, default=20)
    p.add_argument("--min-steps", type=int, default=20)
    p.add_argument("--min-total-chars", type=int, default=215_000)
    p.add_argument("--window-steps", type=int, default=5)
    p.add_argument("--n-per-archetype", type=int, default=6)
    p.add_argument("--n-per-domain", type=int, default=5)
    p.add_argument("--n-telephone", type=int, default=16)
    p.add_argument("--n-shards", type=int, default=6)
    p.add_argument("--noise-lines-per-shard", type=int, default=80)
    p.add_argument("--compact-logs", action="store_true", help="disable verbose OTel log enrichment")
    p.add_argument("--no-prompt-cache", action="store_true")
    p.add_argument("--recursive-tp", action="store_true")
    p.add_argument("--no-drill-down", action="store_true")
    p.add_argument("--threshold-tokens", type=int, default=50_000)
    p.add_argument("--keep-turns", type=int, default=2)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--out-dir", default=str(RESULTS))
    p.add_argument("--out-attribution", default=None)
    p.add_argument("--out-live", default=None)
    p.add_argument("--out-telephone", default=None)
    p.add_argument("--out-chained-repo", default=None)
    args = p.parse_args()

    t0 = time.time()
    if args.suite in ("attribution", "all"):
        run_attribution_suite(args)
    if args.suite in ("live_agent", "all"):
        run_live_suite(args)
    if args.suite in ("telephone", "all"):
        run_telephone_suite(args)
    if args.suite == "chained_repo":
        run_chained_repo_suite(args)
    console.print(f"[bold]Finished in {time.time() - t0:.0f}s[/]")


if __name__ == "__main__":
    main()
