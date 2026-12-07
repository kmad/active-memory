"""Reusable CLI runner and collector for paired Terminal-Bench 2.0 experiments on Harbor/Daytona."""

from __future__ import annotations

import argparse
import json
import resource
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from active_memory.stats import mcnemar_exact, paired_ratio_summary, wilson_ci

DAYTONA_MAX_CONCURRENT = 5
AGENT_IMPORT_PATH = "active_memory.harbor_agent:ActiveMemoryAgent"
DEFAULT_DATASET = "terminal-bench@2.0"
DEFAULT_MODEL = "openrouter/openai/gpt-6.1-terra"
DEFAULT_ENV = "daytona"
BASELINE_ARMS = ("raw_log", "rlm_sqlite_shaped")


def resolve_harbor_bin() -> str:
    """Resolve the Harbor CLI binary from the active Python environment or PATH."""
    candidates = [
        Path(sys.executable).parent / "harbor",
        Path(".venv/bin/harbor"),
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    found = shutil.which("harbor")
    return found or ".venv/bin/harbor"


def parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def load_tasks(tasks_csv: str | None, tasks_file: str | None) -> list[str]:
    """Load task names from ``--tasks`` and/or ``--tasks-file`` (JSON list or ``{"tasks": [...]}``)."""
    tasks: list[str] = []
    if tasks_file:
        data = json.loads(Path(tasks_file).read_text())
        if isinstance(data, dict) and isinstance(data.get("tasks"), list):
            raw_list = data["tasks"]
        elif isinstance(data, list):
            raw_list = data
        else:
            raise ValueError(f"Unsupported tasks JSON format in {tasks_file}: expected list or {{\"tasks\": [...]}}")
        for item in raw_list:
            t = str(item).strip()
            if t and t not in tasks:
                tasks.append(t)
    for t in parse_csv(tasks_csv):
        if t not in tasks:
            tasks.append(t)
    return tasks


def parse_agent_kwargs(raw_kwargs: list[str] | None) -> list[tuple[str, str]]:
    """Parse repeatable ``key=value`` agent kwargs."""
    parsed: list[tuple[str, str]] = []
    for item in raw_kwargs or []:
        if "=" not in item:
            raise ValueError(f"Invalid --agent-kwarg {item!r}: expected key=value format")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Invalid --agent-kwarg {item!r}: empty key")
        parsed.append((k, v.strip()))
    return parsed


def build_harbor_command(
    *,
    harbor_bin: str,
    dataset: str,
    env: str,
    n_concurrent: int,
    model: str,
    jobs_dir: Path,
    arm: str,
    max_turns: int,
    max_output_tokens: int,
    extra_kwargs: list[tuple[str, str]],
    tasks: list[str],
) -> list[str]:
    """Build the Harbor 0.28 CLI command for a single sequential arm run."""
    kw_map: dict[str, str] = {
        "arm": arm,
        "max_turns": str(max_turns),
        "max_output_tokens": str(max_output_tokens),
    }
    for k, v in extra_kwargs:
        if k == "arm":
            continue
        kw_map[k] = v

    cmd: list[str] = [
        harbor_bin,
        "run",
        "-d",
        dataset,
        "-e",
        env,
        "-n",
        str(n_concurrent),
        "--agent",
        AGENT_IMPORT_PATH,
        "-m",
        model,
        "--jobs-dir",
        str(jobs_dir),
        "--job-name",
        arm,
    ]
    for k, v in kw_map.items():
        cmd.extend(["--ak", f"{k}={v}"])
    for task in tasks:
        cmd.extend(["-i", task])
    return cmd


def _extract_reward(result: dict[str, Any]) -> float | None:
    vr = result.get("verifier_result")
    if not isinstance(vr, dict):
        return None
    rewards = vr.get("rewards")
    if not isinstance(rewards, dict):
        return None
    if "reward" in rewards and rewards["reward"] is not None:
        try:
            return float(rewards["reward"])
        except (TypeError, ValueError):
            return None
    for val in rewards.values():
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _extract_error(result: dict[str, Any], reward: float | None, has_metrics: bool) -> str | None:
    exc = result.get("exception_info")
    if isinstance(exc, dict) and exc:
        exc_type = str(exc.get("exception_type") or "Exception")
        exc_msg = str(exc.get("exception_message") or "").strip().splitlines()
        msg_line = exc_msg[0][:180] if exc_msg else ""
        return f"{exc_type}: {msg_line}" if msg_line else exc_type
    if exc:
        return str(exc)[:200]
    if result.get("reward_valid") is False:
        return "InvalidReward: reward_valid=false"
    if reward is None:
        return "MissingVerifierReward: verifier_result.rewards missing"
    if not has_metrics:
        return "MissingAgentMetrics: active_memory_metrics.json and agent_result.metadata missing"
    return None


def _rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def parse_trial_dir(trial_dir: Path, arm_name: str) -> dict[str, Any] | None:
    """Extract a standardized record from a single Harbor trial directory."""
    result_path = trial_dir / "result.json"
    if not result_path.exists():
        return None

    try:
        result = json.loads(result_path.read_text())
    except Exception as exc:
        fallback_task = trial_dir.name.split("__")[0]
        return {
            "task_name": fallback_task,
            "arm": arm_name,
            "reward": None,
            "passed": False,
            "turns_used": 0,
            "l2_turns_used": 0,
            "steps_logged": 0,
            "finished": False,
            "elapsed_s": 0.0,
            "error": f"CorruptResultJSON: {exc}",
            "usage": {},
            "ctx_stats": {},
            "config": {},
            "trial_dir": _rel_path(trial_dir),
        }

    task_name = str(result.get("task_name") or trial_dir.name.split("__")[0])

    metrics_path = trial_dir / "agent" / "active_memory_metrics.json"
    metrics: dict[str, Any] = {}
    if metrics_path.exists():
        try:
            loaded = json.loads(metrics_path.read_text())
            if isinstance(loaded, dict):
                metrics = loaded
        except Exception:
            metrics = {}
    if not metrics:
        agent_res = result.get("agent_result")
        if isinstance(agent_res, dict) and isinstance(agent_res.get("metadata"), dict):
            metrics = agent_res["metadata"]

    reward = _extract_reward(result)
    error = _extract_error(result, reward, has_metrics=bool(metrics))
    passed = bool(error is None and reward is not None and reward >= 1.0)

    usage = metrics.get("usage") if isinstance(metrics.get("usage"), dict) else {}
    ctx_stats = metrics.get("ctx_stats") if isinstance(metrics.get("ctx_stats"), dict) else {}
    config = metrics.get("config") if isinstance(metrics.get("config"), dict) else {}

    return {
        "task_name": task_name,
        "arm": arm_name,
        "reward": reward,
        "passed": passed,
        "turns_used": int(metrics.get("turns_used", 0) or 0),
        "l2_turns_used": int(metrics.get("l2_turns_used", 0) or 0),
        "steps_logged": int(metrics.get("steps_logged", 0) or 0),
        "finished": bool(metrics.get("finished", False)),
        "elapsed_s": float(metrics.get("elapsed_s", 0.0) or 0.0),
        "error": error,
        "usage": usage,
        "ctx_stats": ctx_stats,
        "config": config,
        "trial_dir": _rel_path(trial_dir),
    }


def collect_job_group(
    jobs_dir: Path,
    arms: list[str] | None = None,
    task_filter: set[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Collect all trial records from ``jobs/<job-group>/<arm>/*``.

    If multiple trial directories exist for the same ``(arm, task_name)`` (e.g., retries),
    prefers a zero-error trial and breaks ties by most recent ``result.json`` mtime.
    """
    if not jobs_dir.exists():
        raise FileNotFoundError(f"Job group directory not found: {jobs_dir}")

    if arms:
        arm_list = list(arms)
    else:
        arm_list = sorted(p.name for p in jobs_dir.iterdir() if p.is_dir())

    arm_rank = {a: idx for idx, a in enumerate(arm_list)}
    selected: dict[tuple[str, str], tuple[int, float, dict[str, Any]]] = {}

    for arm in arm_list:
        arm_dir = jobs_dir / arm
        if not arm_dir.is_dir():
            print(f"[WARN] Arm directory missing, skipping: {arm_dir}", file=sys.stderr)
            continue
        for child in sorted(arm_dir.iterdir()):
            if not child.is_dir():
                continue
            res_path = child / "result.json"
            if not res_path.exists():
                continue
            rec = parse_trial_dir(child, arm_name=arm)
            if rec is None:
                continue
            if task_filter and rec["task_name"] not in task_filter:
                continue

            key = (arm, rec["task_name"])
            is_clean = 1 if rec["error"] is None else 0
            mtime = res_path.stat().st_mtime
            prev = selected.get(key)
            if prev is None or (is_clean, mtime) > (prev[0], prev[1]):
                selected[key] = (is_clean, mtime, rec)

    records = [entry[2] for entry in selected.values()]
    records.sort(key=lambda r: (r["task_name"], arm_rank.get(r["arm"], 999), r["arm"]))
    return arm_list, records


def write_jsonl(records: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _usage_int(rec: dict[str, Any], key: str) -> int:
    u = rec.get("usage")
    if isinstance(u, dict):
        return int(u.get(key, 0) or 0)
    return 0


def _usage_float(rec: dict[str, Any], key: str) -> float:
    u = rec.get("usage")
    if isinstance(u, dict):
        return float(u.get(key, 0.0) or 0.0)
    return 0.0


def print_summary(job_group: str, arms: list[str], records: list[dict[str, Any]]) -> None:
    """Print collection diagnostics, zero-error paired table, and McNemar/Wilcoxon tests."""
    by_arm_all: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    by_arm_clean: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
    errors: list[dict[str, Any]] = []

    for rec in records:
        arm = rec["arm"]
        by_arm_all.setdefault(arm, []).append(rec)
        if rec["error"] is None:
            by_arm_clean.setdefault(arm, {})[rec["task_name"]] = rec
        else:
            errors.append(rec)

    active_arms = [a for a in arms if by_arm_all.get(a)]
    print(f"\n=== Collection Diagnostics: {job_group} ===")
    for arm in arms:
        total = len(by_arm_all.get(arm, []))
        clean = len(by_arm_clean.get(arm, {}))
        errored = total - clean
        print(f"  {arm:20s}: total={total:2d} | clean={clean:2d} | errors={errored:2d}")

    if errors:
        print("\n--- Flagged Infrastructure / Trial Errors (excluded from paired stats) ---")
        for rec in errors:
            print(f"  [ERROR] {rec['arm']:20s} | {rec['task_name']:32s} | {rec['error']}")

    if not active_arms:
        print("\nNo trial records found.")
        return

    paired_tasks = sorted(set.intersection(*(set(by_arm_clean[a]) for a in active_arms)))
    n_paired = len(paired_tasks)

    if n_paired == 0:
        print(f"\n=== Per-Arm Clean Summary: {job_group} (no common zero-error paired tasks across all arms) ===")
        for arm in active_arms:
            rs = list(by_arm_clean[arm].values())
            if not rs:
                print(f"  {arm:20s}: 0 clean tasks")
                continue
            n = len(rs)
            passed = sum(bool(r["passed"]) for r in rs)
            lo, hi = wilson_ci(passed, n)
            in_tok = sum(_usage_int(r, "total_input_tokens") for r in rs)
            cost = sum(_usage_float(r, "total_cost_usd") for r in rs)
            turns = sum(r["turns_used"] for r in rs) / n
            l2 = sum(r["l2_turns_used"] for r in rs) / n
            print(
                f"  {arm:20s}: pass={passed:2d}/{n:2d} ({passed / n * 100:5.1f}%, CI [{lo * 100:4.1f},{hi * 100:4.1f}])"
                f" | turns={turns:4.1f} (L2={l2:3.1f}) | in_tok={in_tok:10,d} | cost=${cost:.4f}"
            )
        return

    print(f"\n=== Paired TB 2.0 Summary: {job_group} (zero-error paired N={n_paired}) ===")
    for arm in active_arms:
        rs = [by_arm_clean[arm][t] for t in paired_tasks]
        passed = sum(bool(r["passed"]) for r in rs)
        lo, hi = wilson_ci(passed, n_paired)
        in_tok = sum(_usage_int(r, "total_input_tokens") for r in rs)
        cost = sum(_usage_float(r, "total_cost_usd") for r in rs)
        turns = sum(r["turns_used"] for r in rs) / n_paired
        l2 = sum(r["l2_turns_used"] for r in rs) / n_paired
        print(
            f"  {arm:20s}: pass={passed:2d}/{n_paired:2d} ({passed / n_paired * 100:5.1f}%, CI [{lo * 100:4.1f},{hi * 100:4.1f}])"
            f" | turns={turns:4.1f} (L2={l2:3.1f}) | in_tok={in_tok:10,d} | cost=${cost:.4f}"
        )

    for baseline in BASELINE_ARMS:
        if baseline not in active_arms:
            continue
        others = [a for a in active_arms if a != baseline]
        if not others:
            continue
        print(f"\n--- Paired Stats vs {baseline} (N={n_paired}) ---")
        b_pass = [bool(by_arm_clean[baseline][t]["passed"]) for t in paired_tasks]
        b_tok = [float(_usage_int(by_arm_clean[baseline][t], "total_input_tokens")) for t in paired_tasks]
        b_cost = [_usage_float(by_arm_clean[baseline][t], "total_cost_usd") for t in paired_tasks]
        for arm in others:
            a_pass = [bool(by_arm_clean[arm][t]["passed"]) for t in paired_tasks]
            a_tok = [float(_usage_int(by_arm_clean[arm][t], "total_input_tokens")) for t in paired_tasks]
            a_cost = [_usage_float(by_arm_clean[arm][t], "total_cost_usd") for t in paired_tasks]

            mc = mcnemar_exact(a_pass, b_pass)
            tok_s = paired_ratio_summary(a_tok, b_tok)
            cost_s = paired_ratio_summary(a_cost, b_cost)
            print(
                f"  {arm:20s} vs {baseline:17s}: "
                f"pass {mc['diff_pp']:+5.1f}pp ({mc['a_only']}-{mc['b_only']}, p={mc['p_value']:.4f}) | "
                f"in_tok {tok_s['total_pct_change']:+5.1f}% (med {tok_s['median_pct_change']:+5.1f}%, p={tok_s['wilcoxon_p']:.4f}) | "
                f"cost {cost_s['total_pct_change']:+5.1f}% (med {cost_s['median_pct_change']:+5.1f}%, p={cost_s['wilcoxon_p']:.4f})"
            )

    # Compact per-task pass/fail matrix
    col_w = max(10, *(len(a) for a in active_arms))
    header = f"  {'task_name':34s} | " + " | ".join(f"{a:^{col_w}s}" for a in active_arms)
    print(f"\n--- Per-Task Paired Matrix (N={n_paired}) ---")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for t in paired_tasks:
        vals = [1 if by_arm_clean[a][t]["passed"] else 0 for a in active_arms]
        marker = " *" if len(set(vals)) > 1 else ""
        row = " | ".join(f"{v:^{col_w}d}" for v in vals)
        print(f"  {t:34s} | {row}{marker}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run and collect paired Terminal-Bench 2.0 experiments sequentially across arms on Harbor/Daytona.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--job-group", required=True, help="Experiment group name (jobs stored under jobs/<job-group>/<arm>/)")
    p.add_argument(
        "--arms",
        default=None,
        help="Comma-separated list of arms (e.g. raw_log,rlm_sqlite_shaped,live_mem_a,live_mem_ab). "
        "Required unless --collect-only (in which case arm subdirectories are auto-discovered).",
    )
    p.add_argument("--tasks", default=None, help="Comma-separated Terminal-Bench 2.0 task names")
    p.add_argument("--tasks-file", default=None, help="Path to JSON file listing task names (e.g. results/tb2_scaled_30_tasks.json)")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="Harbor dataset identifier")
    p.add_argument("--env", default=DEFAULT_ENV, help="Harbor execution environment")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model name passed to Harbor (-m)")
    p.add_argument(
        "--n-concurrent",
        type=int,
        default=4,
        help=f"Harbor concurrent trial count (hard-capped at <= {DAYTONA_MAX_CONCURRENT} for Daytona)",
    )
    p.add_argument("--max-turns", type=int, default=28, help="Max container action turns (--ak max_turns=...)")
    p.add_argument("--max-output-tokens", type=int, default=4096, help="Max LLM output tokens (--ak max_output_tokens=...)")
    p.add_argument(
        "--agent-kwarg",
        "--ak",
        dest="agent_kwargs",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Extra agent kwarg forwarded via Harbor --ak (repeatable)",
    )
    p.add_argument("--jobs-root", default="jobs", help="Root directory for Harbor job groups")
    p.add_argument(
        "--out",
        default=None,
        help="Output JSONL path (defaults to results/<job-group>.jsonl)",
    )
    p.add_argument(
        "--collect-only",
        action="store_true",
        help="Skip running Harbor; only collect existing jobs/<job-group>/* into --out and print paired stats",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact sequential Harbor commands without executing them",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    # Raise soft open-file limit on macOS (default 256) so 20+ trial Harbor runs never hit EMFILE
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(4096, hard) if hard != resource.RLIM_INFINITY else 4096
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)

    arms = parse_csv(args.arms)
    tasks = load_tasks(args.tasks, args.tasks_file)
    extra_kwargs = parse_agent_kwargs(args.agent_kwargs)

    n_concurrent = args.n_concurrent
    if n_concurrent > DAYTONA_MAX_CONCURRENT:
        print(
            f"[WARN] --n-concurrent={n_concurrent} exceeds Daytona cap ({DAYTONA_MAX_CONCURRENT}); "
            f"clamping to {DAYTONA_MAX_CONCURRENT}.",
            file=sys.stderr,
        )
        n_concurrent = DAYTONA_MAX_CONCURRENT
    elif n_concurrent < 1:
        print(f"[WARN] --n-concurrent={n_concurrent} < 1; clamping to 1.", file=sys.stderr)
        n_concurrent = 1

    jobs_dir = Path(args.jobs_root) / args.job_group
    out_path = Path(args.out) if args.out else Path("results") / f"{args.job_group}.jsonl"

    if not args.collect_only:
        if not arms:
            parser.error("--arms is required unless --collect-only is set")
        if not tasks:
            parser.error("--tasks or --tasks-file is required unless --collect-only is set")

        harbor_bin = resolve_harbor_bin()
        jobs_dir.mkdir(parents=True, exist_ok=True)
        failed_arms: list[tuple[str, int]] = []

        for idx, arm in enumerate(arms, start=1):
            cmd = build_harbor_command(
                harbor_bin=harbor_bin,
                dataset=args.dataset,
                env=args.env,
                n_concurrent=n_concurrent,
                model=args.model,
                jobs_dir=jobs_dir,
                arm=arm,
                max_turns=args.max_turns,
                max_output_tokens=args.max_output_tokens,
                extra_kwargs=extra_kwargs,
                tasks=tasks,
            )
            print(f"\n[{idx}/{len(arms)}] Arm={arm} ({len(tasks)} tasks, -n {n_concurrent})")
            print("  CMD:", shlex.join(cmd))
            if args.dry_run:
                continue

            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                print(
                    f"[WARN] Harbor exited with code {proc.returncode} for arm={arm}; continuing to next arm.",
                    file=sys.stderr,
                )
                failed_arms.append((arm, proc.returncode))

        if args.dry_run:
            print("\nDry run complete (no Harbor jobs executed).")
            return 0

        if failed_arms:
            summary = ", ".join(f"{a}(rc={rc})" for a, rc in failed_arms)
            print(f"\n[WARN] Non-zero Harbor exits encountered: {summary}", file=sys.stderr)

    task_filter = set(tasks) if tasks else None
    collected_arms, records = collect_job_group(jobs_dir, arms=arms or None, task_filter=task_filter)
    write_jsonl(records, out_path)
    print(f"\nWrote {len(records)} trial records to {out_path}")
    print_summary(args.job_group, collected_arms, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
