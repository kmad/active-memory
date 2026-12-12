"""Paired Harbor/Daytona runner & collector for Claude Compaction (@150K / @400K) vs. TracePress (Haiku map).

Runs strictly ONE Harbor process at a time with `-n <= 4` (respecting Daytona sandbox concurrency caps).
Collects container test verifier rewards + `ccvt_metrics.json` into a clean JSONL file compatible with `ccvt.analyze`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_DATASET = "terminal-bench/terminal-bench-cpu-only"
DEFAULT_ARMS = ["claude_compact_150k", "claude_compact_400k", "tracepress_haiku_map"]

ARM_DEFAULT_TRIGGERS: dict[str, int] = {
    "claude_compact_50k": 50_000,
    "claude_compact_150k": 150_000,
    "claude_compact_400k": 400_000,
    "claude_compact": 50_000,
    "tracepress_haiku_50k": 50_000,
    "tracepress_haiku_150k": 150_000,
    "tracepress_sonnet_50k": 50_000,
    "tracepress_sonnet_150k": 150_000,
    "tracepress_haiku_map": 50_000,
    "tracepress_tiered": 50_000,
    "tracepress_compact": 50_000,
    "prefix_capture": 50_000,
}

EXP_DIR = Path(__file__).resolve().parents[1]
HARBOR_BIN = EXP_DIR / ".venv" / "bin" / "harbor"


def run_arm(
    *,
    dataset: str,
    arm: str,
    tasks: list[str],
    jobs_dir: Path,
    model: str,
    map_model: str,
    max_turns: int,
    trigger_tokens: int,
    n_concurrent: int,
    env: str = "daytona",
    enable_prompt_cache: bool = True,
    append_only: bool = True,
    enable_drill_down: bool = True,
    stop_at_tokens: int | None = None,
    fork_state_path: str | None = None,
    override_daytona_limits: bool = False,
    override_cpus: int | None = None,
    override_memory_mb: int | None = None,
    override_storage_mb: int | None = None,
    timeout_multiplier: float | None = None,
) -> int:
    if env == "daytona" and n_concurrent > 4:
        raise ValueError("Keep n_concurrent <= 4 to avoid Daytona sandbox timeouts.")
    arm_dir = jobs_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(HARBOR_BIN),
        "run",
        "-d",
        dataset,
        "-e",
        env,
        "-n",
        str(n_concurrent),
        "--agent-import-path",
        "ccvt.harbor_agent:CCVTHarborAgent",
        "-m",
        f"openrouter/{model}",
        "--jobs-dir",
        str(arm_dir),
        "--agent-kwarg",
        f"arm={arm}",
        "--agent-kwarg",
        f"max_turns={max_turns}",
        "--agent-kwarg",
        f"trigger_tokens={trigger_tokens}",
        "--agent-kwarg",
        f"map_model={map_model}",
        "--agent-kwarg",
        f"enable_prompt_cache={'true' if enable_prompt_cache else 'false'}",
        "--agent-kwarg",
        f"append_only={'true' if append_only else 'false'}",
        "--agent-kwarg",
        f"enable_drill_down={'true' if enable_drill_down else 'false'}",
    ]
    if stop_at_tokens is not None:
        cmd.extend(["--agent-kwarg", f"stop_at_tokens={stop_at_tokens}"])
    if fork_state_path:
        cmd.extend(["--agent-kwarg", f"fork_state_path={fork_state_path}"])
    if override_daytona_limits:
        override_cpus = override_cpus or 4
        override_memory_mb = override_memory_mb or 8192
        override_storage_mb = override_storage_mb or 10240
    if override_cpus is not None:
        cmd.extend(["--override-cpus", str(override_cpus)])
    if override_memory_mb is not None:
        cmd.extend(["--override-memory-mb", str(override_memory_mb)])
    if override_storage_mb is not None:
        cmd.extend(["--override-storage-mb", str(override_storage_mb)])
    if timeout_multiplier is not None:
        cmd.extend(["--timeout-multiplier", str(timeout_multiplier)])
    for t in tasks:
        cmd.extend(["-i", t])
    print("RUNNING:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def collect(jobs_dir: Path, arms: list[str], out_jsonl: Path, suite_name: str = "tb4") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in arms:
        arm_dir = jobs_dir / arm
        if not arm_dir.exists():
            continue
        for res_file in sorted(arm_dir.rglob("result.json")):
            trial_dir = res_file.parent
            try:
                res = json.loads(res_file.read_text())
            except Exception:  # noqa: BLE001
                continue
            task_name = res.get("task_name")
            if not task_name:
                continue
            vr = res.get("verifier_result") or {}
            rewards = vr.get("rewards") or {}
            reward = float(rewards.get("reward", 0.0) or 0.0)
            exc = res.get("exception_info")
            exc_msg = (
                str(exc.get("exception_message") or exc.get("exception_type") or "")
                if isinstance(exc, dict)
                else ""
            )

            metrics_file = trial_dir / "agent" / "ccvt_metrics.json"
            metrics: dict[str, Any] = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
            vmetrics_file = trial_dir / "verifier" / "metrics.json"
            vmetrics: dict[str, Any] = {}
            if vmetrics_file.exists():
                try:
                    vmetrics = json.loads(vmetrics_file.read_text())
                except Exception:  # noqa: BLE001
                    vmetrics = {}
            partial_score = vmetrics.get("partial_score")
            if partial_score is None:
                # Fallback to ctrf.json test pass ratio if available
                ctrf_file = trial_dir / "verifier" / "ctrf.json"
                if ctrf_file.exists():
                    try:
                        summ = json.loads(ctrf_file.read_text()).get("results", {}).get("summary", {})
                        tot = int(summ.get("tests", 0) or 0)
                        pas = int(summ.get("passed", 0) or 0)
                        if tot > 0:
                            partial_score = round(pas / tot, 4)
                            vmetrics.setdefault("tests_passed", pas)
                            vmetrics.setdefault("tests_total", tot)
                    except Exception:  # noqa: BLE001
                        pass
            usage = metrics.get("usage") or {
                "main_calls": 0,
                "main_input_tokens": 0,
                "main_output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
                "main_cost_usd": 0.0,
                "compact_calls": 0,
                "compact_input_tokens": 0,
                "compact_output_tokens": 0,
                "compact_cost_usd": 0.0,
                "compaction_events": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_cost_usd": 0.0,
            }
            err = metrics.get("error") or exc_msg
            rows.append(
                {
                    "suite": suite_name,
                    "task_id": str(task_name),
                    "arm": arm,
                    "passed": bool(reward >= 1.0 and not exc_msg),
                    "reward": reward,
                    "partial_score": float(partial_score) if partial_score is not None else reward,
                    "verifier_metrics": {
                        k: vmetrics[k]
                        for k in ("partial_score", "tests_passed", "tests_total", "total_passed", "total_tests", "gates_passed", "gates_total")
                        if k in vmetrics
                    },
                    "turns_used": int(metrics.get("turns_used", 0)),
                    "pre_fork_turns": int(metrics.get("pre_fork_turns", 0)),
                    "steps_logged": int(metrics.get("steps_logged", 0)),
                    "drill_downs": int(metrics.get("drill_downs", 0)),
                    "drill_down_hits": int(metrics.get("drill_down_hits", 0)),
                    "finished": bool(metrics.get("finished", False)),
                    "peak_input_tokens": int(metrics.get("peak_input_tokens", 0)),
                    "summary_chars": metrics.get("summary_chars", []),
                    "epoch_chars": metrics.get("epoch_chars", []),
                    "compaction_turns": metrics.get("compaction_turns", []),
                    "compaction_latencies_s": metrics.get("compaction_latencies_s", []),
                    "total_compaction_latency_s": float(metrics.get("total_compaction_latency_s", 0.0)),
                    "file_reads_total": int(metrics.get("file_reads_total", 0)),
                    "file_rereads_total": int(metrics.get("file_rereads_total", 0)),
                    "file_reads_post_compaction": int(metrics.get("file_reads_post_compaction", 0)),
                    "file_rereads_post_compaction": int(metrics.get("file_rereads_post_compaction", 0)),
                    "reread_rate_post_compaction": float(metrics.get("reread_rate_post_compaction", 0.0)),
                    "cache_hit_ratio": float(metrics.get("cache_hit_ratio", 0.0)),
                    "enable_prompt_cache": metrics.get("enable_prompt_cache"),
                    "append_only": metrics.get("append_only"),
                    "enable_drill_down": metrics.get("enable_drill_down"),
                    "forked_from": metrics.get("forked_from"),
                    "elapsed_s": float(metrics.get("elapsed_s", 0.0)),
                    "error": err[:300],
                    "usage": usage,
                    "trial_dir": str(trial_dir),
                }
            )
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(r, default=str) for r in rows) + ("\n" if rows else ""))
    print(f"Collected {len(rows)} trial rows -> {out_jsonl}", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--job-group", default="ccvt_tb4_v1")
    p.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--model", default="anthropic/claude-sonnet-5.5")
    p.add_argument("--map-model", default="anthropic/claude-haiku-5.5")
    p.add_argument("--max-turns", type=int, default=80)
    p.add_argument("--tp-trigger-tokens", type=int, default=50_000)
    p.add_argument("--no-prompt-cache", action="store_true", help="disable Anthropic ephemeral prompt caching")
    p.add_argument("--recursive-tp", action="store_true", help="use legacy recursive TracePress instead of append-only epochs")
    p.add_argument("--no-drill-down", action="store_true", help="disable TracePress drill_down tool for ablation")
    p.add_argument("--stop-at-tokens", type=int, default=None, help="stop and save fork_state.json at token budget")
    p.add_argument("--fork-state-path", default=None, help="resume from a saved fork_state.json checkpoint")
    p.add_argument("--env", default="daytona", help="Harbor environment: daytona, docker, apple-container, etc.")
    p.add_argument("--n-concurrent", type=int, default=3)
    p.add_argument("--override-daytona-limits", action="store_true", help="cap cpu=4, mem=8192MB, disk=10240MB for Daytona")
    p.add_argument("--override-cpus", type=int, default=None)
    p.add_argument("--override-memory-mb", type=int, default=None)
    p.add_argument("--override-storage-mb", type=int, default=None)
    p.add_argument("--timeout-multiplier", type=float, default=None)
    p.add_argument("--suite-name", default="tb4")
    p.add_argument("--collect-only", action="store_true")
    p.add_argument("--out", default=str(EXP_DIR / "results" / "openrouter_tb4.jsonl"))
    args = p.parse_args()

    jobs_dir = EXP_DIR / "jobs" / args.job_group
    if not args.collect_only:
        for arm in args.arms:
            if arm in ARM_DEFAULT_TRIGGERS and arm.endswith(("50k", "150k", "400k")):
                trig = ARM_DEFAULT_TRIGGERS[arm]
            elif arm.startswith("tracepress"):
                trig = args.tp_trigger_tokens
            else:
                trig = ARM_DEFAULT_TRIGGERS.get(arm, 150_000)
            rc = run_arm(
                dataset=args.dataset,
                arm=arm,
                tasks=args.tasks,
                jobs_dir=jobs_dir,
                model=args.model,
                map_model=args.map_model,
                max_turns=args.max_turns,
                trigger_tokens=trig,
                n_concurrent=args.n_concurrent,
                env=args.env,
                enable_prompt_cache=not args.no_prompt_cache,
                append_only=not args.recursive_tp,
                enable_drill_down=not args.no_drill_down,
                stop_at_tokens=args.stop_at_tokens,
                fork_state_path=args.fork_state_path,
                override_daytona_limits=args.override_daytona_limits,
                override_cpus=args.override_cpus,
                override_memory_mb=args.override_memory_mb,
                override_storage_mb=args.override_storage_mb,
                timeout_multiplier=args.timeout_multiplier,
            )
            print(f"Arm {arm} (trigger={trig}) finished with rc={rc}", flush=True)
    collect(jobs_dir, args.arms, Path(args.out), suite_name=args.suite_name)


if __name__ == "__main__":
    main()
