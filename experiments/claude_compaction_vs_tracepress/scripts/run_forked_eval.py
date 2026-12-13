"""Counterfactual forked-trajectory Harbor evaluation driver (Phase 2.3).

Eliminates pre-compaction variance by:
  1. Running ONE shared uncompacted `prefix_capture` trajectory per task until `stop_at_tokens` is reached,
     saving `fork_state.json` (conversation + archive + file-read state) AND `fork_workspace.tar.gz`
     (exact container `/app` & `/workspace` filesystem snapshot).
  2. Forking every comparison arm (e.g., `claude_compact_50k`, `tracepress_haiku_50k`, `tracepress_sonnet_50k`)
     across `--seeds` repeats from that exact identical pre-compaction checkpoint.
  3. Collecting all forked trials into a single JSONL with seed, pre/post-fork turns, dense partial_score,
     cache_hit_ratio, compaction latency, and post-compaction file re-read rate.

Usage:
  DOCKER_CONFIG=/tmp/ccvt_docker_config DOCKER_HOST=unix:///Users/kmad/.colima/default/docker.sock \
  .venv/bin/python scripts/run_forked_eval.py \
    --dataset abundant/swe-marathon --env docker --suite-name swe_marathon_forked \
    --job-group ccvt_swem_fork50k --trigger-tokens 50000 --seeds 2 --max-turns 100 \
    --override-cpus 3 --override-memory-mb 6144 --timeout-multiplier 0.1 \
    --arms claude_compact_50k tracepress_haiku_50k tracepress_sonnet_50k \
    --tasks abundant/stripe-clone abundant/ruby-rust-port abundant/rust-java-lsp \
    --out results/openrouter_swem_fork50k.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_tb2_ccvt import ARM_DEFAULT_TRIGGERS, collect, run_arm


def task_slug(task: str) -> str:
    return task.split("/")[-1].replace(":", "_")


def find_latest_fork_checkpoint(prefix_dir: Path, task: str) -> Path | None:
    slug = task_slug(task)
    candidates = sorted(
        (p for p in prefix_dir.rglob("fork_state.json") if slug in str(p)),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="abundant/swe-marathon")
    p.add_argument("--env", default="docker")
    p.add_argument("--suite-name", default="swe_marathon_forked")
    p.add_argument("--job-group", default="ccvt_fork_v1")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--arms", nargs="+", default=["claude_compact_50k", "tracepress_haiku_50k"])
    p.add_argument("--trigger-tokens", type=int, default=50_000)
    p.add_argument("--seeds", type=int, default=2, help="fork repeats per (task, arm)")
    p.add_argument("--prefix-max-turns", type=int, default=60)
    p.add_argument("--max-turns", type=int, default=100, help="post-fork max turns per arm")
    p.add_argument("--model", default="anthropic/claude-sonnet-5.5")
    p.add_argument("--map-model", default="anthropic/claude-haiku-5.5")
    p.add_argument("--no-prompt-cache", action="store_true")
    p.add_argument("--recursive-tp", action="store_true")
    p.add_argument("--no-drill-down", action="store_true")
    p.add_argument("--override-cpus", type=int, default=3)
    p.add_argument("--override-memory-mb", type=int, default=6144)
    p.add_argument("--override-storage-mb", type=int, default=None)
    p.add_argument("--timeout-multiplier", type=float, default=0.1)
    p.add_argument("--collect-only", action="store_true")
    p.add_argument("--out", default=str(EXP_DIR / "results" / "openrouter_forked.jsonl"))
    args = p.parse_args()

    jobs_dir = EXP_DIR / "jobs" / args.job_group
    prefix_root = jobs_dir / "_prefix_capture"
    checkpoints: dict[str, Path] = {}

    if not args.collect_only:
        # Stage 1: Capture shared pre-compaction checkpoint per task (reusing existing checkpoint if present)
        for task in args.tasks:
            ckpt = find_latest_fork_checkpoint(prefix_root, task)
            if ckpt is not None:
                print(f"[reuse checkpoint] {task} -> {ckpt}", flush=True)
                checkpoints[task] = ckpt
                continue
            print(f"[capture prefix] {task} stop_at_tokens={args.trigger_tokens}", flush=True)
            run_arm(
                dataset=args.dataset,
                arm="prefix_capture",
                tasks=[task],
                jobs_dir=prefix_root,
                model=args.model,
                map_model=args.map_model,
                max_turns=args.prefix_max_turns,
                trigger_tokens=args.trigger_tokens,
                n_concurrent=1,
                env=args.env,
                enable_prompt_cache=not args.no_prompt_cache,
                stop_at_tokens=args.trigger_tokens,
                override_cpus=args.override_cpus,
                override_memory_mb=args.override_memory_mb,
                override_storage_mb=args.override_storage_mb,
                timeout_multiplier=args.timeout_multiplier,
            )
            ckpt = find_latest_fork_checkpoint(prefix_root, task)
            if ckpt is None:
                print(
                    f"WARNING: {task} finished before reaching {args.trigger_tokens} tokens "
                    "(no fork_state.json saved); skipping forked arms for this task.",
                    flush=True,
                )
            else:
                checkpoints[task] = ckpt

        # Stage 2: Fork each arm x seed from the exact same checkpoint
        for task, ckpt in checkpoints.items():
            for seed in range(args.seeds):
                for arm in args.arms:
                    arm_seed_dir = jobs_dir / f"seed_{seed}"
                    trig = (
                        ARM_DEFAULT_TRIGGERS[arm]
                        if arm in ARM_DEFAULT_TRIGGERS and arm.endswith(("50k", "150k", "400k"))
                        else args.trigger_tokens
                    )
                    print(f"[fork] task={task} seed={seed} arm={arm} trigger={trig} ckpt={ckpt}", flush=True)
                    run_arm(
                        dataset=args.dataset,
                        arm=arm,
                        tasks=[task],
                        jobs_dir=arm_seed_dir,
                        model=args.model,
                        map_model=args.map_model,
                        max_turns=args.max_turns,
                        trigger_tokens=trig,
                        n_concurrent=1,
                        env=args.env,
                        enable_prompt_cache=not args.no_prompt_cache,
                        append_only=not args.recursive_tp,
                        enable_drill_down=not args.no_drill_down,
                        fork_state_path=str(ckpt),
                        override_cpus=args.override_cpus,
                        override_memory_mb=args.override_memory_mb,
                        override_storage_mb=args.override_storage_mb,
                        timeout_multiplier=args.timeout_multiplier,
                    )

    # Stage 3: Collect across all seeds
    all_rows: list[dict[str, Any]] = []
    for seed in range(args.seeds):
        seed_dir = jobs_dir / f"seed_{seed}"
        if not seed_dir.exists():
            continue
        tmp_out = jobs_dir / f"_seed_{seed}.jsonl"
        seed_rows = collect(seed_dir, args.arms, tmp_out, suite_name=args.suite_name)
        for r in seed_rows:
            r["seed"] = seed
            all_rows.append(r)
        tmp_out.unlink(missing_ok=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, default=str) for r in all_rows) + ("\n" if all_rows else ""))
    print(f"Collected {len(all_rows)} forked trial rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
