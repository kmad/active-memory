# AGENTS.md — Onboarding & Operational Guide for Subsequent Agents

This file orients future coding/research agents picking up `active_memory`.

## 1. Repository Layout

- `src/active_memory/`
  - `store.py` — Immutable L2 `TraceStore` (SQLite + FTS5 + queryable `advances_goal`, `is_dead_end`, `invalidates_prior`, `char_len` columns + `LineageGroup` registry). Exposes `drill_down`, `drill_down_group`, `search_trace`, and RLM helpers (`fts`, `sql`, `step`, `obs`, `span`, `group`).
  - `scorer.py` — Prefill-only `JevStepScorer` (`dspy.experimental.TypeSafe("jev-latest")`, batched 3-`Noul` signature) with WAL-mode SQLite content-hash cache (`data/jev_score_cache.sqlite`) and `HeuristicStepScorer` for offline unit tests.
  - `rlm_repl.py` — Persistent auto-echoing `TraceREPL` bound to external L2 `TraceStore` (`trace`).
  - `shaper.py` — All context managers:
    - `RawLogContext` (`raw_log`)
    - `SlidingWindowContext` (`sliding_window`)
    - `ShapedContext` (`shaped_context`)
    - `RLMSqliteShapedContext` (`rlm_sqlite_shaped` / `rlm_v4_fold`: age-decaying fresh tip + L2 spill-on-write + watermark gate + selective Jev + TracePress `lm_fold` with `[#step_id]` citations)
  - `harbor_agent.py` — Harbor 0.28 `BaseAgent` (`ActiveMemoryAgent`, v0.3.0) wrapping all arms for Daytona sandboxes, with decoupled `action_turns` vs `max_l2_turns` and per-trial `active_memory_metrics.json` + `trace_summary.json` logging.
  - `eval_live.py` — Closed-loop 24-task SQLite + noisy service-log investigation benchmark.
  - `eval_whowhen.py` — Streaming failure attribution benchmark over `data/who_and_when/Hand-Crafted.parquet`.
  - `llm.py` — OpenRouter client + `UsageTracker` (tracks LLM, compaction/fold, and Jev tokens/cost separately).
  - `stats.py` — Exact McNemar (`binomtest`), 95% Wilson CIs, paired Wilcoxon summaries.
- `tests/test_shaper.py` — Offline unit tests (4 tests). **Always run `.venv/bin/pytest tests/ -q`** (not bare `pytest`, which tries to collect downloaded `terminal-bench/` container tests if present).
- `scripts/analyze_results.py` — Recomputes all tables, Wilson CIs, McNemar tests, and Wilcoxon tests directly from `results/*.jsonl`.
- `results/` — Committed raw JSONL outputs for all completed benchmarks:
  - `live_24.jsonl` (N=24 × 4 arms)
  - `whowhen_30.jsonl` (N=30 × 4 arms)
  - `tb2_sample_terra_10.jsonl` (N=10 × 6 arm iterations on `terminal-bench-sample@2.0`)
  - `tb2_scaled_30_tasks.json` (deterministic 30-task stride selection from `terminal-bench@2.0`)
  - `tb2_scaled_terra.jsonl` (N=21 clean 3-arm paired Terminal-Bench 2.0 results on `openai/gpt-6.1-terra`)
- `data/who_and_when/` — Committed `Hand-Crafted.parquet` and `Algorithm-Generated.parquet` from `Kevin355/Who_and_When`.
- `REPORT.md` — Complete experimental writeup with per-task matrices and honest limitations.

## 2. Environment & Dependencies

- Python **3.12+** is required (Harbor 0.28 requires `>=3.12`).
- `dspy[typesafe]` is pinned to `git = "https://github.com/rawwerks/dspy.git", branch = "feat/rdm-v0"` in `[tool.uv.sources]` because upstream PyPI `dspy==3.5.0` does not ship `dspy.experimental.TypeSafe`.
- `harbor[daytona]` is required for `-e daytona`.
- Env vars expected: `OPENROUTER_API_KEY`, `TYPESAFE_API_KEY`, `DAYTONA_API_KEY`.

## 3. Hard-Won Operational & Architectural Lessons

1. **Daytona concurrency cap (~4–5 sandboxes):** Never launch multiple concurrent `harbor run -e daytona` processes that sum to >5 sandboxes — Daytona will saturate and return `EnvironmentStartTimeoutError`. Run **one Harbor process at `-n 4`** at a time.
2. **Pre-download Harbor datasets before running:** Always run `.venv/bin/harbor datasets download terminal-bench@2.0` once up front so concurrent workers do not race on `~/.cache/harbor/tasks/`.
3. **Harbor 0.28 task filter flag:** Use `-i <task_name>` (`--include-task-name`), NOT `-t` (`-t` expects `org/name` package format).
4. **Never spill the fresh tip (`age=0`):** Spilling the observation the agent *just* requested (`spill_chars=1400` or `6000` on `age=0`) breaks coding agents on `sed`/diff/board reads and causes retry loops. Keep `fresh_k=1` up to `fresh_max_chars=18000` verbatim, then decay `age >= 1` to `spill_chars=2400`.
5. **Decouple L2 lookup turns from action turns:** Keep `max_l2_turns=8` separate from `max_turns=28` so trace lookups never starve container execution, and explicitly instruct the agent that `python_repl` is host-side trace-only (not container execution).
6. **Semantic state fold (`lm_fold`) matters:** Template tombstones alone underperformed `sliding_window` on TB 2.0 (4/9 vs 5/9); adding cheap `lm_fold` (`openai/gpt-6-luna`, ~$0.001/task) with `[#step_id]` citations made `rlm_v4_fold` strictly Pareto-better than `rlm_v3` (+11.1 pp pass, -9.9% cost) and matched `sliding_window` at N=21 (47.6%) at slightly lower cost ($2.82 vs $2.89).

## 4. Open Directions for Next Agents

- **Close the remaining 14 pp gap to `raw_log` on TB 2.0 (47.6% vs 61.9%):** Inspect the 3 discordant tasks (`merge-diff-arc-agi-task`, `mteb-leaderboard`, `protein-assembly`) in `results/tb2_scaled_terra.jsonl` to see whether raising `engage_chars` (24K → 48K–64K) or keeping a larger `recent_k` (6 → 10) preserves `raw_log` accuracy while still cutting cost on 50K–800K token runs.
- **Prefix-cache-friendly epoch packing:** Freeze older shaped blocks (`lm_fold` + lineage groups) across epochs so Anthropic/OpenAI prompt caching hits on the prefix.
- **Longer horizons (`max_turns=50+`) or smaller context windows:** On ≤28 turns, `raw_log` still fits inside `gpt-6.1-terra`'s context window. Testing 50–80 turn trajectories (or AppWorld / SWE-bench Verified) will test the regime where `raw_log` genuinely overflows or suffers severe context rot.
