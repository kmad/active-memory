# AGENTS.md — Onboarding & Operational Guide for Subsequent Agents

This file orients future coding/research agents picking up `active_memory`.

## 1. Repository Layout

- `src/active_memory/`
  - `store.py` — Immutable L2 `TraceStore` (SQLite + FTS5 + queryable `advances_goal`, `is_dead_end`, `invalidates_prior`, `char_len` columns + `LineageGroup` registry). Exposes `drill_down`, `drill_down_group`, `search_trace`, and RLM helpers (`fts`, `sql`, `step`, `obs`, `span`, `group`).
  - `scorer.py` — Prefill-only `JevStepScorer` (`dspy.experimental.TypeSafe("jev-latest")`, batched 3-`Noul` signature) with WAL-mode SQLite content-hash cache (`data/jev_score_cache.sqlite`) and `HeuristicStepScorer` for offline unit tests.
  - `rlm_repl.py` — Persistent auto-echoing `TraceREPL` bound to external L2 `TraceStore` (`trace`).
  - `shaper.py` — Core context managers (`RawLogContext`, `SlidingWindowContext`, `ShapedContext`, `RLMSqliteShapedContext` with terminal-native fast-paths and bounded aged actions).
  - `live/` — Modular, domain-agnostic live-learning memory plugin package:
    - `protocol.py` — `ResourceRef(kind, uri, slice_key, op)`, `StepEvent`, `StepAdapter`, and `MemoryModule` lifecycle interface (`on_init`, `on_step`, `should_keep_dense`, `is_superseded`, `format_decayed`, `render_sections`, `stats`).
    - `adapters.py` — Pluggable perception adapters: `GenericToolAdapter` (structured SQL/log/URL/artifact tools + JSON/tabular/log compression + generic hazards), `ShellStepAdapter` (shell file slices & shell hazard resolution), and `CompositeStepAdapter` (default).
    - `parser.py` — Zero-LLM deterministic shell/code analyzer & structural outliner (`exit_code`, `[THOUGHT]`/heredoc stripping, code/data outlines).
    - `world_state.py` — Recommendation A: domain-agnostic `WorkingSetModule` (3-resource / 24K-char `(kind, uri, slice_key)` LRU cache, post-write/re-read superseding, adapter compression) + `WorldStateModule` (Turn-0 requirement checklist, mutated-resource registry, active/resolved hazard tracker).
    - `live_learning.py` — Recommendation B (v2 calibrated): `FailureToRuleModule` (event-driven rule distillation capped at `max_rules=5`, hypothesis ledger with explicit refutation, identical-slice + URL-polling loop guard with 3-step cooldown).
    - `context.py` & `registry.py` — `LiveMemoryContext` (composes built-in modules + `StepAdapter` + arbitrary `extra_modules`) and `LIVE_PRESETS` (`live_mem_a`, `live_mem_b`, `live_mem_ab`).
  - `harbor_agent.py` — Harbor 0.28 `BaseAgent` (`ActiveMemoryAgent`, v0.5.0) wrapping all baseline and `live_mem_*` arms (`max_output_tokens=4096`, malformed JSON/truncation guards, `[THOUGHT]` preservation, full `cmd[:12000]`, explicit `OpenAI`/SQLite FD cleanup).
  - `eval_live.py` — Closed-loop 24-task SQLite + noisy service-log investigation benchmark.
  - `eval_whowhen.py` — Streaming failure attribution benchmark over `data/who_and_when/Hand-Crafted.parquet`.
  - `llm.py` — OpenRouter client + `UsageTracker` (tracks LLM, compaction/fold, and Jev tokens/cost separately).
  - `stats.py` — Exact McNemar (`binomtest`), 95% Wilson CIs, paired Wilcoxon summaries.
- `tests/test_shaper.py` & `tests/test_live_memory.py` — Offline unit tests (19 tests). **Always run `.venv/bin/pytest tests/ -q`** (not bare `pytest`, which tries to collect downloaded `terminal-bench/` container tests if present).
- `scripts/analyze_results.py` — Recomputes all tables, Wilson CIs, McNemar tests, and Wilcoxon tests directly from `results/*.jsonl`.
- `scripts/run_tb2_experiment.py` — Reusable paired Terminal-Bench 2.0 Harbor/Daytona runner and collector (`--job-group`, `--arms`, `--tasks-file`, `--collect-only`, enforces Daytona `-n <= 5` cap, runs strictly one Harbor process at a time).
- `results/` — Committed raw JSONL outputs for all completed benchmarks:
  - `live_24.jsonl` (N=24 × 6 arms: `raw_log` 24/24, `sliding_window` 23/24, `shaped_context` 23/24, `rlm_sqlite_shaped` 23/24, `live_mem_a` 22/24, `live_mem_ab` 24/24)
  - `whowhen_30.jsonl` (N=30 × 4 arms)
  - `tb2_sample_terra_10.jsonl` (N=10 × 6 arm iterations on `terminal-bench-sample@2.0`)
  - `tb2_scaled_30_tasks.json` & `tb2_scaled_21_tasks.json` (deterministic 30-task stride selection & 21 clean tasks from `terminal-bench@2.0`)
  - `tb2_scaled_terra.jsonl` (N=21 clean 3-arm paired Terminal-Bench 2.0 results on `openai/gpt-6.1-terra`, v0.3.0)
  - `tb2_live_8_tasks.json` & `tb2_live_v04_8.jsonl` (N=8 clean 4-arm paired v0.4.0 pilot: `raw_log` 7/8, `rlm_sqlite_shaped` 4/8, `live_mem_a` 7/8 at -43.8% cost, `live_mem_ab` 6/8)
  - `tb2_scaled20_v05.jsonl` (N=20 clean 4-arm paired v0.5.0 scaled results: `raw_log` 17/20, `rlm_sqlite_shaped` 13/20, `live_mem_a` 17/20 at -45.7% cost, `live_mem_ab` 17/20 at -39.8% cost)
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
