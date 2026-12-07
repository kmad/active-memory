# active_memory

Live, goal-conditioned working-context shaper for long-horizon LLM agents — combining **TracePress** (streaming `lm_map`, hierarchical `lm_reduce` lineage groups, semantic `lm_fold`, lossless L2 drill-down), **Alex Zhang's "Shape" framing** (dense fresh turns + decaying, task-conditioned coarse history), **RLM externalized context** (immutable SQLite + FTS5 + persistent Python REPL), and **TypeSafe `jev-latest`** (`dspy[typesafe]`) prefill-only step scoring.

See [`REPORT.md`](REPORT.md) for full experimental methodology, per-task matrices, and statistical tests, and [`AGENTS.md`](AGENTS.md) for agent onboarding and operational conventions.

---

## Architecture

```
Incoming (action_t, observation_t)
        |
        v
+-------------------------------------------------------------------+
| L2: Immutable TraceStore (SQLite + FTS5, external to prompt)      |
|   steps(step_id, actor, action, observation, char_len,            |
|         advances_goal, is_dead_end, invalidates_prior)            |
|   steps_fts (FTS5) + LineageGroup registry (G1, G2, ...)          |
+-------------------------------+-----------------------------------+
                                |
       +------------------------+------------------------+
       |                                                 |
       v                                                 v
+---------------------------------------------+   +---------------------+
| L1: Prompt-Resident Working Context (Shape) |   | RLM Access Layer    |
|  1. Semantic State Fold (TracePress lm_fold |   | Persistent TraceREPL|
|     via gpt-6-luna w/ [#step_id] citations) |   |  - trace.fts(q)     |
|  2. Pinned Discoveries & Invalidations      |   |  - trace.sql(q)     |
|  3. Bounded Lineage Groups (G1..Gk)         |   |  - trace.obs(id)    |
|  4. Age-Decaying Recent Tail:               |   |  - trace.span(a,b)  |
|     - Fresh tip (fresh_k=1): up to 18K raw  |   |  - trace.group(gid) |
|     - Warm tail (age>=1): 2.4K preview      |   +---------------------+
+---------------------------------------------+
```

---

## Visual Explainers

### 1. Side-by-Side Comparison of All 4 Context Architectures (Turns 1 → 12)
![Four context architectures side-by-side](assets/01_four_arms_comparison.gif)

### 2. Age-Decaying "Shape" + External L2 SQLite/FTS5 Lifecycle (`rlm_v4_fold`)
![Age-decaying Shape lifecycle](assets/02_age_decay_shape.gif)

### 3. TracePress (`lm_map` / `lm_reduce` / `lm_fold`) + TypeSafe `jev-latest` Scoring Pipeline
![TracePress and Jev scoring pipeline](assets/03_jev_tracepress_pipeline.gif)

### 4. Paired Benchmark Results & Engineering Iteration Arc (75 Paired Tasks)
![Benchmark results dashboard](assets/04_benchmark_tradeoff.gif)

---

## Headline Results (75 Paired Tasks Across 3 Benchmarks)

All raw trial records are committed in `results/` and can be re-verified with `.venv/bin/python scripts/analyze_results.py`.

### 1. Scaled Terminal-Bench 2.0 on Daytona (`openai/gpt-6.1-terra`, Paired N = 21)
Source: `results/tb2_scaled_terra.jsonl` (`max_turns=28`, real container test verifiers).

| Arm | Pass Rate (95% CI) | Avg Turns | LLM Input Tokens | Real Total Cost | vs `raw_log` |
|---|---:|---:|---:|---:|---:|
| `raw_log` | **13/21 (61.9%)** [40.9, 79.2] | 20.0 | 4,354,297 | $5.6525 | — |
| `sliding_window` | 10/21 (47.6%) [28.3, 67.6] | 19.6 | 1,778,091 | $2.8928 | -59.2% tok, -48.8% $ ($p=0.0001$) |
| **`rlm_v4_fold`** | 10/21 (47.6%) [28.3, 67.6] | 21.2 | 1,798,329 | **$2.8218** | **-58.7% tok ($p=0.0005$), -50.1% $ ($p=0.0007$)** |

*McNemar pass rate: `rlm_v4_fold` vs `raw_log` `0–3` ($p=0.25$, n.s.); `rlm_v4_fold` vs `sliding_window` `1–1` ($p=1.00$).*

### 2. Who&When Hand-Crafted Streaming Failure Attribution (Paired N = 30, 20–130 turns)
Source: `results/whowhen_30.jsonl` (`openai/gpt-6-luna` + `jev-latest`, trajectories up to 305K chars).

| Arm | Step ±1 Acc | Exact Step | Agent Exact | Joint | LLM Input Tokens | Frontier Cost (`claude-sonnet-5.5`) |
|---|---:|---:|---:|---:|---:|---:|
| `raw_log` | 6/30 (20.0%) | 3/30 (10.0%) | **14/30 (46.7%)** | **4/30 (13.3%)** | 844,674 | $2.6880 |
| `sliding_window` | 2/30 (6.7%) | 2/30 (6.7%) | 12/30 (40.0%) | 2/30 (6.7%) | 446,848 | $2.2078 |
| `shaped_context` | **7/30 (23.3%)** | **4/30 (13.3%)** | 10/30 (33.3%) | **4/30 (13.3%)** | 603,363 | $2.1195 |
| **`rlm_sqlite_shaped`** | 6/30 (20.0%) | **4/30 (13.3%)** | 11/30 (36.7%) | **4/30 (13.3%)** | **397,971 (-52.9%, $p=0.0003$)** | **$1.3488 (-49.8%)** |

### 3. Live Multi-Turn Noisy DB & Log Investigation (Paired N = 24)
Source: `results/live_24.jsonl` (`openai/gpt-6-luna` + `jev-latest`, exact 2-field deterministic verifiers).

| Arm | Pass Rate | Avg Turns | LLM Input Tokens | Jev Calls | Total Cost (`gpt-6-luna`) |
|---|---:|---:|---:|---:|---:|
| `raw_log` | **24/24 (100.0%)** | 8.9 | 1,082,123 | 0 | $0.1397 |
| `sliding_window` | 23/24 (95.8%) | 16.1 | 860,178 | 0 | $0.1773 |
| `shaped_context` | 23/24 (95.8%) | 14.0 | **821,733 (-24.1%)** | 940 | **$0.1471 (-17.0% vs sw, $p=0.0126$)** |
| `rlm_sqlite_shaped` | 23/24 (95.8%) | 15.1 | 906,258 (-16.3%) | **585 (-37.8%)** | $0.1549 |

---

## Quickstart

Requires Python `>=3.12`, [`uv`](https://docs.astral.sh/uv/), and API keys (`OPENROUTER_API_KEY`, `TYPESAFE_API_KEY`, plus `DAYTONA_API_KEY` for Terminal-Bench 2.0 runs).

```bash
uv sync --python 3.12
.venv/bin/pytest tests/ -q
.venv/bin/python scripts/analyze_results.py
```

Run benchmarks:
```bash
# 1. Live DB/log investigation (N=24)
.venv/bin/python -m active_memory.eval_live --n-per-archetype 6 --max-turns 18 --workers 6 --out results/live_24.jsonl

# 2. Who&When streaming failure attribution (N=30, >=20 turns)
.venv/bin/python -m active_memory.eval_whowhen --n 30 --min-steps 20 --workers 6 --out results/whowhen_30.jsonl

# 3. Terminal-Bench 2.0 on Daytona (run one Harbor process at -n 4 to respect Daytona concurrency limits)
.venv/bin/harbor datasets download terminal-bench@2.0
.venv/bin/harbor run -d terminal-bench@2.0 -e daytona -n 4   -a active_memory.harbor_agent:ActiveMemoryAgent -m openai/gpt-6.1-terra   --ak arm=rlm_sqlite_shaped --ak max_turns=28 --ak max_l2_turns=8   --ak fresh_k=1 --ak spill_chars=2400 --ak fresh_max_chars=18000   --ak engage_chars=24000 --ak fold_every=5 --ak fold_model=openai/gpt-6-luna   -o jobs/tb2_run --job-name rlm_v4_fold
```
