# active_memory

Live, goal-conditioned working-context shaper and modular **live-learning memory** engine for long-horizon LLM agents — combining **TracePress** (streaming `lm_map`, hierarchical `lm_reduce` lineage groups, semantic `lm_fold`, lossless L2 drill-down), **Alex Zhang's "Shape" framing** (dense fresh turns + decaying, task-conditioned coarse history), **RLM externalized context** (immutable SQLite + FTS5 + persistent Python REPL), **TypeSafe `jev-latest`** (`dspy[typesafe]`) prefill-only step scoring, and composable **domain-agnostic live-memory plugins** (`ResourceRef` + `StepAdapter`s, LRU working sets, world-state/hazard tracking, and calibrated failure-to-rule learning).

See [`REPORT.md`](REPORT.md) for full experimental methodology, per-task matrices, and statistical tests, and [`AGENTS.md`](AGENTS.md) for agent onboarding and operational conventions.

---

## Architecture

```
Incoming (action_t, observation_t)
        |
        v
+-------------------------------------------------------------------+
| Pluggable StepAdapter (CompositeStepAdapter: Shell + GenericTool) |
|   Extracts domain-agnostic ResourceRef(kind, uri, slice_key, op)  |
|   across files, URLs/APIs, SQL tables, service logs, artifacts    |
+-------------------------------+-----------------------------------+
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
| L1: Prompt-Resident Working Context         |   | RLM Access Layer    |
|  LiveMemoryContext (src/active_memory/live) |   | Persistent TraceREPL|
|  - WorkingSetModule (Rec A): 3-resource LRU |   |  - trace.fts(q)     |
|    dense cache, write/re-read superseding,  |   |  - trace.sql(q)     |
|    structural outlines/summaries on decay   |   |  - trace.obs(id)    |
|  - WorldStateModule (Rec A): Turn-0 req     |   |  - trace.span(a,b)  |
|    checklist, mutated resources, hazards    |   |  - trace.group(gid) |
|  - FailureToRuleModule (Rec B v2): concise  |   +---------------------+
|    rules, hypothesis ledger, loop cooldown  |
|  + TracePress lm_fold, pinned facts,        |
|    lineage groups, age-decaying recent tail |
+---------------------------------------------+
```

---

## Visual Explainers

### 1. Side-by-Side Comparison of Base Context Architectures (Turns 1 → 12)
![Four context architectures side-by-side](assets/01_four_arms_comparison.gif)

### 2. Age-Decaying "Shape" + External L2 SQLite/FTS5 Lifecycle (`rlm_v4_fold`)
![Age-decaying Shape lifecycle](assets/02_age_decay_shape.gif)

### 3. TracePress (`lm_map` / `lm_reduce` / `lm_fold`) + TypeSafe `jev-latest` Scoring Pipeline
![TracePress and Jev scoring pipeline](assets/03_jev_tracepress_pipeline.gif)

### 4. Baseline Benchmark Tradeoffs & Early Engineering Arc
![Benchmark results dashboard](assets/04_benchmark_tradeoff.gif)

---

## Headline Results Across Cross-Domain Benchmarks

All raw trial records are committed in `results/` and can be re-verified with `.venv/bin/python scripts/analyze_results.py`.

### 1. Scaled Terminal-Bench 2.0 on Daytona (`v0.5.0`, `openai/gpt-6.1-terra`, Paired N = 20)
Source: `results/tb2_scaled20_v05.jsonl` (80 zero-error paired trials from `results/tb2_scaled_21_tasks.json`, `max_turns=28`, `max_output_tokens=4096`, real container test verifiers).

| Arm | Pass Rate (95% CI) | Avg Turns (L2) | LLM Input Tokens | Real Total Cost | vs `raw_log` | vs `rlm_sqlite_shaped` |
|---|---:|---:|---:|---:|---:|---:|
| `raw_log` | **17/20 (85.0%)** [64.0, 94.8] | **14.2** (0.0) | 3,815,477 | $4.4677 | — | +20.0 pp (4–0) |
| `rlm_sqlite_shaped` | 13/20 (65.0%) [43.3, 81.9] | 18.2 (0.9) | **1,725,132** | **$2.3728** | -20.0 pp, -54.8% tok ($p=0.0094$), -46.9% $ ($p=0.0266$) | — |
| **`live_mem_a` (Rec A)** | **17/20 (85.0%)** [64.0, 94.8] | 15.6 (1.2) | 1,936,005 | **$2.4272** | **+0.0 pp (1–1), -49.3% tok, -45.7% $** | **+20.0 pp (4–0), +2.3% $** |
| **`live_mem_ab` (Rec A+B v2)** | **17/20 (85.0%)** [64.0, 94.8] | 16.2 (0.9) | 2,242,975 | $2.6917 | **+0.0 pp (1–1), -41.2% tok, -39.8% $** | **+20.0 pp (4–0), +13.4% $** |

- **Full accuracy recovery at nearly half the cost:** Generalized `live_mem_a` closed 100% of the 20 pp gap between `rlm_sqlite_shaped` and `raw_log` at virtually identical cost to `rlm_sqlite_shaped` (+2.3%, $2.43 vs $2.37; total auxiliary module + Jev overhead was only $0.052 across all 20 tasks).
- **Direct proof of generalization:** Extending `WorkingSetModule` to generic `ResourceRef`s unlocked pure HTTP/API exploration on `mteb-leaderboard` (flipped from FAIL in file-only v0.4.0 to **PASS in 17 turns for $0.108**, -86% cost vs `raw_log`), and both `live_mem_a` and `live_mem_ab` beat `raw_log` on `dna-assembly`.
- **v0.3.0 → v0.5.0 evolution:** Fixing harness output truncation (`max_tokens=1200 → 4096`, malformed-JSON guards, full `cmd` & `[THOUGHT]` preservation) lifted `raw_log` from `13/21 (61.9%)` (`results/tb2_scaled_terra.jsonl`) to `17/20 (85.0%)`, while `live_mem_a`/`live_mem_ab` lifted shaped context from `10/21 (47.6%)` (`rlm_v4_fold`) to **`17/20 (85.0%)`**.

### 2. Live Multi-Turn Noisy DB & Log Investigation (Paired N = 24, 6 Arms)
Source: `results/live_24.jsonl` (`openai/gpt-6-luna` + `jev-latest`, exact 2-field deterministic verifiers over SQLite + noisy service logs).

| Arm | Pass Rate (95% CI) | Avg Turns | LLM Input Tokens | Jev Calls | Total Cost (`gpt-6-luna`) |
|---|---:|---:|---:|---:|---:|
| `raw_log` | **24/24 (100.0%)** [86.2, 100.0] | **8.9** | 1,082,123 | 0 | **$0.1397** |
| `sliding_window` | 23/24 (95.8%) [79.8, 99.3] | 16.1 | 860,178 | 0 | $0.1773 |
| `shaped_context` | 23/24 (95.8%) [79.8, 99.3] | 14.0 | **821,733 (-24.1%)** | 940 | $0.1471 (-17.0% vs sw, $p=0.0126$) |
| `rlm_sqlite_shaped` | 23/24 (95.8%) [79.8, 99.3] | 15.1 | 906,258 (-16.3%) | 585 | $0.1549 |
| `live_mem_a` (v0.5.0) | 22/24 (91.7%) [74.2, 97.7] | 12.1 | 1,101,626 | 491 | $0.2195 |
| **`live_mem_ab` (v0.5.0)** | **24/24 (100.0%)** [86.2, 100.0] | **11.3** | 1,082,870 | **461 (-51.0%)** | $0.2134 |

- **`live_mem_ab` is the only non-raw arm to achieve 100% parity with `raw_log` across both benchmarks** (`24/24` on `eval_live.py`, including `6/6` on `stale_override`, and `17/20 = 85.0%` on Terminal-Bench 2.0 at `-39.8%` cost).

### 3. Who&When Hand-Crafted Streaming Failure Attribution (Paired N = 30, 20–130 turns)
Source: `results/whowhen_30.jsonl` (`openai/gpt-6-luna` + `jev-latest`, trajectories up to 305K chars).

| Arm | Step ±1 Acc | Exact Step | Agent Exact | Joint | LLM Input Tokens | Frontier Cost (`claude-sonnet-5.5`) |
|---|---:|---:|---:|---:|---:|---:|
| `raw_log` | 6/30 (20.0%) | 3/30 (10.0%) | **14/30 (46.7%)** | **4/30 (13.3%)** | 844,674 | $2.6880 |
| `sliding_window` | 2/30 (6.7%) | 2/30 (6.7%) | 12/30 (40.0%) | 2/30 (6.7%) | 446,848 | $2.2078 |
| `shaped_context` | **7/30 (23.3%)** | **4/30 (13.3%)** | 10/30 (33.3%) | **4/30 (13.3%)** | 603,363 | $2.1195 |
| **`rlm_sqlite_shaped`** | 6/30 (20.0%) | **4/30 (13.3%)** | 11/30 (36.7%) | **4/30 (13.3%)** | **397,971 (-52.9%, $p=0.0003$)** | **$1.3488 (-49.8%)** |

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
# 1. Live DB/log investigation (N=24; supports raw_log, sliding_window, shaped_context, rlm_sqlite_shaped, live_mem_a, live_mem_ab)
.venv/bin/python -m active_memory.eval_live --n-per-archetype 6 --max-turns 18 --workers 6 \
  --arms raw_log rlm_sqlite_shaped live_mem_a live_mem_ab --out results/live_24.jsonl

# 2. Who&When streaming failure attribution (N=30, >=20 turns)
.venv/bin/python -m active_memory.eval_whowhen --n 30 --min-steps 20 --workers 6 --out results/whowhen_30.jsonl

# 3. Paired Terminal-Bench 2.0 on Daytona (runs one Harbor process at a time; enforces -n <= 5)
.venv/bin/harbor datasets download terminal-bench@2.0
.venv/bin/python scripts/run_tb2_experiment.py \
  --job-group tb2_scaled21_v05 \
  --arms raw_log,rlm_sqlite_shaped,live_mem_a,live_mem_ab \
  --tasks-file results/tb2_scaled_21_tasks.json \
  --n-concurrent 3 \
  --out results/tb2_scaled20_v05.jsonl
```
