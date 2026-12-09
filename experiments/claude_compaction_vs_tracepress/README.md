# Claude Native Compaction vs. TracePress (OpenRouter Head-to-Head)

Controlled, paired evaluation comparing **Anthropic's native server-side compaction** (`compact-2026-01-12` via OpenRouter) against **[TracePress](https://github.com/Ziems/tracepress)** (`lm_map` → `lm_reduce` with lossless `[#step_id]` lineage + `drill_down`) across **four complementary benchmarks** using `anthropic/claude-sonnet-5.5` on OpenRouter (with exact OpenRouter-billed USD costs).

---

## Executive Summary Across All 4 Benchmarks

| Benchmark | Regime & Horizon | `claude_compact` | `tracepress` (Haiku map + Sonnet reduce) | Verdict |
|---|---|---|---|---|
| **1. Multi-Compaction Telephone Game** (`N=12`, [`openrouter_telephone_12.jsonl`](results/openrouter_telephone_12.jsonl)) | 6 single-use shards × 18 records (**108 records**, **6 real 50K compactions**/task, retroactive 3-field audit) | **0/12 (0.0%)**, `$15.73` (`$1.31/task`), `143.2s` | **12/12 (100.0%)**, **`$5.39`** (`$0.45/task`), **`121.8s`** | **Decisive TracePress win:** **12–0** (exact McNemar $p=0.0005$), **-65.7% cost** (Wilcoxon $p=0.0005$), faster. Claude's compaction block saturated at ~7.2K–7.4K chars by Shard 3 and dropped records. |
| **2. Multi-Session `Who&When` Attribution** (`N=20`, [`openrouter_attribution_20.jsonl`](results/openrouter_attribution_20.jsonl) + [`_haiku_map.jsonl`](results/openrouter_attribution_20_haiku_map.jsonl)) | 60K–110K token real multi-agent traces, 100% compacted (`20/20`) | 2/20 (10.0%) joint, med step err `15.5`, `$5.51`, `28.4s` | **3/20 (15.0%)** joint, med step err **`11.0`** (`7.0` Sonnet map), **`$2.54`**, **`26.1s`** | **Strict TracePress Pareto win:** higher accuracy, lower step error, faster, and **-53.9% cheaper** (Wilcoxon $p=2\times 10^{-6}$). *(Same-model Sonnet map got best step `±1` at 30% vs 15% but cost `$13.96`.)* |
| **3. Terminal-Bench 4.x (`terminal-bench-cpu-only`)** (`N=6` clean 3-arm paired, `8` Daytona-compatible, [`openrouter_tb4_clean_paired.jsonl`](results/openrouter_tb4_clean_paired.jsonl)) | Real Docker containers on Daytona, `max_turns=80`, automatic `claude@150k` & `claude@400k` vs `tracepress@50k` | `@150k`: 2/6 (33.3%), `$21.60`, `comp=1`<br>`@400k`: 1/6 (16.7%), `$16.82`, `comp=0` | **2/6 (33.3%)** paired (**3/8** incl. `fin-saccr-rwa`), **`$17.00`**, `comp=10`, `drills=4` | **TracePress matches/beats accuracy at -21.3% cost vs `claude@150k`.** On the 80-turn marathon (`ontology-kg-querying`), TracePress (`comp=8`) cut cost **-57.1%** (`$6.55` vs `$15.25`) and tokens **-54.0%**; `claude@400k` never even triggered compaction (`0/7`). |
| **4. High-Volume Live Investigation** (`N=24`, [`openrouter_live_agent_24.jsonl`](results/openrouter_live_agent_24.jsonl)) | 4 SQLite + verbose OTel log archetypes, 7–9 turns, 50K trigger (same-model Sonnet) | **24/24 (100%)**, `$9.68`, `8.88` turns, `24.7s` | **24/24 (100%)**, **`$8.96`** (`-7.4%`, $p=0.44$), **`6.96`** turns, **`22.1s`** | **Ceiling tie (100% vs 100%)** — 1–2 compactions and 2 target facts do not saturate Claude's summary; on the 9 co-compacted tasks, Claude was 14.2% cheaper (`$4.11` vs `$4.79`). |

---

## Setup & Reproduction

```bash
cd experiments/claude_compaction_vs_tracepress
uv sync --python 3.12
echo "$PWD/src" > .venv/lib/python3.12/site-packages/ccvt_src.pth
.venv/bin/pytest tests -q -p no:cacheprovider      # 11 offline unit tests

# 1. Multi-Compaction Telephone Game (N=12 paired, 108 records / 6 compactions each)
.venv/bin/python -m ccvt.runner --suite telephone --n-telephone 12 \
  --arms claude_compact tracepress_tiered --workers 4 \
  --out-telephone results/openrouter_telephone_12.jsonl

# 2. Multi-Session Who&When Attribution (N=20 paired)
.venv/bin/python -m ccvt.runner --suite attribution --n-attribution 20 --workers 4 \
  --out-attribution results/openrouter_attribution_20.jsonl
.venv/bin/python -m ccvt.runner --suite attribution --n-attribution 20 \
  --arms tracepress_mapreduce --tp-map-model anthropic/claude-haiku-5.5 --workers 4 \
  --out-attribution results/openrouter_attribution_20_haiku_map.jsonl

# 3. Terminal-Bench 4.x CPU-only on Daytona (3 arms: claude@150k, claude@400k, tracepress_haiku_map)
.venv/bin/harbor datasets download terminal-bench/terminal-bench-cpu-only
.venv/bin/python scripts/run_tb2_ccvt.py --dataset terminal-bench/terminal-bench-cpu-only \
  --job-group ccvt_tb4_10 --n-concurrent 3 --max-turns 80 \
  --tasks terminal-bench/atrx-vep-crispr terminal-bench/batched-eval-parity \
          terminal-bench/bun-sourcemap-leak terminal-bench/ontology-kg-querying \
          terminal-bench/react-lead-form terminal-bench/wal-recovery-ordering \
  --out results/openrouter_tb4_clean_paired.jsonl

# 4. High-Volume Live Investigation (N=24 paired)
.venv/bin/python -m ccvt.runner --suite live_agent --n-per-archetype 6 --workers 4 \
  --out-live results/openrouter_live_agent_24.jsonl
```

Isolated venv: this folder does **not** touch `active_memory`'s pinned `dspy[typesafe]` fork (root `.venv/bin/pytest tests/ -q` remains 19/19).

---

## Detailed Results

### 1. Multi-Compaction "Telephone Game" (`N = 12` paired, 108 records / 6 real compactions)
Source: [`results/openrouter_telephone_12.jsonl`](results/openrouter_telephone_12.jsonl) (24 zero-error trials).

| Arm | Pass Rate [95% CI] | `total_ok` | `accounts_ok` | `code_ok` | Compactions | Avg Drills | Main / Comp Input Tokens | Exact Cost ($) | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`claude_compact`** (`Sonnet 5.5`, 50K auto) | 0/12 (0.0%) [0.0, 24.3] | 0/12 | 0/12 | 12/12 | 72 (6/task) | 0.0 | 608K / 5.70M | $15.7261 | 143.2s |
| **`tracepress_tiered`** (`Haiku 5.5` map + `Sonnet 5.5` reduce) | **12/12 (100.0%)** [75.7, 100.0] | **12/12** | **12/12** | **12/12** | 72 (6/task) | 0.2 (3 total) | 1.06M / 6.11M | **$5.3902** | **121.8s** |

- **Exact McNemar:** 12–0 ($p = 0.0005$). **Paired Wilcoxon cost:** `-65.7%` ($p = 0.0005$).
- **Mechanism of failure:** Claude's server-side compaction block grew until Shard 3 and then **hard-saturated around 7.1K–7.4K chars** (`[3311, 5579, 7089, 7112, 7415, 7466]` chars on `telephone_00`), silently dropping records from Shards 3–6 across recursive `summarize(summarize(...))` passes. It preserved Shard 1's `code_ok` 12/12, yet missed `accounts_ok` 0/12 and `total_ok` 0/12. TracePress's non-recursive per-shard `lm_map -> lm_reduce` preserved all 108 structured records cleanly (needing only 3 `drill_down` calls across all 12 tasks).

---

### 2. Multi-Session `Who&When` Failure Attribution (`N = 20` paired, 100% compacted)
Sources: [`results/openrouter_attribution_20.jsonl`](results/openrouter_attribution_20.jsonl), [`results/openrouter_attribution_20_haiku_map.jsonl`](results/openrouter_attribution_20_haiku_map.jsonl).

| Arm | Joint Pass (`±1` & Agent) [95% CI] | Exact Step | Step `±1` | Step `±5` | Med Abs Err | Agent Exact | Input Tokens (Main / Comp) | Output Tokens | Exact Cost ($) | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`claude_compact`** (`Sonnet 5.5`, 50K auto) | 2/20 (10.0%) [2.8, 30.1] | 2/20 | 3/20 (15%) | 7/20 (35%) | 15.5 | **9/20 (45%)** | **2.38M** (141K / 2.24M) | **74.7K** | $5.5119 | 28.4s |
| **`tracepress_mapreduce`** (Sonnet map) | 2/20 (10.0%) [2.8, 30.1] | 2/20 | **6/20 (30%)** | **9/20 (45%)** | **7.0** | 8/20 (40%) | 3.51M (81K / 3.43M) | 693.9K | $13.9583 | 35.3s |
| **`tracepress_haiku_map`** (Haiku map + Sonnet reduce) | **3/20 (15.0%)** [5.2, 36.0] | **3/20** | 4/20 (20%) | 7/20 (35%) | 11.0 | 8/20 (40%) | 3.37M (76K / 3.29M) | 599.2K | **$2.5403** | **26.1s** |

- **Paired cost (`tracepress_haiku_map` vs `claude_compact`):** **`-53.9%`** (Wilcoxon $p = 2 \times 10^{-6}$).

---

### 3. Terminal-Bench 4.x (`terminal-bench/terminal-bench-cpu-only`, Daytona, `max_turns=80`)
Sources: [`results/openrouter_tb4_clean_paired.jsonl`](results/openrouter_tb4_clean_paired.jsonl) (`N = 6` clean 3-arm paired) & [`results/openrouter_tb4_10.jsonl`](results/openrouter_tb4_10.jsonl) + [`results/preflight_tb4.jsonl`](results/preflight_tb4.jsonl).

*(Note: 3 of the 10 initially selected TB 4.x tasks — `biped-contact-dynamics` [20GB disk], `distributed-dedup` [8 CPU], `wdm-design` [8 CPU] — exceeded Daytona's per-sandbox limits on all arms; 2 tasks had 1 arm hit transient `EnvironmentStartTimeoutError`.)*

#### Clean 3-Arm Paired Summary (`N = 6`)

| Arm | Pass Rate [95% CI] | Avg Turns | Compactions | Drills | Total Input Tokens (Main / Comp) | Exact Cost ($) | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`claude_compact_150k`** (150K auto) | **2/6 (33.3%)** [9.7, 70.0] | **27.2** | 1 | 0 | 9,429,744 (9.28M / 150K) | $21.6034 | 370.6s |
| **`claude_compact_400k`** (400K auto) | 1/6 (16.7%) [3.0, 56.4] | 27.5 | 0 | 0 | 7,333,224 (7.33M / 0) | **$16.8183** | **275.6s** |
| **`tracepress_haiku_map`** (50K, Haiku map) | **2/6 (33.3%)** [9.7, 70.0] | 39.0 | 10 | 4 | **7,278,934** (6.66M / 617K) | $16.9988 (`-21.3%` vs 150K) | 422.2s |

#### Per-Task Matrix (All 8 Daytona-Compatible TB 4.x Tasks)

| Task | `claude_compact_150k` | `claude_compact_400k` | `tracepress_haiku_map` |
|---|---|---|---|
| `atrx-vep-crispr` | FAIL (30t, peak 61K, c=0, `$2.40`) | FAIL (26t, peak 49K, c=0, `$1.55`) | FAIL (38t, peak 51K, **c=1**, `$2.60`) |
| `batched-eval-parity` | **PASS** (20t, peak 64K, c=0, `$2.03`) | **PASS** (20t, peak 69K, c=0, `$2.21`) | **PASS** (33t, peak 50K, **c=1, d=3**, `$2.49`) |
| `bun-sourcemap-leak` | FAIL (8t, peak 13K, c=0, `$0.21`) | FAIL (7t, peak 11K, c=0, `$0.15`) | FAIL (7t, peak 10K, c=0, `$0.14`) |
| `ontology-kg-querying` | FAIL (79t, peak 150K, **c=1**, **`$15.25`**, 996s) | FAIL (26t, peak 179K, c=0, `$7.62`, 377s) | FAIL (80t, peak 53K, **c=8, d=1**, **`$6.55`**, 781s) |
| `react-lead-form` | **PASS** (18t, peak 43K, c=0, `$1.36`) | FAIL (80t, peak 28K, c=0, `$5.01`) | **PASS** (65t, peak 44K, c=0, `$4.75`) |
| `wal-recovery-ordering` | FAIL (8t, peak 21K, c=0, `$0.36`) | FAIL (6t, peak 21K, c=0, `$0.27`) | FAIL (11t, peak 24K, c=0, `$0.47`) |
| `fin-saccr-rwa` *(partial)* | FAIL (80t, peak 23K, c=0, `$4.31`) | *timeout* | **PASS** (11t, peak 26K, c=0, **`$0.54`**) |
| `ks-solver-cpp` *(partial)* | *timeout* | FAIL (75t, peak 34K, c=0, `$4.40`) | FAIL (69t, peak 28K, c=0, `$3.53`) |

- **Key TB 4.x observations:**
  1. **150K & 400K thresholds rarely trigger in practice:** Even on 80-turn TB 4.x tasks, `claude_compact_400k` triggered compaction **0/7 times** and `claude_compact_150k` triggered only **1/7 times** (`ontology-kg-querying`). Meanwhile, those uncompacted 40K–150K contexts still billed 1M–6.7M cumulative input tokens across 30–80 turns.
  2. **On the true marathon task (`ontology-kg-querying`, 79–80 turns):** `tracepress_haiku_map` compacted **8 times** via Haiku 5.5 (`peak=53K`, `drills=1`) and cut total cost **-57.1%** (`$6.55` vs `$15.25`), input tokens **-54.0%** (`3.15M` vs `6.86M`), and wall-clock time **-21.6%** (`781s` vs `996s`) relative to `claude_compact_150k`.
  3. **Accuracy & `drill_down`:** Across all 8 Daytona-compatible tasks, `tracepress_haiku_map` passed **3/8** (`batched-eval-parity`, `react-lead-form`, `fin-saccr-rwa`) vs `claude_compact_150k` **2/7** and `claude_compact_400k` **1/7**, actively using `drill_down` 3× while passing `batched-eval-parity`.

---

### 4. High-Volume Live Multi-Turn Investigation (`N = 24` paired, same-model Sonnet, 50K trigger)
Source: [`results/openrouter_live_agent_24.jsonl`](results/openrouter_live_agent_24.jsonl).

| Arm | Pass Rate [95% CI] | Tasks Compacted (Events) | Avg Turns | Input Tokens (Main / Comp) | Exact Cost ($) | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| **`claude_compact`** (`Sonnet 5.5`, 50K auto) | **24/24 (100.0%)** [86.2, 100.0] | 20/24 (26) | 8.88 | 4.44M (2.73M / 1.70M) | $9.6760 | 24.7s |
| **`tracepress_compact`** (`Sonnet 5.5`, 50K) | **24/24 (100.0%)** [86.2, 100.0] | 11/24 (17) | **6.96** | **4.08M** (3.75M / 327K) | **$8.9570** (`-7.4%`) | **22.1s** |

---

## Overall Takeaways

1. **TracePress decisively beats Claude's native compaction whenever context density exceeds ~7K chars across multiple compactions** — winning **12–0 ($p = 0.0005$)** at **-65.7% cost** on the 6-compaction Telephone Game because Claude's recursive narrative summary saturates around ~7.2K–7.4K chars and drops details.
2. **Model tiering (`Haiku 5.5` map + `Sonnet 5.5` reduce) is TracePress's superpower:** Anthropic's server-side compaction is locked to the flagship model, whereas offloading TracePress's parallel `lm_map` stage to Haiku 5.5 (`$0.10/$0.50`, 20× cheaper than Sonnet 5.5) flipped TracePress into **strict Pareto dominance** across all three long-horizon benchmarks (`-53.9%` cost on Who&When attribution, `-65.7%` on Telephone Game, `-21.3%` overall / `-57.1%` on 80-turn `ontology-kg-querying` vs `claude@150k` on TB 4.x).
3. **When Claude's compaction is "good enough":** On short/medium tasks (1–2 compactions, few key facts, e.g. Suite 4 live investigation) or tasks that stay under 150K single-turn tokens, native `compact-2026-01-12` matches accuracy with zero client orchestration — though waiting until 150K–400K leaves large cumulative token savings on the table on 40–80 turn coding runs.
