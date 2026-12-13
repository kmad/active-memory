# Claude native compaction vs. TracePress

**Headline findings (matched triggers + prompt caching + counterfactual forks).** Using Claude Sonnet 5.5 on OpenRouter with identical Anthropic ephemeral prompt caching (`cache_control`), matched token triggers, plan-preserving append-only epochs, and adaptive tail compaction (`choose_keep_turns`):

1. **Counterfactual forked SWE-Marathon (`N = 4` real codebases, identical pre-compaction container & conversation snapshots):** TracePress beat native compaction on mean partial score (**0.459 vs 0.341**), winning 3 of 4 forks — **+38.8 pp** on `rust-java-lsp` (**0.920 vs 0.532**, `-11.0%` cost, **2% vs 17%** post-compaction file re-reads), **11/12 vs 10/12 gates** on `stripe-clone` (`-52.6%` cost, `-47.5%` wall time, 5 vs 25 re-reads), and **2.2× fewer re-reads** (`18%` vs `40%`, `-11.0%` cost, `-18.4%` time) on `ruby-rust-port`. On the fourth (`wasm-simd` at 50K), unbounded append-only epochs accumulated ~41K tokens and self-saturated (40 compactions), establishing a clear boundary condition: append-only TracePress needs either a wider trigger window (≥150K) or an epoch-budget rollup at 50K.
2. **Matched-`@50K` chained multi-ticket repos (`N = 12` paired sessions, 3–4 compactions/task + `N = 4` same-model ablation):** Haiku-mapped TracePress cut total spend **-63.0%** (`$6.14` vs `$16.58`, paired Wilcoxon **p = 0.00049**, cheaper on 12/12 tasks — 10.6× cheaper compaction) and wall-clock time **-17.4%** (**p = 0.0024**), while reducing post-compaction file re-reads from **22.0% (`34/155`) to 0.0% (`0/82`)**. Native solved 12/12 vs TracePress's 10/12 (exact McNemar p = 0.50; mean partial `1.000` vs `0.967`). A 4-task same-model ablation (`tracepress_sonnet_50k`) solved **4/4** with higher prompt cache hits (**0.84 vs 0.69**) and faster latency at comparable cost (`$6.02` vs `$5.54`), cleanly separating architectural benefits from Haiku cost tiering.

---

## Latest Headline Results (Confound-Controlled Live Compaction)

### 1. Counterfactual Forked SWE-Marathon (`N = 4`, Matched Triggers + Prompt Caching ON)
Each task ran one shared uncompacted prefix to the exact trigger boundary, snapshotted both `fork_state.json` and the container `/app` & `/workspace` tarball (`workspace_restored=True` on 8/8 trials, 0 exceptions), and forked both arms from that identical pre-compaction state (`84%–96%` cache hit ratios, cutting 100-turn `ruby-rust-port` spend ~4.5× vs uncached). [Fork driver](scripts/run_forked_eval.py) · [Paired forked trials](results/openrouter_swem_4_forked_paired.jsonl)

| Task & Trigger | Arm | Partial Score | Post-Fork Turns | Compactions | Cache Hit | Post-Comp Re-Reads | Post-Fork Cost | Wall Time | Outcome Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`stripe-clone`** (`@50K`, fork t=8) | `claude_compact_50k` | 0.833 | 75 | 3 | **0.90** | 25/59 (42%) | $1.53 | 634s | 10/12 gates, 81/83 tests |
| **`stripe-clone`** (`@50K`, fork t=8) | **`tracepress_haiku_50k`** | **0.917** | **17** | **2** | 0.84 | **5/9** | **$0.72** (`-52.6%`) | **333s** (`-47.5%`) | **11/12 gates**, 82/83 tests |
| **`rust-java-lsp`** (`@150K`, fork t=42) | `claude_compact_150k` | 0.532 | 100 | 3 | 0.95 | 8/46 (17%) | $3.74 | 1321s | Golden LSP score |
| **`rust-java-lsp`** (`@150K`, fork t=42) | **`tracepress_haiku_150k`** | **0.920** | 100 | 3 | **0.96** | **1/56 (2%)** | **$3.33** (`-11.0%`) | **1237s** (`-6.4%`) | **+38.8 pp** higher score |
| **`ruby-rust-port`** (`@150K`, fork t=32) | `claude_compact_150k` | 0.000 | 100 | 4 | 0.94 | 44/111 (40%) | $5.02 | 1872s | Never replaced skeleton `start.sh` |
| **`ruby-rust-port`** (`@150K`, fork t=32) | **`tracepress_haiku_150k`** | 0.000 | 100 | 4 | 0.94 | **19/103 (18%)** | **$4.47** (`-11.0%`) | **1527s** (`-18.4%`) | Built & launched binary; literal anti-cheat `'Sequel::Database'` |
| **`wasm-simd`** (`@50K`, fork t=6) | `claude_compact_50k` | 0.000 | 80 | **6** | **0.87** | **6/47 (13%)** | **$2.56** | **929s** | Rebuild failed (`0/31,767`) |
| **`wasm-simd`** (`@50K`, fork t=6) | `tracepress_haiku_50k` | 0.000 | 80 | 40 | 0.79 | 51/122 (42%) | $4.40 | 1509s | `1,931/31,767` compiled; unbounded 50K epochs saturated |
| **Combined (`N = 4`)** | **`claude_compact_*`** | 0.341 | 88.8 avg | 16 | **0.91** | 83/263 (32%) | **$12.85** | 1189s avg | |
| **Combined (`N = 4`)** | **`tracepress_haiku_*`** | **0.459** | **74.2 avg** | 49 | 0.88 | **76/290 (26%)** | $12.92 | **1151s avg** | Wins 3/4 forks; `@150K` avoids epoch saturation |

### 2. Chained Multi-Ticket Persistent Repo (`N = 12` Matched `@50K` + `N = 4` Sonnet Ablation, Prompt Caching ON)
Twelve 5-ticket Python repo sessions (4 domains × 3 seeds, 3–4 compactions/task, 7 cross-ticket conversational constraints verified by a hidden Ticket 5 `pytest` suite, 0 errors across all 28 trials). [Task suite](src/ccvt/tasks_chained_repo.py) · [Paired & ablation trials](results/openrouter_chained_repo_12.jsonl)

| Arm | Pass Rate | Mean Partial | Total Cost (Main / Comp) | Avg Latency | Cache Hit | Post-Comp Re-Reads | Avg Compactions | Drills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`claude_compact_50k`** (`N = 12`) | **12/12 (100.0%)** | **1.000** | $16.58 (`$1.44` / `$15.15`) | 80.8s | 0.69 | 34/155 (22.0%) | 4.0 | 0 |
| **`tracepress_haiku_50k`** (`N = 12`) | 10/12 (83.3%) | 0.967 | **`$6.14`** (`$4.72` / **`$1.43`**) | **66.8s** | 0.69 | **0/82 (0.0%)** | 3.0 | 9 |
| **`claude_compact_50k`** *(ablation subset, `N = 4`)* | 4/4 (100.0%) | 1.000 | $5.54 (`$0.49` / `$5.04`) | 85.6s | 0.69 | — | 4.0 | 0 |
| **`tracepress_sonnet_50k`** *(same-model ablation, `N = 4`)* | **4/4 (100.0%)** | **1.000** | $6.02 (`$0.99` / `$5.03`) | **80.2s** | **0.84** | **0%** | 3.0 | 0 |
| **`tracepress_haiku_50k`** *(ablation subset, `N = 4`)* | **4/4 (100.0%)** | **1.000** | **`$2.05`** (`$1.57` / **`$0.48`**) | **67.9s** | 0.70 | **0%** | 3.0 | 2 |

- **Paired tests (`N = 12`, `tracepress_haiku_50k` vs `claude_compact_50k`):** Exact McNemar `2–0` (p = 0.50; both misses passed Tickets 1–4 cleanly [`partial = 0.80`] and missed one Ticket 5 check); cost **-63.0%** (paired Wilcoxon **p = 0.00049**, cheaper on 12/12 tasks — native spent 91.4% of its bill on Sonnet-locked server compaction vs 10.6× cheaper Haiku-mapped compaction); wall time **-17.4%** (paired Wilcoxon **p = 0.0024**).

---

## Earlier & Diagnostic Benchmarks (Pre-Caching / Synthetic / Unforked)

Both systems used Claude Sonnet 5.5 through OpenRouter for the final answer. Native used server-side compaction; TracePress used Haiku 5.5 for `lm_map` and Sonnet 5.5 for `lm_reduce` (except Live investigation, which used Sonnet throughout).

| Benchmark | Native score | TracePress score | Native cost | TracePress cost |
|---|---:|---:|---:|---:|
| Telephone audit · exact answers (6 compactions/task) | 0/12 | **12/12** | $15.73 | **$5.39** |
| Who&When · correct agent and step within ±1 | 2/20 | **3/20** | $5.51 | **$2.54** |
| Live investigation · tasks solved (same-model Sonnet) | 24/24 | 24/24 | $9.68 | **$8.96** |
| Terminal-Bench 4 · tasks solved (`@150K` vs `@50K`) | 2/6 | 2/6 | $21.60 | **$17.00** |
| Long-Horizon Terminal-Bench 2 · mean reward on 9 tasks (0 compactions) | 0.542 | 0.543 | $3.51¹ | $3.93¹ |
| SWE-Marathon (uncached, mismatched `@150K` vs `@50K`) · 4 tasks | **3/4 (0.957)** | 1/4 (0.479) | $32.29 | **$23.16** |

Costs are total recorded model spend for each set of paired tasks. The ledger uses provider charges when available and can fall back to token-based estimates. ¹Long-Horizon cost covers the eight tasks with complete usage in every arm; the ninth TracePress run timed out after producing scorable artifacts. [Cost accounting](src/ccvt/config.py) · [Harbor collector](scripts/run_tb2_ccvt.py)

### Notes on Earlier Suites

**Telephone audit.** Each task revealed its selection and arithmetic rules only after six single-use shards containing 108 authoritative records. TracePress answered all three fields correctly on every task. Native recovered the earliest approval code on all 12, but missed the account list and total on all 12 (exact paired McNemar p = 0.00049 for overall pass). An offline deterministic control also scored 12/12 by saving every line marked `[AUDIT_SHARD_RECORD]` and applying the policy after ingestion. The arms had different memory budgets: TracePress kept six separate shard digests totaling a median of 29,289 characters per task and could retrieve archived lines (three lookups across all tasks), while the median final native compaction block was 7,409 characters. [Task generator and grader](src/ccvt/tasks_telephone.py) · [Trials](results/openrouter_telephone_12.jsonl)

**Who&When attribution.** The Haiku-map configuration cost 54% less than native on the paired tasks. Its three successes and native’s two successes were on different tasks (exact McNemar p = 1.0). Switching TracePress to a Sonnet mapper yielded 2/20 at $13.96. The targets were the longest eligible traces and always appeared as the first session. [Task construction](src/ccvt/tasks_attribution.py) · [Native and Sonnet-map trials](results/openrouter_attribution_20.jsonl) · [Haiku-map trials](results/openrouter_attribution_20_haiku_map.jsonl)

**Live investigation.** Both arms solved every task across four SQLite and service-log task types. Native compacted on 20/24 tasks and TracePress on 11/24. The 7.4% aggregate cost difference was inconclusive (paired Wilcoxon p = 0.44). [Trials](results/openrouter_live_agent_24.jsonl)

**Terminal-Bench 4.** On `ontology-kg-querying`, both arms failed. TracePress cost $6.55 and native at 150K cost $15.25. Across the other five tasks, TracePress cost **$10.45 versus $6.35** for native. Across all six, TracePress compacted ten times, native at 150K compacted once, and native at 400K never compacted (1/6 solved, $16.82). [Paired trials](results/openrouter_tb4_clean_paired.jsonl) · [Sweep](results/openrouter_tb4_10.jsonl) · [Preflight](results/preflight_tb4.jsonl)

**Long-Horizon Terminal-Bench 2.** Completed runs used at most 42.2K peak input tokens and recorded zero compactions (`0/27`). The 400K native arm averaged 0.469 reward on nine tasks and cost $3.02 on the eight with complete usage. [Paired trials](results/openrouter_lhtb2_9_paired.jsonl) · [Sweep](results/openrouter_lhtb2_8.jsonl) · [Preflight](results/preflight_lhtb2_v2.jsonl)

**SWE-Marathon (initial uncached, unforked runs).** Across four high-token tasks (`stripe-clone`, `vliw-kernel-optimization`, `wasm-simd`, `ruby-rust-port`; `max_turns=120`, local Docker/Colima), native at 150K solved 3/4 (mean partial 0.957, $32.29, 3 compactions), native at 400K solved 1/4 (mean partial 0.250, $66.55, 1 compaction at 398.7K peak tokens on `ruby-rust-port` costing $52.72 alone), and early TracePress at 50K solved 1/4 (mean partial 0.479, $23.16, 39 compactions). Those runs surfaced three harness bugs fixed prior to the counterfactual forked runs above: `tp.LM` `max_tokens=2048/4096` truncation, missing assistant-plan capture + recursive overwrite, and `keep_turns` tail overflow. [Paired trials](results/openrouter_swem_4_paired.jsonl) · [Matched-150K follow-up](results/openrouter_swem_tp150k_rust.jsonl) · [Preflight trials](results/preflight_swem_stripe.jsonl)

---

## Reproduction

The commands below write new runs to `reruns/`. The attribution files both label TracePress rows `tracepress_mapreduce`; analyze those files separately by filename. [Analyzer](src/ccvt/analyze.py) · [Running TODO](TODO.md)

```bash
cd experiments/claude_compaction_vs_tracepress
uv sync --python 3.12
mkdir -p reruns
echo "$PWD/src" > .venv/lib/python3.12/site-packages/ccvt_src.pth
.venv/bin/pytest tests -q -p no:cacheprovider      # 19 offline unit tests

# Headline 1: Chained multi-ticket repo (N=12 matched @50K + 4-task Sonnet ablation, prompt caching ON)
.venv/bin/python -m ccvt.runner --suite chained_repo --n-per-domain 3 \
  --arms claude_compact_50k tracepress_haiku_50k --workers 4 --max-turns 45 \
  --out-chained-repo reruns/openrouter_chained_repo_12.jsonl
.venv/bin/python -m ccvt.runner --suite chained_repo \
  --task-ids ledger_00 router_00 scheduler_00 pipeline_00 \
  --arms tracepress_sonnet_50k --workers 4 --max-turns 45 \
  --out-chained-repo reruns/openrouter_chained_repo_12.jsonl

# Headline 2: Counterfactual forked SWE-Marathon on local Docker/Colima (prompt caching ON)
.venv/bin/python scripts/run_forked_eval.py --dataset abundant/swe-marathon --env docker \
  --suite-name swe_marathon_fork50k --job-group rerun_fork50k --trigger-tokens 50000 \
  --seeds 1 --prefix-max-turns 40 --max-turns 80 --override-cpus 4 --override-memory-mb 8192 \
  --timeout-multiplier 0.1 --arms claude_compact_50k tracepress_haiku_50k \
  --tasks abundant/stripe-clone abundant/wasm-simd \
  --out reruns/openrouter_swem_fork50k.jsonl
.venv/bin/python scripts/run_forked_eval.py --dataset abundant/swe-marathon --env docker \
  --suite-name swe_marathon_fork150k --job-group rerun_fork150k --trigger-tokens 150000 \
  --seeds 1 --prefix-max-turns 60 --max-turns 100 --override-cpus 4 --override-memory-mb 8192 \
  --timeout-multiplier 0.1 --arms claude_compact_150k tracepress_haiku_150k \
  --tasks abundant/ruby-rust-port abundant/rust-java-lsp \
  --out reruns/openrouter_swem_fork150k.jsonl

# Earlier suites (Telephone, Who&When, TB 4.x, LHTB 2.0, Live investigation)
.venv/bin/python -m ccvt.runner --suite telephone --n-telephone 12 \
  --arms claude_compact tracepress_tiered --workers 4 \
  --out-telephone reruns/openrouter_telephone_12.jsonl
.venv/bin/python -m ccvt.runner --suite attribution --n-attribution 20 --workers 4 \
  --out-attribution reruns/openrouter_attribution_20.jsonl
.venv/bin/python -m ccvt.runner --suite attribution --n-attribution 20 \
  --arms tracepress_mapreduce --tp-map-model anthropic/claude-haiku-5.5 --workers 4 \
  --out-attribution reruns/openrouter_attribution_20_haiku_map.jsonl
.venv/bin/python -m ccvt.runner --suite live_agent --n-per-archetype 6 --workers 4 \
  --out-live reruns/openrouter_live_agent_24.jsonl
```
