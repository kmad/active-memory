# Claude native compaction vs. TracePress

**Defensible live-compaction results (matched triggers + prompt caching + counterfactual forks).** Across two confound-controlled live coding benchmarks with identical Anthropic prompt caching and matched token triggers: (1) on 12 chained multi-ticket repo sessions (3–4 compactions/task at 50K), Haiku-mapped append-only TracePress cut cost **-63.0%** (`$6.14` vs `$16.58`, Wilcoxon p = 0.00049) and wall time **-17.4%** (p = 0.0024) with **0% vs 22%** post-compaction file re-reads, while native solved 12/12 vs 10/12 (McNemar p = 0.50); (2) on four counterfactual-forked SWE-Marathon codebases (both arms resuming from the exact same pre-compaction container & conversation snapshot), TracePress beat native on partial score (**0.459 vs 0.341** mean partial, including **0.920 vs 0.532** on `rust-java-lsp` and **11/12 vs 10/12** gates on `stripe-clone`) at virtually identical total cost (`$12.92` vs `$12.85`), while exposing a clear boundary condition: unbounded append-only epochs at a tight 50K trigger can self-saturate on 80-turn Rust loops (`wasm-simd`, 40 compactions).

## Paired results

Both systems used Claude Sonnet 5.5 through OpenRouter for the final answer. Native used server-side compaction. TracePress used Haiku 5.5 to summarize chunks and Sonnet to combine them, except in the live investigations, which used Sonnet throughout. The native threshold was 50K tokens for the audit, attribution, and investigation suites and 150K for the container suites in this table. The latter also included a 400K native arm, reported below.

| Benchmark | Native score | TracePress score | Native cost | TracePress cost |
|---|---:|---:|---:|---:|
| Telephone audit · exact answers | 0/12 | 12/12 | $15.73 | $5.39 |
| Who&When · correct agent and step within ±1 | 2/20 | 3/20 | $5.51 | $2.54 |
| Live investigation · tasks solved | 24/24 | 24/24 | $9.68 | $8.96 |
| Terminal-Bench 4 · tasks solved | 2/6 | 2/6 | $21.60 | $17.00 |
| Long-Horizon Terminal-Bench 2 · mean reward on 9 tasks | 0.542 | 0.543 | $3.51¹ | $3.93¹ |
| SWE-Marathon (uncached, mismatched triggers) · tasks solved (mean partial) on 4 tasks | 3/4 (0.957) | 1/4 (0.479) | $32.29 | $23.16 |
| **Chained multi-ticket repo (cached, matched @50K)** · tasks solved (mean partial) on 12 tasks | **12/12 (1.000)** | 10/12 (0.967) | $16.58 | **$6.14** |
| **SWE-Marathon forked (cached, matched @50K/@150K)** · mean partial on 4 counterfactual forks | 0.341 | **0.459** | $12.85 | $12.92 |

Costs are total recorded model spend for each set of paired tasks. The ledger uses provider charges when available and can fall back to token-based estimates. ¹Long-Horizon cost covers the eight tasks with complete usage in every arm. The ninth TracePress run timed out after producing scorable artifacts. [Cost accounting](src/ccvt/config.py) · [Harbor collector](scripts/run_tb2_ccvt.py)

## What the trials show

**Telephone audit.** Each task revealed its selection and arithmetic rules only after six single-use shards containing 108 authoritative records. TracePress answered all three fields correctly on every task. Native recovered the earliest approval code on all 12, but missed the account list and total on all 12 (exact paired McNemar p = 0.00049 for overall pass). An offline deterministic control also scored 12/12 by saving every line marked `[AUDIT_SHARD_RECORD]` and applying the policy after ingestion. The suite measures retention of clearly marked records under a delayed query. [Task generator and grader](src/ccvt/tasks_telephone.py) · [Trials](results/openrouter_telephone_12.jsonl)

The arms had different memory budgets. TracePress kept six separate shard digests totaling a median of 29,289 characters per task and could retrieve archived lines (three lookups across all tasks). The median final native compaction block was 7,409 characters. TracePress also used task-specific extraction instructions and could compress an incoming shard before the main model saw it. These differences leave the effects of retained space, recursive summarization, and retrieval unresolved. A general native capacity limit would require a separate experiment. [Shard handling](src/ccvt/tasks_telephone.py) · [Extraction prompts](src/ccvt/tracepress_engine.py)

**Who&When attribution.** The Haiku-map configuration cost 54% less than native on the paired tasks. Its three successes and native’s two successes were on different tasks (exact McNemar p = 1.0). Switching TracePress to a Sonnet mapper yielded 2/20 at $13.96. The targets were the longest eligible traces and always appeared as the first session. TracePress explicitly ranked candidate mistakes while summarizing each session. Accuracy on this sample leaves the methods’ relative ranking unresolved. [Task construction](src/ccvt/tasks_attribution.py) · [Native and Sonnet-map trials](results/openrouter_attribution_20.jsonl) · [Haiku-map trials](results/openrouter_attribution_20_haiku_map.jsonl)

**Live investigation.** Both arms solved every task across four SQLite and service-log task types. Native compacted on 20/24 tasks and TracePress on 11/24. The 7.4% aggregate cost difference was inconclusive (paired Wilcoxon p = 0.44). Restricting the comparison to runs where both arms compacted selects tasks based on behavior during the trial. [Trials](results/openrouter_live_agent_24.jsonl)

**Terminal-Bench 4.** On `ontology-kg-querying`, both arms failed. TracePress cost $6.55 and native at 150K cost $15.25. Across the other five tasks, TracePress cost **$10.45 versus $6.35** for native. Across all six, TracePress compacted ten times, native at 150K compacted once, and native at 400K never compacted (1/6 solved, $16.82). The 21% aggregate saving versus 150K is sensitive to task mix. A native 50K arm is needed to separate the effect of an earlier trigger from the effect of the compaction method. The main comparison uses the six tasks with complete three-arm results. [Paired trials](results/openrouter_tb4_clean_paired.jsonl) · [Sweep](results/openrouter_tb4_10.jsonl) · [Preflight](results/preflight_tb4.jsonl)

**Long-Horizon Terminal-Bench 2.** Completed runs used at most 42.2K peak input tokens. No compaction was recorded. The 400K native arm averaged 0.469 reward on nine tasks and cost $3.02 on the eight with complete usage. These runs describe performance below the trigger. They provide little evidence about compaction quality or the size of any harness overhead. The nine-task sample combines an eight-task sweep with one preflight task. [Paired trials](results/openrouter_lhtb2_9_paired.jsonl) · [Sweep](results/openrouter_lhtb2_8.jsonl) · [Preflight](results/preflight_lhtb2_v2.jsonl)

**SWE-Marathon (initial uncached runs).** Across four high-token tasks (`stripe-clone`, `vliw-kernel-optimization`, `wasm-simd`, `ruby-rust-port`; `max_turns=120`, local Docker/Colima), native at 150K solved 3/4 (mean partial 0.957, $32.29, 3 compactions), native at 400K solved 1/4 (mean partial 0.250, $66.55, 1 compaction at 398.7K peak tokens on `ruby-rust-port` costing $52.72 alone), and TracePress at 50K solved 1/4 (mean partial 0.479, $23.16, 39 compactions). On the two Rust ports, the 50K threshold evicted active source files repeatedly and `tp.LM` `max_tokens=2048/4096` truncated 30+ summaries; raising `max_tokens` to 8192/16384 and matching 150K eliminated thrashing (`ruby-rust-port`: 3 compactions, `$21.77` vs `$21.66`, failing only a literal anti-cheat string check `'Sequel::Database'`). [Paired trials](results/openrouter_swem_4_paired.jsonl) · [Matched-150K follow-up](results/openrouter_swem_tp150k_rust.jsonl) · [Preflight trials](results/preflight_swem_stripe.jsonl)

**Chained multi-ticket repo (defensible matched @50K + prompt caching + Sonnet-map ablation).** Across 12 five-ticket Python repo sessions (4 domains × 3 seeds, 3–4 compactions/task) with identical Anthropic ephemeral prompt caching (`cache_hit_ratio = 0.69` on both arms), plan-preserving append-only TracePress (`tracepress_haiku_50k`, with adaptive `choose_keep_turns`) cut total spend **-63.0%** (`$6.14` vs `$16.58`, paired Wilcoxon p = 0.00049, cheaper on 12/12 tasks) and wall-clock time **-17.4%** (`66.8s` vs `80.8s`, Wilcoxon p = 0.0024), while eliminating post-compaction file re-reads (**0/82 [0%]** vs native's **34/155 [22%]**). Native solved 12/12 vs TracePress's 10/12 (exact McNemar p = 0.50; both misses passed Tickets 1–4 cleanly [`partial = 0.80`] and missed one Ticket 5 check). Native spent **91.4%** of its bill (`$15.15`) on Sonnet-locked server-side compaction vs `$1.43` for Haiku-mapped TracePress (10.6× cheaper compaction). A 4-task same-model ablation (`tracepress_sonnet_50k`) solved **4/4** with higher cache hits (**0.84** vs **0.69**), faster latency (`80.2s` vs `85.6s`), and nearly identical cost (`$6.02` vs `$5.54`), cleanly separating architectural benefits from Haiku cost tiering. [Task suite](src/ccvt/tasks_chained_repo.py) · [12-task + ablation trials](results/openrouter_chained_repo_12.jsonl)

**SWE-Marathon counterfactual forks (matched triggers + prompt caching + identical pre-compaction checkpoints).** Using `scripts/run_forked_eval.py`, each task ran one shared uncompacted prefix to the exact trigger boundary, snapshotted both `fork_state.json` and the container workspace tarball (`workspace_restored=True` on 8/8 forked trials), and forked both arms from that identical state with prompt caching ON (`84%–96%` cache hit ratios, cutting 100-turn `ruby-rust-port` cost ~4.5× from `$21.66` uncached to `$4.47–$5.02`).
- `stripe-clone` (`@50K`, forked turn 8): TracePress **11/12 gates (0.917)** in 17 turns (`$0.72`, 333s) vs native 10/12 gates (0.833) in 75 turns (`$1.53`, 634s; **-52.6% cost**, **-47.5% time**, 5 vs 25 post-compaction re-reads).
- `rust-java-lsp` (`@150K`, forked turn 42): TracePress **0.920** partial (`$3.33`, 1237s, **96% cache hit**, **1/56 [2%]** re-reads) vs native **0.532** partial (`$3.74`, 1321s, 95% cache hit, **8/46 [17%]** re-reads) — **+38.8 pp** higher score at **-11.0%** lower cost.
- `ruby-rust-port` (`@150K`, forked turn 32): both scored `0.000` (native never replaced skeleton `start.sh`; TracePress compiled and launched `rj-rust` before tripping literal anti-cheat `'Sequel::Database'`), with TracePress cutting post-compaction re-reads in half (**19/103 [18%]** vs **44/111 [40%]**), cost **-11.0%** (`$4.47` vs `$5.02`), and time **-18.4%** (`1527s` vs `1872s`).
- `wasm-simd` (`@50K`, forked turn 6): boundary-condition failure mode — both scored `0.000` (`tracepress`: 1,931/31,767 tests compiled; `native`: rebuild failed), but unbounded append-only epochs at a tight 50K trigger accumulated ~41K tokens of epoch blocks alone, causing 40 compactions (`$4.40` vs `$2.56`). Append-only TracePress therefore requires either a wider trigger window (≥150K, where 3–4 epochs stay under 6% of context) or an epoch-budget cap / hierarchical rollup when running long trajectories at 50K. [Fork driver](scripts/run_forked_eval.py) · [4-task forked trials](results/openrouter_swem_4_forked_paired.jsonl)

## Reproduction

The commands below write new runs to `reruns/`. The attribution files both label TracePress rows `tracepress_mapreduce`. Analyze the files separately and identify the mapper by filename. Pooling them with the default analyzer collapses distinct configurations during deduplication. [Analyzer](src/ccvt/analyze.py)

```bash
cd experiments/claude_compaction_vs_tracepress
uv sync --python 3.12
mkdir -p reruns
echo "$PWD/src" > .venv/lib/python3.12/site-packages/ccvt_src.pth
.venv/bin/pytest tests -q -p no:cacheprovider      # 19 offline unit tests

# 1. Multi-Compaction Telephone Game (N=12 paired, 108 records / 6 compactions each)
.venv/bin/python -m ccvt.runner --suite telephone --n-telephone 12 \
  --arms claude_compact tracepress_tiered --workers 4 \
  --out-telephone reruns/openrouter_telephone_12.jsonl

# 2. Multi-Session Who&When Attribution (N=20 paired)
.venv/bin/python -m ccvt.runner --suite attribution --n-attribution 20 --workers 4 \
  --out-attribution reruns/openrouter_attribution_20.jsonl
.venv/bin/python -m ccvt.runner --suite attribution --n-attribution 20 \
  --arms tracepress_mapreduce --tp-map-model anthropic/claude-haiku-5.5 --workers 4 \
  --out-attribution reruns/openrouter_attribution_20_haiku_map.jsonl

# 3. Terminal-Bench 4.x CPU-only on Daytona (3 arms: claude@150k, claude@400k, tracepress_haiku_map)
.venv/bin/harbor datasets download terminal-bench/terminal-bench-cpu-only
.venv/bin/python scripts/run_tb2_ccvt.py --dataset terminal-bench/terminal-bench-cpu-only \
  --job-group rerun_ccvt_tb4_10 --n-concurrent 3 --max-turns 80 \
  --tasks terminal-bench/atrx-vep-crispr terminal-bench/batched-eval-parity \
          terminal-bench/bun-sourcemap-leak terminal-bench/ontology-kg-querying \
          terminal-bench/react-lead-form terminal-bench/wal-recovery-ordering \
  --out reruns/openrouter_tb4_clean_paired.jsonl

# 4. Long-Horizon Terminal-Bench 2.0 on Daytona (8-task sweep, dense rewards)
.venv/bin/harbor datasets download silrlab/long-horizon-terminal-bench-2.0
.venv/bin/python scripts/run_tb2_ccvt.py --dataset silrlab/long-horizon-terminal-bench-2.0 \
  --suite-name lhtb2 --job-group rerun_ccvt_lhtb2_8 --n-concurrent 3 --max-turns 80 \
  --tasks silrlab/alp-paper-reproduction silrlab/dicom-radiology-audit \
          silrlab/foldseek-paper-reproduction silrlab/materials-phase-diagram-audit \
          silrlab/matpower-opf-regression silrlab/spice-ephemeris-regression \
          silrlab/su2-airfoil-regression silrlab/unison-paper-reproduction \
  --out reruns/openrouter_lhtb2_8.jsonl

# 5. High-Volume Live Investigation (N=24 paired)
.venv/bin/python -m ccvt.runner --suite live_agent --n-per-archetype 6 --workers 4 \
  --out-live reruns/openrouter_live_agent_24.jsonl
```
