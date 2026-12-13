# Running TODO — Rigorous Live Compaction Evaluation (Claude Native vs. TracePress)

Goal: Produce a defensible, confound-free head-to-head comparison of **TracePress as a live compaction engine** vs. **Anthropic native server-side compaction** (`compact-2026-01-12` via OpenRouter) on real long-horizon coding agents.

---

## Phase 1 — Harness & Engine Upgrades (Zero API Spend) — DONE
- [x] **1.1 Prompt caching parity (`src/ccvt/claude_client.py`)**
  - Added `apply_prompt_cache_breakpoints(...)` with up to 4 Anthropic `cache_control: {"type": "ephemeral"}` breakpoints identically across native compaction and TracePress (system + tools + immutable epoch boundary + rolling user prefix, never mutating input or tagging thinking/compaction blocks).
  - Fixed `last_message_input_tokens` to sum `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` so peak context and trigger thresholds stay exact under caching.
- [x] **1.2 Upgrade live TracePress engine (`src/ccvt/tracepress_engine.py`)**
  - Added domain-neutral `compact_coding_epoch(...)` with coding/agent extraction schema (files & changes, verified codebase facts/contracts, build/test status & active errors, ruled-out dead ends, active plan / next steps).
  - Included `assistant_plan` (assistant text reasoning/plan) alongside `tool_call` and `observation`.
  - Switched live mode to **append-only per-epoch digests** (zero recursive `summarize(summarize(...))` overwrite; earlier epochs remain byte-identical and prefix-cacheable).
- [x] **1.3 Upgrade Harbor live agent (`src/ccvt/harbor_agent.py`)**
  - Captured assistant text plans (`extract_assistant_text`) into archived step records.
  - Added matched-threshold + model-tiering ablation arms (`claude_compact_50k`, `claude_compact_150k`, `tracepress_haiku_50k`, `tracepress_haiku_150k`, `tracepress_sonnet_50k`, `tracepress_sonnet_150k`) + `enable_prompt_cache`, `append_only`, and `enable_drill_down` toggles.
  - Added counterfactual **trajectory checkpoint & fork** (`stop_at_tokens` to save `fork_state.json`, `fork_state_path` to resume identically across arms).
  - Added mechanistic telemetry in `ccvt_metrics.json`: `compaction_latencies_s`, `total_compaction_latency_s`, `compaction_turns`, `epoch_chars`, `file_reads_total`, `file_rereads_total`, `file_reads_post_compaction`, `file_rereads_post_compaction`, `reread_rate_post_compaction`, `cache_hit_ratio`, `drill_down_hits`, `pre_fork_turns`.
- [x] **1.4 Runner & Collector updates (`scripts/run_tb2_ccvt.py`)**
  - Registered all matched-threshold & Sonnet-map ablation arms in `ARM_DEFAULT_TRIGGERS`.
  - Wired `--no-prompt-cache`, `--recursive-tp`, `--no-drill-down`, `--stop-at-tokens`, `--fork-state-path` to Harbor and collected all new mechanistic telemetry fields into JSONL.
- [x] **1.5 Offline unit tests (`tests/test_unit.py`)**
  - Added 5 new unit tests covering prompt cache breakpoints, cached input token tracking, assistant-plan extraction + immutable epoch prefix caching, file-read / re-read parsing (ignoring writes & heredocs), and `fork_state.json` checkpoint round-trip.

---

## Phase 2 — Matched-Threshold & Forked Validation Pilot (After OpenRouter Top-Up)
- [x] **2.1 Live cache sanity probe**
  - Verified live on OpenRouter (2026-12-13) with refreshed key: both plain messages and `compact-2026-01-12` hit 99.6% cache reads on Turn 2 (`cr=4532/4574`, ~21× cost drop `$0.0114 -> $0.00055`), and `last_message_input_tokens` tracks full cached prompt size accurately.
- [x] **2.2 & 2.4 Matched-threshold & forked SWE-Marathon validation (`N = 4` counterfactual forks)**
  - Fixed `choose_keep_turns` tail-overflow double-compaction bug in `claude_client.py` / `harbor_agent.py` / `tasks_chained_repo.py`.
  - Ran 4 counterfactual forks on Colima with prompt caching ON (`stripe-clone` @50K, `wasm-simd` @50K, `ruby-rust-port` @150K, `rust-java-lsp` @150K -> `results/openrouter_swem_4_forked_paired.jsonl`).
  - Result: TracePress beat native on mean partial (`0.459` vs `0.341`), including `+38.8 pp` on `rust-java-lsp` (`0.920` vs `0.532`, `-11%` cost, `2%` vs `17%` re-reads) and `11/12` vs `10/12` gates on `stripe-clone` (`-52.6%` cost, `-47.5%` time); identified unbounded append-only epoch growth at 50K (`wasm-simd`, `comp=40`) as a concrete next improvement (epoch budget cap / hierarchical rollup).

---

## Phase 3 — Scaled Defensible Evaluation & Final Report
- [ ] **3.1 Optional Tier A expansion** — Add epoch-budget rollup for `@50k`, then run `kubernetes-rust-rewrite` & `biofabric-rust-rewrite` forks + `seeds=2` if scaling further.
- [x] **3.2a Tier B — Build chained multi-ticket persistent repo benchmark (`src/ccvt/tasks_chained_repo.py`)**
  - Built 20 deterministic repos across 4 domains (`ledger`, `router`, `scheduler`, `pipeline` × 5 seeds), each with 5 sequential tickets, ~168K-char inline CI/prod logs forcing 3–4 compactions, 7 cross-ticket conversational constraints verified by hidden Ticket 5 pytest grader, and offline starter (0/5) vs oracle (5/5) verification.
- [x] **3.2b Tier B — Run 12-task chained multi-ticket paired evaluation + 4-task Sonnet-map ablation**
  - Ran `N=12` matched-`@50K` (`claude_compact_50k` vs `tracepress_haiku_50k`) + `N=4` `tracepress_sonnet_50k` ablation (`results/openrouter_chained_repo_12.jsonl`, 28 trials, 0 errors, prompt caching ON).
  - Result: `-63.0%` cost (`$6.14` vs `$16.58`, Wilcoxon p=0.00049), `-17.4%` latency (p=0.0024), `0%` vs `22%` post-compaction re-reads, `10/12` vs `12/12` pass (McNemar p=0.50); Sonnet-map ablation got `4/4` with `0.84` vs `0.69` cache hit ratio.
- [x] **3.3 Analysis & Publication-Grade README**
  - Updated `README.md` with matched-trigger, prompt-cached, counterfactual-forked tables, statistical tests, mechanistic telemetry, and honest boundary conditions.
