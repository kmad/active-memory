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
- [ ] **2.1 Live cache sanity probe**
  - Verify OpenRouter returns non-zero `cache_read_input_tokens` / `cache_creation_input_tokens` and accurate `usage.cost` on both `compact-2026-01-12` and plain messages with `cache_control`.
- [ ] **2.2 Matched-threshold SWE-Marathon pilot (`N = 3` cached tasks: `stripe-clone`, `ruby-rust-port`, `rust-java-lsp`)**
  - Run matched `@50k` (`claude_compact_50k` vs `tracepress_haiku_50k`) and matched `@150k` (`claude_compact_150k` vs `tracepress_haiku_150k`), starting Colima first (`colima start`).
  - Verify zero recursive decay, non-zero cache hits on both arms, and lower post-compaction re-read rates.
- [x] **2.3 Forked-trajectory driver (`scripts/run_forked_eval.py` + `harbor_agent.py` workspace tar snapshots)**
  - Added container-agnostic `/app` + `/workspace` tar snapshot save/restore (`environment.download_file` / `upload_file`) inside `CCVTHarborAgent` and built `scripts/run_forked_eval.py` for multi-seed counterfactual forking from identical pre-compaction checkpoints.
- [ ] **2.4 Run forked-trajectory validation pilot** (3 tasks × 2 seeds once OpenRouter credits are topped up)

---

## Phase 3 — Scaled Defensible Evaluation & Final Report
- [ ] **3.1 Tier A — Full 6-task SWE-Marathon matched comparison**
  - Tasks: `ruby-rust-port`, `kubernetes-rust-rewrite`, `rust-java-lsp`, `biofabric-rust-rewrite`, `stripe-clone`, `wasm-simd`.
  - Arms: `claude_compact_50k`, `tracepress_haiku_50k`, `claude_compact_150k`, `tracepress_haiku_150k`.
  - Plus `tracepress_sonnet_150k` ablation on 3 tasks to isolate compaction algorithm from Haiku cost tiering.
- [x] **3.2a Tier B — Build chained multi-ticket persistent repo benchmark (`src/ccvt/tasks_chained_repo.py`)**
  - Built 20 deterministic repos across 4 domains (`ledger`, `router`, `scheduler`, `pipeline` × 5 seeds), each with 5 sequential tickets, ~90K-char CI/prod diagnostic logs, conversational Ticket 1–2 constraints tested by hidden Ticket 5 pytest verifier, built-in fork checkpoints, and offline starter (0/5) vs oracle (5/5) pytest verification; wired into `python -m ccvt.runner --suite chained_repo`.
- [ ] **3.2b Tier B — Run 20-task chained multi-ticket paired evaluation**
  - Run `claude_compact_50k` vs `tracepress_haiku_50k` vs `tracepress_sonnet_50k` (and `@150k` subset) with prompt caching enabled for statistical power (exact McNemar, paired Wilcoxon, 95% Wilson & bootstrap CIs).
- [ ] **3.3 Analysis & Publication-Grade README / Report**
  - Report pass rate, dense partial/test score, cached USD cost, wall-clock + compaction latency, cache hit rate, post-compaction re-read rate, and `drill_down` lift.
  - Commit and push all raw JSONL files and updated `README.md`.
