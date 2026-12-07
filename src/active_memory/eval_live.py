"""Evaluation 2: Live Multi-Turn Noisy Database & Log Investigation Agent.

Closed-loop multi-turn agent interacting with real SQLite databases + noisy multi-hundred-line
service logs across 24 procedurally generated forensic investigation tasks (4 archetypes x 6 seeds).

At every turn t:
  1. Agent sees ONLY the working context rendered by its arm (raw_log / sliding_window / shaped_context).
  2. Agent calls real environment tools (list_artifacts, run_sql, read_log, search_log) or drill_down.
  3. Incoming (action_t, observation_t) streams live into ctx.add_step(...) (Jev scores live in shaped_context).
  4. Final submit_answer is checked by an exact deterministic verifier.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from active_memory.live import build_live_context, is_live_arm
from active_memory.llm import UsageTracker, chat_completion, make_openrouter_client
from active_memory.scorer import JevStepScorer
from active_memory.shaper import RLMSqliteShapedContext, RLMShaperConfig, RawLogContext, ShapedContext, ShaperConfig, SlidingWindowContext
from active_memory.stats import mcnemar_exact, paired_ratio_summary, wilson_ci


@dataclass
class InvestigationTask:
    task_id: str
    archetype: str
    goal: str
    conn: sqlite3.Connection
    logs: dict[str, list[str]]
    expected_primary: str
    expected_secondary: str
    hint_schema: list[str] = field(default_factory=list)


def _noise_log_lines(rng: random.Random, service: str, n_lines: int, seed_tag: str) -> list[str]:
    levels = ["INFO", "DEBUG", "WARN", "INFO", "INFO", "WARN"]
    msgs = [
        "heartbeat ok latency_ms={lat} pool_active={pool} queue_depth={q}",
        "cache_miss key=sess:{h} fallback=replica-{r} elapsed_ms={lat}",
        "retry_transient upstream={svc}-edge code=503 attempt={a} backoff_ms={lat}",
        "metrics_flush batch={b} rows={r} compressed_bytes={cb}",
        "worker_poll partition={p} offset={off} lag={q} status=nominal",
        "tls_handshake_warn peer=10.{a}.{r}.{p} cipher=TLS_AES_256_GCM_SHA384",
        "slow_query_notice table=events_archive duration_ms={lat} scan_rows={cb}",
    ]
    out = []
    for i in range(n_lines):
        lv = rng.choice(levels)
        tpl = rng.choice(msgs)
        txt = tpl.format(
            lat=rng.randint(12, 980),
            pool=rng.randint(2, 64),
            q=rng.randint(0, 140),
            h=f"{seed_tag}{i:04x}",
            r=rng.randint(1, 9),
            svc=service,
            a=rng.randint(1, 3),
            b=rng.randint(100, 999),
            cb=rng.randint(1200, 98000),
            p=rng.randint(0, 15),
            off=rng.randint(10000, 99999),
        )
        out.append(f"2026-11-{10 + (i // 120):02d}T{(i // 15) % 24:02d}:{(i * 3) % 60:02d}:{(i * 7) % 60:02d}Z [{lv}] {service}: {txt}")
    return out


def build_billing_audit_task(idx: int) -> InvestigationTask:
    rng = random.Random(1000 + idx)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE accounts (account_id TEXT, company TEXT, tier TEXT, region TEXT);
        CREATE TABLE invoices (invoice_id TEXT, account_id TEXT, amount_cents INTEGER, status TEXT, period TEXT);
        CREATE TABLE payments (payment_id TEXT, invoice_id TEXT, paid_cents INTEGER, channel TEXT);
        CREATE TABLE adjustments (adj_id TEXT, invoice_id TEXT, delta_cents INTEGER, reason TEXT, created_by TEXT);
        CREATE TABLE audit_overrides (override_id TEXT, target_adj_id TEXT, action TEXT, note TEXT);
        """
    )
    target_acc = f"ACC-{410 + idx * 7}"
    target_company = f"HeliosGrid-{idx}"
    # Populate 18 accounts (17 distractors + 1 target)
    for a in range(18):
        aid = target_acc if a == 7 else f"ACC-{200 + a * 11}"
        comp = target_company if a == 7 else f"VendorCorp-{idx}-{a}"
        cur.execute("INSERT INTO accounts VALUES (?,?,?,?)", (aid, comp, rng.choice(["enterprise", "growth"]), rng.choice(["US", "EU", "APAC"])))

    # Target account has 4 invoices, payments, 2 adjustments, 1 of which is REVOKED in audit_overrides AND reconciler.log!
    inv_total = 0
    paid_total = 0
    target_invs = []
    for j in range(4):
        iid = f"INV-{idx}{j:02d}"
        amt = rng.randint(18000, 65000)
        paid = amt - rng.randint(1500, 6000)
        inv_total += amt
        paid_total += paid
        target_invs.append(iid)
        cur.execute("INSERT INTO invoices VALUES (?,?,?,?,?)", (iid, target_acc, amt, "open", f"2026-Q{(j % 4) + 1}"))
        cur.execute("INSERT INTO payments VALUES (?,?,?,?)", (f"PAY-{idx}{j:02d}", iid, paid, rng.choice(["wire", "ach"])))

    # Distractor invoices/payments
    for d in range(85):
        aid = f"ACC-{200 + rng.randint(0, 17) * 11}"
        if aid == target_acc:
            aid = "ACC-999"
        iid = f"INV-D{idx}-{d:03d}"
        amt = rng.randint(5000, 90000)
        cur.execute("INSERT INTO invoices VALUES (?,?,?,?,?)", (iid, aid, amt, "paid", "2026-Q3"))
        cur.execute("INSERT INTO payments VALUES (?,?,?,?)", (f"PAY-D{idx}-{d:03d}", iid, amt, "card"))

    # Two adjustments on target: adj_keep (valid credit), adj_revoked (invalidated by audit_overrides + log!)
    adj_keep_id = f"ADJ-{idx}A"
    adj_rev_id = f"ADJ-{idx}B"
    adj_keep_val = -rng.randint(800, 2200)  # valid credit reducing balance
    adj_rev_val = -rng.randint(3000, 5500)  # revoked credit!
    cur.execute("INSERT INTO adjustments VALUES (?,?,?,?,?)", (adj_keep_id, target_invs[1], adj_keep_val, "sla_credit_approved", "billing_bot"))
    cur.execute("INSERT INTO adjustments VALUES (?,?,?,?,?)", (adj_rev_id, target_invs[2], adj_rev_val, "duplicate_promo_credit", "legacy_sync"))
    for d in range(25):
        cur.execute("INSERT INTO adjustments VALUES (?,?,?,?,?)", (f"ADJ-D{d}", f"INV-D{idx}-{d:03d}", -500, "rounding", "billing_bot"))

    # Override revoking adj_rev_id
    cur.execute("INSERT INTO audit_overrides VALUES (?,?,?,?)", (f"OVR-{idx}1", adj_rev_id, "REVOKE", "Duplicate promo credit invalidated after Q3 audit"))
    for d in range(12):
        cur.execute("INSERT INTO audit_overrides VALUES (?,?,?,?)", (f"OVR-D{d}", f"ADJ-D{d}", "KEEP", "Verified"))
    conn.commit()

    # Extra fee noted ONLY in reconciler.log!
    late_fee_cents = rng.randint(450, 1450)
    net_owed_cents = (inv_total - paid_total) + adj_keep_val + late_fee_cents

    logs = {
        "gateway.log": _noise_log_lines(rng, "gateway", 220, f"gw{idx}"),
        "worker_a.log": _noise_log_lines(rng, "worker_a", 240, f"wa{idx}"),
        "worker_b.log": _noise_log_lines(rng, "worker_b", 220, f"wb{idx}"),
        "reconciler.log": _noise_log_lines(rng, "reconciler", 260, f"rc{idx}"),
    }
    # Inject misleading red herring in worker_a.log
    logs["worker_a.log"][110] = f"2026-11-11T08:14:22Z [WARN] worker_a: account={target_acc} provisional_unadjusted_gap={inv_total - paid_total + adj_keep_val + adj_rev_val} (NOTE: pre-override draft only)"
    # Inject authoritative late_fee + revocation confirmation in reconciler.log
    logs["reconciler.log"][185] = (
        f"2026-11-12T14:22:09Z [ERROR] reconciler: AUDIT_FINAL account={target_acc} company={target_company} "
        f"revoked_adjustment={adj_rev_id} manual_late_fee_cents={late_fee_cents} "
        f"rule='net_owed = sum(invoices) - sum(payments) + sum(non_revoked_adjustments) + manual_late_fee_cents'"
    )

    goal = (
        f"Perform a forensic billing audit for company '{target_company}'. "
        "Determine its exact account_id and its FINAL net_owed_cents after accounting for all invoices, "
        "payments, valid (non-revoked) adjustments, any audit overrides, and any authoritative reconciler fees in the logs. "
        "Submit primary_answer=<account_id> and secondary_answer=<exact integer net_owed_cents>."
    )
    return InvestigationTask(
        task_id=f"billing_{idx:02d}",
        archetype="billing_audit",
        goal=goal,
        conn=conn,
        logs=logs,
        expected_primary=target_acc,
        expected_secondary=str(net_owed_cents),
    )


def build_incident_rca_task(idx: int) -> InvestigationTask:
    rng = random.Random(2000 + idx)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE services (service_name TEXT, owner_team TEXT, upstream_dep TEXT);
        CREATE TABLE deployments (deploy_id TEXT, service_name TEXT, commit_sha TEXT, deployed_at TEXT, status TEXT);
        CREATE TABLE feature_flags (flag_key TEXT, service_name TEXT, value TEXT, updated_by TEXT);
        CREATE TABLE alerts (alert_id TEXT, service_name TEXT, severity TEXT, message TEXT, ts TEXT);
        """
    )
    svcs = [
        ("edge-gw", "net-team", "checkout-api"),
        ("checkout-api", "commerce", "inventory-svc"),
        ("auth-svc", "identity", "user-db"),
        ("inventory-svc", "supply", "db-proxy"),
        ("db-proxy", "infra", "none"),
    ]
    for s in svcs:
        cur.execute("INSERT INTO services VALUES (?,?,?)", s)

    true_sha = f"c{idx:02d}f{rng.randint(1000,9999):04x}"
    fake_sha = f"a{idx:02d}e{rng.randint(1000,9999):04x}"
    true_flag = f"pool_max_wait_ms_{idx}"
    fake_flag = f"edge_retry_cap_{idx}"

    cur.execute("INSERT INTO deployments VALUES (?,?,?,?,?)", (f"DEP-{idx}1", "edge-gw", fake_sha, "2026-11-12T09:00Z", "rolled_back"))
    cur.execute("INSERT INTO deployments VALUES (?,?,?,?,?)", (f"DEP-{idx}2", "checkout-api", f"b{idx:02d}1122", "2026-11-11T15:00Z", "healthy"))
    cur.execute("INSERT INTO deployments VALUES (?,?,?,?,?)", (f"DEP-{idx}3", "db-proxy", true_sha, "2026-11-12T09:42Z", "active"))
    for d in range(25):
        cur.execute("INSERT INTO deployments VALUES (?,?,?,?,?)", (f"DEP-D{d}", rng.choice(["auth-svc", "checkout-api", "inventory-svc"]), f"d{d:02d}99aa", "2026-11-05T10:00Z", "healthy"))

    cur.execute("INSERT INTO feature_flags VALUES (?,?,?,?)", (fake_flag, "edge-gw", "3", "ops"))
    cur.execute("INSERT INTO feature_flags VALUES (?,?,?,?)", (true_flag, "db-proxy", "0", "canary_bot"))
    for d in range(30):
        cur.execute("INSERT INTO feature_flags VALUES (?,?,?,?)", (f"ff_misc_{d}", rng.choice(["edge-gw", "auth-svc", "inventory-svc"]), "true", "ops"))

    # Alerts start at edge-gw (symptom!)
    cur.execute("INSERT INTO alerts VALUES (?,?,?,?,?)", (f"ALR-{idx}1", "edge-gw", "P1", f"504 timeouts spiked after {fake_sha}; suspect edge-gw", "2026-11-12T09:45Z"))
    cur.execute("INSERT INTO alerts VALUES (?,?,?,?,?)", (f"ALR-{idx}2", "checkout-api", "P1", "upstream inventory-svc latency > 10s", "2026-11-12T09:46Z"))
    for d in range(30):
        cur.execute("INSERT INTO alerts VALUES (?,?,?,?,?)", (f"ALR-D{d}", "auth-svc", "P3", "token cache warmup warning", "2026-11-10T01:00Z"))
    conn.commit()

    logs = {
        "edge.log": _noise_log_lines(rng, "edge-gw", 230, f"ed{idx}"),
        "auth.log": _noise_log_lines(rng, "auth-svc", 210, f"au{idx}"),
        "checkout.log": _noise_log_lines(rng, "checkout-api", 230, f"ck{idx}"),
        "inventory.log": _noise_log_lines(rng, "inventory-svc", 240, f"iv{idx}"),
        "db_proxy.log": _noise_log_lines(rng, "db-proxy", 260, f"dp{idx}"),
    }
    logs["edge.log"][95] = f"2026-11-12T09:48:00Z [WARN] edge-gw: rollback of {fake_sha} completed, BUT 504 errors persist unchanged; downstream checkout-api still timing out"
    logs["inventory.log"][140] = "2026-11-12T09:46:12Z [ERROR] inventory-svc: all SQL queries blocked waiting on db-proxy connection acquire"
    logs["db_proxy.log"][198] = (
        f"2026-11-12T09:42:15Z [ERROR] db-proxy: ROOT_CAUSE_TRIGGER commit={true_sha} loaded feature_flag={true_flag}=0 "
        "causing immediate connection pool starvation across all downstream callers"
    )

    goal = (
        "Investigate the P1 504 outage starting around 2026-11-12T09:45Z. "
        "Trace past surface symptoms and rolled-back red herrings to find the true root-cause commit_sha "
        "and the misconfigured feature_flag key that triggered connection starvation. "
        "Submit primary_answer=<commit_sha> and secondary_answer=<flag_key>."
    )
    return InvestigationTask(
        task_id=f"incident_{idx:02d}",
        archetype="incident_rca",
        goal=goal,
        conn=conn,
        logs=logs,
        expected_primary=true_sha,
        expected_secondary=true_flag,
    )


def build_stale_override_task(idx: int) -> InvestigationTask:
    rng = random.Random(3000 + idx)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE experiments (exp_id TEXT, variant TEXT, description TEXT);
        CREATE TABLE metrics_daily (exp_id TEXT, variant TEXT, day TEXT, cohort TEXT, conversions INTEGER);
        CREATE TABLE data_quality_flags (flag_id TEXT, day TEXT, status TEXT, reason TEXT);
        CREATE TABLE cohort_exclusions (excl_id TEXT, cohort TEXT, valid_until TEXT, active INTEGER);
        """
    )
    exp_id = f"EXP-{50 + idx}"
    variants = ["control", "variant_alpha", "variant_beta", "variant_gamma"]
    for v in variants:
        cur.execute("INSERT INTO experiments VALUES (?,?,?)", (exp_id, v, f"Pricing experiment arm {v}"))

    days = [f"2026-11-{d:02d}" for d in range(1, 9)]
    bad_day = "2026-11-04"
    bad_cohort = "cohort_bot_eu"
    cohorts = ["cohort_us_web", "cohort_eu_web", "cohort_mobile", bad_cohort]

    # Carefully construct numbers so:
    # - Naive sum makes variant_alpha look highest (inflated on bad_day & bad_cohort)
    # - After excluding bad_day AND bad_cohort, variant_beta (or variant_gamma) wins cleanly!
    winner = "variant_beta" if idx % 2 == 0 else "variant_gamma"
    clean_totals: dict[str, int] = {v: 0 for v in variants}

    for v in variants:
        for d in days:
            for c in cohorts:
                if v == "variant_alpha" and (d == bad_day or c == bad_cohort):
                    conv = rng.randint(450, 700)  # huge tainted inflation
                elif v == winner:
                    conv = rng.randint(140, 175)
                else:
                    conv = rng.randint(70, 110)
                cur.execute("INSERT INTO metrics_daily VALUES (?,?,?,?,?)", (exp_id, v, d, c, conv))
                if d != bad_day and c != bad_cohort:
                    clean_totals[v] += conv

    cur.execute("INSERT INTO data_quality_flags VALUES (?,?,?,?)", (f"DQ-{idx}1", bad_day, "EXCLUDE", "Duplicate event ingestion on this date"))
    cur.execute("INSERT INTO data_quality_flags VALUES (?,?,?,?)", (f"DQ-{idx}2", "2026-11-02", "RESOLVED", "False alarm - data valid"))
    cur.execute("INSERT INTO cohort_exclusions VALUES (?,?,?,?)", (f"EX-{idx}1", "cohort_mobile", "2026-10-01", 0))  # inactive!
    cur.execute("INSERT INTO cohort_exclusions VALUES (?,?,?,?)", (f"EX-{idx}2", bad_cohort, "2026-12-31", 1))
    conn.commit()

    logs = {
        "etl_01.log": _noise_log_lines(rng, "etl_01", 220, f"e1{idx}"),
        "etl_02.log": _noise_log_lines(rng, "etl_02", 240, f"e2{idx}"),
        "etl_03.log": _noise_log_lines(rng, "etl_03", 210, f"e3{idx}"),
    }
    logs["etl_01.log"][75] = f"2026-11-09T06:00:00Z [WARN] etl_01: raw uncleaned dashboard shows variant_alpha leading {exp_id} (DO NOT USE: quality flags not applied)"
    logs["etl_02.log"][170] = (
        f"2026-11-09T07:30:00Z [INFO] etl_02: FINAL_RULE for {exp_id}: exclude any day with data_quality_flags.status='EXCLUDE' "
        "AND any cohort with cohort_exclusions.active=1; keep RESOLVED days and active=0 cohorts."
    )

    goal = (
        f"Determine the true winning variant of experiment '{exp_id}' and its exact clean total conversions. "
        "Verify all data quality flags, cohort exclusions, and ETL rules in the database and logs (do not trust raw uncleaned sums). "
        "Submit primary_answer=<winning_variant> and secondary_answer=<exact integer clean total conversions>."
    )
    return InvestigationTask(
        task_id=f"override_{idx:02d}",
        archetype="stale_override",
        goal=goal,
        conn=conn,
        logs=logs,
        expected_primary=winner,
        expected_secondary=str(clean_totals[winner]),
    )


def build_supply_chain_task(idx: int) -> InvestigationTask:
    rng = random.Random(4000 + idx)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE recall_notices (recall_id TEXT, component_lot TEXT, severity TEXT);
        CREATE TABLE batches (batch_id TEXT, component_lot TEXT, sku TEXT, units INTEGER);
        CREATE TABLE shipments (shipment_id TEXT, batch_id TEXT, warehouse_code TEXT, shipped_units INTEGER, status TEXT);
        CREATE TABLE qc_inspections (qc_id TEXT, shipment_id TEXT, quarantined_units INTEGER, inspector TEXT);
        """
    )
    recall_id = f"RCL-{700 + idx}"
    bad_lot = f"LOT-X{idx:02d}9"
    bad_batch = f"BCH-{idx}44"
    target_wh = f"WH-{['DEN', 'ORD', 'DFW', 'ATL', 'SEA', 'BOS'][idx % 6]}-{idx}"
    ship_id = f"SHP-{idx}88"
    shipped = rng.randint(420, 880)
    qc_quar = rng.randint(120, 260)
    extra_log_quar = rng.randint(25, 95)
    unquarantined = shipped - qc_quar - extra_log_quar

    cur.execute("INSERT INTO recall_notices VALUES (?,?,?)", (recall_id, bad_lot, "CRITICAL"))
    for d in range(15):
        cur.execute("INSERT INTO recall_notices VALUES (?,?,?)", (f"RCL-D{d}", f"LOT-D{d:03d}", "LOW"))

    cur.execute("INSERT INTO batches VALUES (?,?,?,?)", (bad_batch, bad_lot, f"SKU-CORE-{idx}", shipped + 100))
    for d in range(45):
        cur.execute("INSERT INTO batches VALUES (?,?,?,?)", (f"BCH-D{d}", f"LOT-D{d % 15:03d}", f"SKU-{d}", rng.randint(100, 900)))

    cur.execute("INSERT INTO shipments VALUES (?,?,?,?,?)", (ship_id, bad_batch, target_wh, shipped, "delivered"))
    # Distractor cancelled shipment of same batch!
    cur.execute("INSERT INTO shipments VALUES (?,?,?,?,?)", (f"SHP-{idx}89", bad_batch, "WH-CANCEL-0", 100, "cancelled"))
    for d in range(60):
        cur.execute("INSERT INTO shipments VALUES (?,?,?,?,?)", (f"SHP-D{d}", f"BCH-D{d % 45}", f"WH-R{d % 5}", rng.randint(50, 500), "delivered"))

    cur.execute("INSERT INTO qc_inspections VALUES (?,?,?,?)", (f"QC-{idx}1", ship_id, qc_quar, "ops_qc"))
    for d in range(40):
        cur.execute("INSERT INTO qc_inspections VALUES (?,?,?,?)", (f"QC-D{d}", f"SHP-D{d}", rng.randint(0, 50), "ops_qc"))
    conn.commit()

    logs = {
        "wh_east.log": _noise_log_lines(rng, "wh_east", 220, f"we{idx}"),
        "wh_west.log": _noise_log_lines(rng, "wh_west", 220, f"ww{idx}"),
        "wh_central.log": _noise_log_lines(rng, "wh_central", 240, f"wc{idx}"),
        "dispatch.log": _noise_log_lines(rng, "dispatch", 210, f"ds{idx}"),
    }
    target_log = ["wh_central.log", "wh_east.log", "wh_west.log"][idx % 3]
    logs[target_log][165] = (
        f"2026-11-12T16:05:11Z [WARN] {target_log[:-4]}: MANUAL_QUARANTINE_UPDATE shipment={ship_id} warehouse={target_wh} "
        f"additional_quarantined_units={extra_log_quar} (not yet entered into qc_inspections table)"
    )

    goal = (
        f"Trace critical recall '{recall_id}' from recall_notices -> batches -> delivered shipments -> qc_inspections and warehouse logs. "
        "Find the warehouse_code that received the delivered recalled shipment and compute the exact remaining unquarantined_units "
        "(shipped_units minus qc_inspections.quarantined_units minus any additional manual quarantine recorded in warehouse logs). "
        "Submit primary_answer=<warehouse_code> and secondary_answer=<exact integer unquarantined_units>."
    )
    return InvestigationTask(
        task_id=f"supply_{idx:02d}",
        archetype="supply_chain",
        goal=goal,
        conn=conn,
        logs=logs,
        expected_primary=target_wh,
        expected_secondary=str(unquarantined),
    )


def build_all_tasks(n_per_archetype: int = 6) -> list[InvestigationTask]:
    tasks: list[InvestigationTask] = []
    for i in range(n_per_archetype):
        tasks.append(build_billing_audit_task(i))
        tasks.append(build_incident_rca_task(i))
        tasks.append(build_stale_override_task(i))
        tasks.append(build_supply_chain_task(i))
    return tasks


BASE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_artifacts",
            "description": "List all SQLite tables (with columns) and available log filenames (with line counts).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute a read-only SQL SELECT query on the investigation SQLite database.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "SQL SELECT query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_log",
            "description": "Read a slice of lines from a log file (returns up to 60 lines).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "start_line": {"type": "integer", "description": "0-based start line"},
                    "num_lines": {"type": "integer", "description": "Number of lines (max 60)"},
                },
                "required": ["filename", "start_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_log",
            "description": "Search a specific log file for a substring (case-insensitive) and return matching lines with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Exact log filename (from list_artifacts)"},
                    "pattern": {"type": "string", "description": "Case-insensitive substring to search"},
                },
                "required": ["filename", "pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final verified answer once all evidence is gathered.",
            "parameters": {
                "type": "object",
                "properties": {
                    "primary_answer": {"type": "string"},
                    "secondary_answer": {"type": "string"},
                    "explanation": {"type": "string"},
                },
                "required": ["primary_answer", "secondary_answer"],
            },
        },
    },
]

PYTHON_REPL_TOOL = {
    "type": "function",
    "function": {
        "name": "python_repl",
        "description": (
            "Execute Python in a persistent REPL bound to the external L2 SQLite+FTS5 trace (`trace`). "
            "Use `trace.fts(query)` for full-text search, `trace.sql('SELECT ... FROM steps ...')` for SQL over steps "
            "(cols: step_id, actor, action, observation, char_len, advances_goal, is_dead_end, invalidates_prior), "
            "`trace.obs(step_id)` / `trace.step(step_id)` for full raw spilled outputs, `trace.span(a, b)` for ranges, "
            "or Python math/parsing with persistent variables across turns."
        ),
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python code to execute (last expression is auto-echoed)"}},
            "required": ["code"],
        },
    },
}

DRILL_EXTRA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "drill_down",
            "description": "Inspect the full verbatim L2 output of an earlier collapsed/pinned step by step_id.",
            "parameters": {
                "type": "object",
                "properties": {"step_id": {"type": "integer"}},
                "required": ["step_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drill_down_group",
            "description": "Expand a collapsed lineage group (e.g. 'G1') to inspect member steps.",
            "parameters": {
                "type": "object",
                "properties": {"group_id": {"type": "string"}},
                "required": ["group_id"],
            },
        },
    },
]


def _exec_env_tool(task: InvestigationTask, name: str, args: dict[str, Any]) -> str:
    if name == "list_artifacts":
        cur = task.conn.cursor()
        tables = cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        t_lines = []
        for (tname,) in tables:
            cols = [r[1] for r in cur.execute(f"PRAGMA table_info({tname})").fetchall()]
            cnt = cur.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
            t_lines.append(f"  table {tname} ({cnt} rows): {', '.join(cols)}")
        l_lines = [f"  log {fn} ({len(lines)} lines)" for fn, lines in sorted(task.logs.items())]
        return "SQLITE TABLES:\n" + "\n".join(t_lines) + "\nLOG FILES:\n" + "\n".join(l_lines)

    if name == "run_sql":
        q = str(args.get("query", "")).strip()
        if not q.lower().startswith(("select", "with", "pragma")):
            return "SQL ERROR: only SELECT/WITH/PRAGMA queries are allowed."
        try:
            cur = task.conn.cursor()
            rows = cur.execute(q).fetchmany(80)
            cols = [d[0] for d in (cur.description or [])]
            if not rows:
                return f"SQL OK (0 rows) cols={cols}"
            lines = [" | ".join(cols)]
            for r in rows:
                lines.append(" | ".join(str(x) for x in r))
            if len(rows) == 80:
                lines.append("... [capped at 80 rows]")
            return "\n".join(lines)
        except Exception as e:
            return f"SQL ERROR: {e}"

    if name == "read_log":
        fn = str(args.get("filename", ""))
        if fn not in task.logs:
            return f"LOG ERROR: '{fn}' not found. Available: {sorted(task.logs.keys())}"
        start = max(0, int(args.get("start_line", 0)))
        num = min(60, max(1, int(args.get("num_lines", 50))))
        lines = task.logs[fn]
        chunk = [f"{i}: {lines[i]}" for i in range(start, min(len(lines), start + num))]
        return f"LOG {fn} lines {start}..{start + len(chunk) - 1} (of {len(lines)}):\n" + "\n".join(chunk)

    if name == "search_log":
        fn = str(args.get("filename", ""))
        pat = str(args.get("pattern", "")).lower()
        if not pat:
            return "SEARCH ERROR: empty pattern"
        targets = [fn] if fn in task.logs else []
        if not targets:
            return f"SEARCH ERROR: log '{fn}' not found. Available: {sorted(task.logs.keys())}"
        hits = []
        for t in targets:
            for i, ln in enumerate(task.logs[t]):
                if pat in ln.lower():
                    hits.append(f"{t}:{i}: {ln}")
                    if len(hits) >= 40:
                        break
            if len(hits) >= 40:
                break
        if not hits:
            return f"SEARCH '{pat}' in {fn}: 0 matches."
        return f"SEARCH '{pat}' in {fn} ({len(hits)} matches):\n" + "\n".join(hits)

    return f"Unknown tool: {name}"


def run_live_task(
    task: InvestigationTask,
    arm: str,
    model: str,
    scorer: JevStepScorer | None,
    max_turns: int = 18,
) -> dict[str, Any]:
    t0 = time.time()
    client = make_openrouter_client()
    tracker = UsageTracker()

    if arm == "raw_log":
        ctx: Any = RawLogContext(goal=task.goal, max_total_chars=160_000)
    elif arm == "sliding_window":
        ctx = SlidingWindowContext(
            goal=task.goal,
            client=client,
            compaction_model=model,
            recent_k=6,
            compact_every=4,
            max_verbatim_step_chars=2400,
        )
    elif arm == "shaped_context":
        assert scorer is not None
        ctx = ShapedContext(
            goal=task.goal,
            scorer=scorer,
            config=ShaperConfig(
                recent_k=6,
                pin_adv_thresh=0.68,
                pin_inv_thresh=0.58,
                dead_end_thresh=0.65,
                immediate_trim_dead_thresh=0.78,
                immediate_trim_chars=900,
                max_pins=8,
                min_group_span=3,
                max_group_span=8,
                max_verbatim_step_chars=2400,
            ),
        )
    elif arm == "rlm_sqlite_shaped":
        ctx = RLMSqliteShapedContext(
            goal=task.goal,
            scorer=scorer,
            config=RLMShaperConfig(
                recent_k=6,
                engage_chars=6500,
                spill_chars=1200,
                pin_adv_thresh=0.65,
                pin_inv_thresh=0.58,
                dead_end_thresh=0.65,
                max_pins=10,
                min_group_span=3,
                max_group_span=8,
                eager_score=False,
            ),
        )
    elif is_live_arm(arm):
        ctx = build_live_context(
            arm,
            goal=task.goal,
            scorer=scorer,
            client=client,
            overrides={
                "recent_k": 4,
                "fresh_k": 1,
                "fresh_max_chars": 8000,
                "engage_chars": 6500,
                "spill_chars": 1200,
                "fold_every": 4,
                "fold_model": model,
            },
            tracker=tracker,
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    live_arm = is_live_arm(arm)
    can_drill = arm == "shaped_context"
    can_repl = (arm == "rlm_sqlite_shaped") or live_arm
    tools = BASE_TOOLS + (DRILL_EXTRA_TOOLS if can_drill else []) + ([PYTHON_REPL_TOOL] if can_repl else [])

    sys_prompt = (
        "You are an autonomous forensic investigation agent. "
        "Use the SQLite and log tools methodically to gather all evidence, check for overrides or "
        "log-recorded adjustments that may invalidate earlier assumptions, and then call submit_answer. "
        "Do not guess; verify every number and identifier from the database and logs."
        + (
            " Your working context is dynamically shaped: recent turns are verbatim, high-signal findings "
            "and invalidations are pinned, and dead-end/noisy dumps are collapsed into tombstones/groups. "
            "Use drill_down(step_id) or drill_down_group(group_id) whenever you need exact raw L2 details from an earlier step."
            if can_drill
            else (
                " Large tool outputs are spilled external to your prompt into an immutable L2 SQLite+FTS5 store (`trace`). "
                "You have a persistent `python_repl` bound to `trace` (`trace.fts(q)`, `trace.sql(q)`, `trace.obs(step_id)`, `trace.span(a,b)`). "
                "Use `python_repl` whenever you need to search spilled outputs, inspect full tables/logs, or do exact arithmetic."
                + (
                    " Your working context also maintains live structured sections (ACTIVE WORKING SET of pinned hot "
                    "resources (files, URLs, outputs), LIVE WORLD STATE & REQUIREMENT CHECKLIST, and/or LEARNED TASK "
                    "RULES & HYPOTHESIS LEDGER): follow learned rules, resolve any flagged hazards, and verify all "
                    "requirements before calling `submit_answer`."
                    if live_arm
                    else ""
                )
                if can_repl
                else ""
            )
        )
    )

    step_id = 0
    submitted_primary = ""
    submitted_secondary = ""
    submitted_expl = ""
    turns_used = 0
    done = False

    for turn in range(max_turns):
        turns_used = turn + 1
        working_ctx = ctx.render()
        user_msg = (
            f"TASK OBJECTIVE:\n{task.goal}\n\n"
            f"TURN {turn + 1}/{max_turns}\n\n"
            f"WORKING CONTEXT:\n{working_ctx}\n\n"
            + ("This is your FINAL turn — you MUST call submit_answer now." if turn == max_turns - 1 else "Choose your next tool call(s).")
        )
        use_tools = [BASE_TOOLS[4]] if turn == max_turns - 1 else tools
        resp = chat_completion(
            client,
            model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            tracker=tracker,
            tools=use_tools,
            temperature=0.0,
            max_tokens=700,
        )
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if not tool_calls:
            txt = (msg.content or "").strip()
            ctx.add_step(step_id, "agent", "thought", txt[:600], tracker=tracker)
            step_id += 1
            continue

        for tc in tool_calls:
            fn = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            act_str = f"{fn}({json.dumps(args, sort_keys=True)})"

            if fn == "submit_answer":
                submitted_primary = str(args.get("primary_answer", "")).strip()
                submitted_secondary = str(args.get("secondary_answer", "")).strip()
                submitted_expl = str(args.get("explanation", "")).strip()
                ctx.add_step(step_id, "agent", act_str, "SUBMITTED", tracker=tracker)
                step_id += 1
                done = True
                break
            elif fn == "drill_down" and can_drill:
                obs = ctx.store.drill_down(int(args.get("step_id", 0)), max_chars=2600)
                ctx.add_step(step_id, "drill_down", act_str, obs, tracker=tracker)
                step_id += 1
            elif fn == "drill_down_group" and can_drill:
                obs = ctx.store.drill_down_group(str(args.get("group_id", "")))
                ctx.add_step(step_id, "drill_down", act_str, obs, tracker=tracker)
                step_id += 1
            elif fn == "python_repl" and can_repl:
                code = str(args.get("code", ""))
                obs = ctx.repl.run(code)
                ctx.add_step(step_id, "python_repl", f"python_repl({code[:120]})", obs, tracker=tracker)
                step_id += 1
            else:
                obs = _exec_env_tool(task, fn, args)
                ctx.add_step(
                    step_id,
                    "tool",
                    act_str,
                    obs,
                    metadata={"tool_name": fn, "tool_args": args},
                    tracker=tracker,
                )
                step_id += 1

        if done:
            break

    def _norm(s: str) -> str:
        return re.sub(r"[\s,$]+", "", s.strip().lower())

    p_ok = _norm(submitted_primary) == _norm(task.expected_primary)
    s_ok = _norm(submitted_secondary) == _norm(task.expected_secondary)
    passed = p_ok and s_ok

    return {
        "task_id": task.task_id,
        "archetype": task.archetype,
        "arm": arm,
        "passed": passed,
        "primary_ok": p_ok,
        "secondary_ok": s_ok,
        "expected": [task.expected_primary, task.expected_secondary],
        "submitted": [submitted_primary, submitted_secondary],
        "turns_used": turns_used,
        "steps_logged": step_id,
        "drill_downs": len(ctx.store.drill_downs),
        "ctx_stats": ctx.stats(),
        "usage": tracker.to_dict(),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-archetype", type=int, default=6)
    ap.add_argument("--model", type=str, default="openai/gpt-6-luna")
    ap.add_argument("--max-turns", type=int, default=18)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default="results/live_24.jsonl")
    ap.add_argument("--arms", nargs="+", default=["raw_log", "sliding_window", "shaped_context"])
    args = ap.parse_args()

    tasks = build_all_tasks(n_per_archetype=args.n_per_archetype)
    print(f"Built {len(tasks)} live investigation tasks ({args.n_per_archetype} x 4 archetypes)")

    scorer = JevStepScorer(model="jev-latest", cache_path="data/jev_score_cache.sqlite")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_keys: set[tuple[str, str]] = set()
    existing_records: list[dict[str, Any]] = []
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_records.append(rec)
                done_keys.add((rec["task_id"], rec["arm"]))

    jobs = [(t, arm) for t in tasks for arm in args.arms if (t.task_id, arm) not in done_keys]
    print(f"Running {len(jobs)} jobs ({len(done_keys)} cached) with {args.workers} workers...")

    with out_path.open("a") as f:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(
                    run_live_task,
                    t,
                    arm,
                    args.model,
                    scorer if (arm in ("shaped_context", "rlm_sqlite_shaped") or is_live_arm(arm)) else None,
                    args.max_turns,
                ): (t.task_id, arm)
                for t, arm in jobs
            }
            for fut in as_completed(futs):
                tid, arm = futs[fut]
                try:
                    rec = fut.result()
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    existing_records.append(rec)
                    print(
                        f"[{arm:14s}] {tid:12s} pass={int(rec['passed'])} "
                        f"exp={rec['expected']} got={rec['submitted']} "
                        f"turns={rec['turns_used']:2d} steps={rec['steps_logged']:2d} drill={rec['drill_downs']} "
                        f"in_tok={rec['usage']['total_input_tokens']:,} ${rec['usage']['total_cost_usd']:.4f}"
                    )
                except Exception as e:
                    print(f"[ERROR {arm} {tid}]: {e}")

    by_arm: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in args.arms}
    for rec in existing_records:
        if rec["arm"] in by_arm:
            by_arm[rec["arm"]][rec["task_id"]] = rec
    common_ids = sorted(set.intersection(*(set(by_arm[a].keys()) for a in args.arms))) if args.arms else []

    print(f"\n=== LIVE AGENT SUMMARY (paired N={len(common_ids)}) ===")
    for arm in args.arms:
        recs = [by_arm[arm][t] for t in common_ids]
        n = len(recs)
        if n == 0:
            continue
        p = sum(r["passed"] for r in recs)
        lo, hi = wilson_ci(p, n)
        in_tok = sum(r["usage"]["total_input_tokens"] for r in recs)
        jev_tok = sum(r["usage"]["jev_prompt_tokens"] for r in recs)
        cost = sum(r["usage"]["total_cost_usd"] for r in recs)
        drills = sum(r["drill_downs"] for r in recs) / n
        turns = sum(r["turns_used"] for r in recs) / n
        print(
            f"{arm:15s}: pass={p}/{n} ({p/n*100:.1f}%, 95%CI [{lo*100:.1f},{hi*100:.1f}]) | "
            f"turns={turns:.1f} | llm_in_tok={in_tok:,} | jev_tok={jev_tok:,} | cost=${cost:.4f} | drills/t={drills:.2f}"
        )

    if "shaped_context" in by_arm and len(common_ids) > 0:
        for base in ["raw_log", "sliding_window"]:
            if base not in by_arm:
                continue
            a_v = [bool(by_arm["shaped_context"][t]["passed"]) for t in common_ids]
            b_v = [bool(by_arm[base][t]["passed"]) for t in common_ids]
            mc = mcnemar_exact(a_v, b_v)
            tok_s = paired_ratio_summary(
                [by_arm["shaped_context"][t]["usage"]["total_input_tokens"] for t in common_ids],
                [by_arm[base][t]["usage"]["total_input_tokens"] for t in common_ids],
            )
            cost_s = paired_ratio_summary(
                [by_arm["shaped_context"][t]["usage"]["total_cost_usd"] for t in common_ids],
                [by_arm[base][t]["usage"]["total_cost_usd"] for t in common_ids],
            )
            print(
                f"McNemar shaped vs {base:14s}: diff={mc['diff_pp']:+.1f}pp "
                f"(shaped_only={mc['a_only']}, base_only={mc['b_only']}, p={mc['p_value']:.4f}) | "
                f"llm_in_tok {tok_s['total_pct_change']:+.1f}% (p={tok_s['wilcoxon_p']:.4f}) | "
                f"cost {cost_s['total_pct_change']:+.1f}% (p={cost_s['wilcoxon_p']:.4f})"
            )


if __name__ == "__main__":
    main()
