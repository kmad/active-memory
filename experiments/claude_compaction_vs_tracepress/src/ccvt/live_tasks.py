"""Deterministic SQLite + noisy-service-log investigation tasks (4 archetypes).

Vendored (verbatim logic) from active_memory.eval_live so this experiment has an isolated environment.
Source: src/active_memory/eval_live.py (build_* task generators and _exec_env_tool).
"""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass, field
import json
from typing import Any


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
    verbose_logs: bool = False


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


def _enrich_verbose_logs(task: InvestigationTask) -> InvestigationTask:
    """Attach realistic ~1.5KB structured OTel/JSON telemetry envelopes to background log lines.

    Runs strictly *after* task construction so SQLite state, needle lines, and ground truth remain
    bit-for-bit identical to the base generator while multi-turn log inspection naturally exceeds 50K tokens.
    """
    rng = random.Random(f"verbose:{task.task_id}")
    needle_markers = (
        "AUDIT_FINAL",
        "provisional_unadjusted_gap",
        "ROOT_CAUSE_TRIGGER",
        "504 errors persist",
        "all SQL queries blocked",
        "FINAL_RULE",
        "DO NOT USE: quality flags",
        "MANUAL_QUARANTINE_UPDATE",
    )
    domain_tags = {
        "billing_audit": ["audit_sync", "invoice_batch", "reconciler_sweep", "ledger_check", "account_rollup"],
        "incident_rca": ["edge_504_probe", "upstream_timeout", "pool_metrics", "deploy_watch", "canary_check"],
        "stale_override": ["etl_quality_scan", "cohort_rollup", "experiment_sync", "dedup_window", "metric_ingest"],
        "supply_chain": ["warehouse_scan", "lot_inventory", "quarantine_sync", "shipment_audit", "dispatch_check"],
    }[task.archetype]

    enriched: dict[str, list[str]] = {}
    for fn, lines in task.logs.items():
        new_lines = []
        for idx, ln in enumerate(lines):
            if any(m in ln for m in needle_markers):
                new_lines.append(ln)
                continue
            tag = domain_tags[idx % len(domain_tags)]
            trace_hex = f"{rng.getrandbits(128):032x}"
            span_hex = f"{rng.getrandbits(64):016x}"
            env = {
                "trace_id": trace_hex,
                "span_id": span_hex,
                "component": fn.replace(".log", ""),
                "event_class": tag,
                "host": f"prod-us-east-{(idx % 6) + 1}.internal.svc",
                "pod": f"{fn.replace('.log', '')}-v4-{(idx % 12):02d}-{trace_hex[:6]}",
                "k8s": {
                    "namespace": "core-prod",
                    "cluster": "eks-prod-01",
                    "node_pool": "m7g-2xlarge",
                    "container_sha": f"sha256:{trace_hex}{span_hex}",
                },
                "http": {
                    "method": "POST" if idx % 3 else "GET",
                    "route": f"/internal/v2/{tag}/shard-{idx % 16}",
                    "status": 503 if "503" in ln else 200,
                    "req_bytes": rng.randint(256, 8192),
                    "resp_bytes": rng.randint(512, 32768),
                    "user_agent": "internal-mesh-envoy/1.31.2 grpc-go/1.67.0",
                },
                "db_pool": {
                    "active": rng.randint(4, 48),
                    "idle": rng.randint(2, 24),
                    "wait_ms_p50": round(rng.uniform(0.4, 8.5), 2),
                    "wait_ms_p95": round(rng.uniform(9.0, 95.0), 2),
                    "wait_ms_p99": round(rng.uniform(40.0, 420.0), 2),
                    "replica": f"pg-ro-{(idx % 4) + 1}",
                },
                "metrics": {
                    "cpu_pct": round(rng.uniform(12.0, 78.0), 1),
                    "mem_mb": rng.randint(512, 3900),
                    "gc_pause_ms": round(rng.uniform(0.2, 14.0), 2),
                    "queue_backlog": rng.randint(0, 240),
                    "retry_budget_remaining": round(rng.uniform(0.72, 1.0), 3),
                },
                "annotations": [
                    f"routine_telemetry_window=2026-11-12T{(idx % 24):02d}:00Z",
                    f"pipeline_stage={tag}",
                    f"checksum={span_hex}:ok",
                    "audit_status=nominal_background_event",
                ],
                "upstream_spans": [
                    {
                        "span": f"{span_hex}-{k}",
                        "service": f"mesh-hop-{k}-{tag}",
                        "duration_ms": round(rng.uniform(0.5, 42.0), 2),
                        "status": "OK",
                        "peer": f"10.{(idx + k) % 250}.{(idx * 3) % 250}.{(k * 17) % 250}:8443",
                        "grpc_method": f"/internal.telemetry.v2.MeshService/DispatchShard{k}",
                    }
                    for k in range(5)
                ],
                "headers": {
                    "x-request-id": f"req-{trace_hex[:16]}-{idx:04d}",
                    "x-b3-traceid": trace_hex,
                    "x-b3-spanid": span_hex,
                    "x-envoy-upstream-service-time": str(rng.randint(2, 180)),
                    "x-forwarded-proto": "https",
                    "x-cluster-region": "us-east-1",
                    "x-canary-cohort": f"cohort-{(idx % 8):02d}",
                },
                "runtime": {
                    "goroutines": rng.randint(120, 1400),
                    "heap_alloc_mb": rng.randint(180, 2400),
                    "open_fds": rng.randint(64, 980),
                    "build_git_sha": f"{trace_hex[:12]}",
                    "config_epoch": f"2026-11-12.{(idx % 9) + 1}",
                },
            }
            new_lines.append(f"{ln} | telemetry={json.dumps(env, separators=(',', ':'))}")
        enriched[fn] = new_lines
    task.logs = enriched
    task.verbose_logs = True
    return task


def build_all_tasks(n_per_archetype: int = 6, *, verbose_logs: bool = False) -> list[InvestigationTask]:
    tasks: list[InvestigationTask] = []
    for i in range(n_per_archetype):
        tasks.append(build_billing_audit_task(i))
        tasks.append(build_incident_rca_task(i))
        tasks.append(build_stale_override_task(i))
        tasks.append(build_supply_chain_task(i))
    if verbose_logs:
        tasks = [_enrich_verbose_logs(t) for t in tasks]
    return tasks


def exec_env_tool(task: InvestigationTask, name: str, args: dict[str, Any]) -> str:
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
        max_n = 80 if task.verbose_logs else 60
        num = min(max_n, max(1, int(args.get("num_lines", 50))))
        lines = task.logs[fn]
        chunk = [f"{i}: {lines[i]}" for i in range(start, min(len(lines), start + num))]
        out = f"LOG {fn} lines {start}..{start + len(chunk) - 1} (of {len(lines)}):\n" + "\n".join(chunk)
        return out[:110_000] if task.verbose_logs and len(out) > 110_000 else out

    if name == "search_log":
        fn = str(args.get("filename", ""))
        pat = str(args.get("pattern", "")).lower()
        if not pat:
            return "SEARCH ERROR: empty pattern"
        targets = [fn] if fn in task.logs else []
        if not targets:
            return f"SEARCH ERROR: log '{fn}' not found. Available: {sorted(task.logs.keys())}"
        hits = []
        seen: set[int] = set()
        ctx_radius = 6 if task.verbose_logs else 0
        max_matches = 40
        n_matches = 0
        for t in targets:
            log_lines = task.logs[t]
            for i, ln in enumerate(log_lines):
                if pat in ln.lower():
                    n_matches += 1
                    for j in range(max(0, i - ctx_radius), min(len(log_lines), i + ctx_radius + 1)):
                        if j not in seen:
                            seen.add(j)
                            marker = ">>>" if j == i else "   "
                            hits.append(f"{marker} {t}:{j}: {log_lines[j]}")
                    if n_matches >= max_matches:
                        break
        if not hits:
            return f"SEARCH '{pat}' in {fn}: 0 matches."
        out = f"SEARCH '{pat}' in {fn} ({n_matches} matches):\n" + "\n".join(hits)
        return out[:110_000] if task.verbose_logs and len(out) > 110_000 else out

    return f"Unknown tool: {name}"
