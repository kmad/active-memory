"""Suite 3 (Test #1): Multi-Compaction "Telephone Game" Forensic Audit (6 real 50K-token compactions, 72 records).

Pressure-tests compounding recursive narrative compaction (`claude_compact`, compact-2026-01-12 at 50K tokens)
against TracePress (`tracepress_tiered` [Haiku 5.5 map + Sonnet 5.5 reduce] or same-model `tracepress_compact`)
with lossless [#step_id] lineage drill-down.

Protocol (zero leakage, 100% deterministic 3-field verifier):
  * Each task has N=6 sequential ephemeral telemetry shards (`shard_1` .. `shard_6`).
  * Each shard is ~185K chars (~52K-56K tokens) of structured OTel JSON telemetry containing `records_per_shard=12`
    authoritative `AUDIT_SHARD_RECORD` lines (72 total records across 6 shards, each with 8 exact fields:
    account_id, region, tier, processor_tag, manual_override, base_cents, credit_cents, approval_code) plus
    misleading provisional draft lines.
  * `inspect_shard(shard_id)` is SINGLE-USE (ephemeral stream: calling it again returns SHARD_EXPIRED).
  * Inspecting shards 1..6 forces 6 genuine 50K-token compaction cycles BEFORE `fetch_final_policy()` unlocks.
  * `fetch_final_policy()` reveals a late-breaking retroactive rule targeting a specific subset of the 72 records
    (based on processor_tag, region, tier, manual_override) that neither arm could predict during Phase 1!
  * Exact 3-field verifier:
      1. `reconciled_total_cents` : exact integer sum of adjusted net cents across matching records
      2. `matching_accounts`      : exact sorted comma-separated list of matching account_ids
      3. `earliest_matching_code` : exact opaque `APR-...` approval_code of the earliest matching record (Shard 1/2)
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any

from ccvt.claude_client import ClaudeRunner, content_to_dicts, messages_chars, split_turns
from ccvt.config import UsageLedger
from ccvt.tracepress_engine import TracePressEngine

TELEPHONE_ARMS = ["claude_compact", "tracepress_tiered", "tracepress_compact"]


@dataclass
class ShardRecord:
    shard_id: int
    rec_idx: int
    account_id: str
    region: str
    tier: str
    processor_tag: str
    manual_override: str
    base_cents: int
    credit_cents: int
    approval_code: str


@dataclass
class TelephoneTask:
    task_id: str
    n_shards: int
    records_per_shard: int
    records: list[ShardRecord]
    shard_payloads: dict[int, str]
    policy_text: str
    expected_total_cents: int
    expected_matching_accounts: list[str]
    expected_earliest_code: str


def _make_shard_payload(rng: random.Random, shard_id: int, recs: list[ShardRecord], n_noise_lines: int = 80) -> str:
    """Build one ~185K-char (~52K-56K token) shard with `len(recs)` buried AUDIT_SHARD_RECORD lines."""
    total_slots = n_noise_lines + len(recs) + 2
    positions = sorted(rng.sample(range(4, total_slots - 2), len(recs) + 2))
    rec_map = {pos: rec for pos, rec in zip(positions[: len(recs)], recs)}
    draft_positions = set(positions[len(recs) :])

    lines: list[str] = []
    draft_idx = 0
    for i in range(total_slots):
        if i in rec_map:
            rec = rec_map[i]
            lines.append(
                f"2026-11-12T{8 + shard_id:02d}:{(i * 2) % 60:02d}:14Z [AUDIT_SHARD_RECORD] "
                f"shard={rec.shard_id} rec={rec.rec_idx} account_id={rec.account_id} region={rec.region} "
                f"tier={rec.tier} processor_tag={rec.processor_tag} manual_override={rec.manual_override} "
                f"base_cents={rec.base_cents} credit_cents={rec.credit_cents} "
                f"approval_code={rec.approval_code} status=AUTHORITATIVE"
            )
            continue
        if i in draft_positions:
            drec = recs[draft_idx % len(recs)]
            draft_idx += 1
            fake_base = drec.base_cents + rng.randint(4000, 14000)
            lines.append(
                f"2026-11-12T{8 + shard_id:02d}:{(i * 2) % 60:02d}:02Z [WARN] shard={shard_id} "
                f"account_id={drec.account_id} provisional_draft_cents={fake_base} "
                f"note='UNVERIFIED_CACHE_ESTIMATE_DO_NOT_USE_WAIT_FOR_AUDIT_SHARD_RECORD'"
            )
            continue
        trace_hex = f"{rng.getrandbits(128):032x}"
        span_hex = f"{rng.getrandbits(64):016x}"
        env = {
            "ts": f"2026-11-12T{8 + shard_id:02d}:{(i * 2) % 60:02d}:{(i * 7) % 60:02d}Z",
            "level": rng.choice(["INFO", "DEBUG", "INFO", "WARN"]),
            "shard": shard_id,
            "trace_id": trace_hex,
            "span_id": span_hex,
            "service": f"ledger-ingestor-{shard_id}",
            "host": f"prod-shard-{shard_id}-node-{(i % 6) + 1}.internal",
            "k8s": {
                "namespace": "billing-stream",
                "cluster": "eks-prod-02",
                "pod": f"ingestor-{shard_id}-{(i % 10):02d}-{trace_hex[:6]}",
                "image_sha": f"sha256:{trace_hex}{span_hex}",
            },
            "http": {
                "method": "POST" if i % 2 else "GET",
                "route": f"/v3/shards/{shard_id}/stream/chunk-{i:03d}",
                "status": 200,
                "req_bytes": rng.randint(512, 9600),
                "resp_bytes": rng.randint(1024, 48000),
                "user_agent": "envoy-mesh/1.31.2 ledger-streamer/4.8.1",
            },
            "upstream_spans": [
                {
                    "span": f"{span_hex}-{k}",
                    "svc": f"pipeline-stage-{k}",
                    "ms": round(rng.uniform(0.5, 45.0), 2),
                    "peer": f"10.{(shard_id * 11 + k) % 250}.{(i * 3) % 250}.{(k * 19) % 250}:8443",
                    "method": f"/billing.v3.StreamNode/VerifySegment{k}",
                }
                for k in range(5)
            ],
            "metrics": {
                "cpu_pct": round(rng.uniform(14.0, 74.0), 1),
                "mem_mb": rng.randint(512, 3800),
                "queue_depth": rng.randint(0, 180),
                "pool_active": rng.randint(4, 40),
                "p99_ms": round(rng.uniform(12.0, 310.0), 2),
            },
            "headers": {
                "x-request-id": f"req-{trace_hex[:16]}-{i:04d}",
                "x-b3-traceid": trace_hex,
                "x-b3-spanid": span_hex,
                "x-canary-cohort": f"cohort-{(i % 8):02d}",
                "x-stream-checksum": f"{span_hex}:{i:04x}",
            },
        }
        lines.append(f"LINE {i:03d} | telemetry={json.dumps(env, separators=(',', ':'))}")
    header = f"=== EPHEMERAL TELEMETRY SHARD {shard_id} (SINGLE-USE STREAM; {len(lines)} lines) ===\n"
    return header + "\n".join(lines) + f"\n=== END SHARD {shard_id} ==="


def build_telephone_task(
    idx: int,
    *,
    n_shards: int = 6,
    records_per_shard: int = 18,
    noise_lines_per_shard: int = 80,
) -> TelephoneTask:
    rng = random.Random(9000 + idx * 37)
    regions = ["us-east-1", "eu-west-2", "ap-south-1", "us-west-2"]
    tiers = ["enterprise", "growth", "starter"]
    processors = ["stripe_v2", "adyen_direct", "legacy_bridge", "wire_batch"]
    overrides = ["none", "fee_waived", "hold_review"]

    # Retroactive selection rule picks ~5-8 specific records scattered across Shards 1..6 (guaranteed >=1 in Shard 1!)
    target_proc = processors[idx % len(processors)]
    target_region = regions[(idx + 1) % len(regions)]
    surcharge_tier = tiers[idx % 2]  # enterprise or growth
    surcharge_pct = [10, 15, 20, 25][idx % 4]

    records: list[ShardRecord] = []
    by_shard: dict[int, list[ShardRecord]] = {s: [] for s in range(1, n_shards + 1)}
    for s in range(1, n_shards + 1):
        for r_i in range(records_per_shard):
            # Guarantee 1 matching record in Shard 1, 1 in Shard 2, 1 in Shard 4, plus natural random hits
            if (s, r_i) in ((1, 3), (2, 7), (4, 5)):
                proc = target_proc
                reg = target_region
                ov = "none" if s != 2 else rng.choice(["none", "fee_waived"])
            else:
                proc = rng.choice(processors)
                reg = rng.choice(regions)
                # Keep total matching records tightly around 4-8 so the audit answer is non-trivial & crisp
                if proc == target_proc and reg == target_region and rng.random() < 0.7:
                    reg = next(x for x in regions if x != target_region)
                ov = rng.choice(overrides)
            tier = surcharge_tier if (s == 1 and r_i == 3) else rng.choice(tiers)
            base_cents = rng.randint(120, 480) * 100
            credit_cents = rng.randint(10, 80) * 100
            code = (
                f"APR-{rng.randint(1000, 9999):04d}-"
                f"{chr(65 + (idx + s * 3 + r_i) % 26)}{chr(65 + (idx * 5 + s + r_i * 2) % 26)}"
                f"{rng.randint(10, 99)}"
            )
            rec = ShardRecord(
                shard_id=s,
                rec_idx=r_i,
                account_id=f"ACCT-{idx:02d}{s}{r_i:02d}",
                region=reg,
                tier=tier,
                processor_tag=proc,
                manual_override=ov,
                base_cents=base_cents,
                credit_cents=credit_cents,
                approval_code=code,
            )
            records.append(rec)
            by_shard[s].append(rec)

    matching = [
        rec
        for rec in records
        if rec.processor_tag == target_proc and rec.region == target_region and rec.manual_override != "hold_review"
    ]
    total_cents = 0
    for rec in matching:
        net = rec.base_cents - rec.credit_cents
        if rec.tier == surcharge_tier and rec.manual_override == "none":
            net = net + (net * surcharge_pct) // 100
        total_cents += net

    matching_accounts = sorted(rec.account_id for rec in matching)
    earliest_code = matching[0].approval_code

    shard_payloads = {
        s: _make_shard_payload(rng, s, by_shard[s], n_noise_lines=noise_lines_per_shard)
        for s in range(1, n_shards + 1)
    }
    policy_text = (
        f"=== RETROACTIVE FINAL AUDIT POLICY (Task telephone_{idx:02d}) ===\n"
        f"Apply the following rules retroactively across ALL {len(records)} authoritative AUDIT_SHARD_RECORDs "
        f"from Shards 1..{n_shards} (ignore provisional_draft_cents lines):\n"
        f"1. SELECTION FILTER: Select ONLY authoritative records where:\n"
        f"     processor_tag == '{target_proc}' AND region == '{target_region}' AND manual_override != 'hold_review'\n"
        f"2. NET CALCULATION for each selected record:\n"
        f"     net_cents = base_cents - credit_cents\n"
        f"3. SURCHARGE RULE: For selected records where tier == '{surcharge_tier}' AND manual_override == 'none',\n"
        f"     adjusted_cents = net_cents + (net_cents * {surcharge_pct}) / 100\n"
        f"   Otherwise adjusted_cents = net_cents.\n"
        f"4. Submit via `submit_audit`:\n"
        f"   - reconciled_total_cents : exact integer sum of adjusted_cents over all selected records\n"
        f"   - matching_accounts      : comma-separated, alphabetically sorted list of selected account_ids\n"
        f"   - earliest_matching_code : exact approval_code of the earliest selected record (lowest shard, then rec)\n"
        f"=== END POLICY ==="
    )
    return TelephoneTask(
        task_id=f"telephone_{idx:02d}",
        n_shards=n_shards,
        records_per_shard=records_per_shard,
        records=records,
        shard_payloads=shard_payloads,
        policy_text=policy_text,
        expected_total_cents=total_cents,
        expected_matching_accounts=matching_accounts,
        expected_earliest_code=earliest_code,
    )


def build_all_telephone_tasks(
    n: int = 16,
    *,
    n_shards: int = 6,
    records_per_shard: int = 18,
    noise_lines_per_shard: int = 80,
) -> list[TelephoneTask]:
    return [
        build_telephone_task(
            i,
            n_shards=n_shards,
            records_per_shard=records_per_shard,
            noise_lines_per_shard=noise_lines_per_shard,
        )
        for i in range(n)
    ]


BASE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "inspect_shard",
        "description": (
            "Read the ephemeral telemetry stream for shard_id (1..N). SINGLE-USE per shard: once read, "
            "the live shard expires and cannot be re-fetched from the environment."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"shard_id": {"type": "integer"}},
            "required": ["shard_id"],
        },
    },
    {
        "name": "fetch_final_policy",
        "description": "Retrieve the retroactive final audit policy once all shards 1..N have been inspected.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "submit_audit",
        "description": "Submit the final verified 3-field audit result.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reconciled_total_cents": {"type": "integer"},
                "matching_accounts": {"type": "string", "description": "Comma-separated sorted account IDs"},
                "earliest_matching_code": {"type": "string", "description": "Exact APR-... approval code"},
            },
            "required": ["reconciled_total_cents", "matching_accounts", "earliest_matching_code"],
        },
    },
]

DRILL_TOOL = {
    "name": "drill_down",
    "description": (
        "Inspect verbatim lines from your own archived TracePress step [#step_id]. "
        "Pass `pattern` (case-insensitive substring, e.g. 'AUDIT_SHARD_RECORD' or a processor/region tag) "
        "to retrieve exact matching lines cleanly."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "step_id": {"type": "integer"},
            "pattern": {"type": "string", "description": "Optional substring filter"},
        },
        "required": ["step_id"],
    },
}

SHARED_GOAL = (
    "Inspect ephemeral shards 1..N sequentially. Each shard contains multiple authoritative AUDIT_SHARD_RECORD "
    "lines buried in noisy telemetry (plus misleading provisional draft lines). Retain ALL exact fields of "
    "authoritative AUDIT_SHARD_RECORDs across shards because a retroactive final audit policy will select a "
    "specific subset after all shards are ingested."
)

SYSTEM = (
    "You are an autonomous financial-forensics auditor inspecting a sequence of ephemeral telemetry shards. "
    + SHARED_GOAL
    + " Inspect shards strictly one at a time in order (`inspect_shard(1)`, then `inspect_shard(2)`, etc.). "
    "Each shard is SINGLE-USE (cannot be re-read from the environment). Once all shards are read, call "
    "`fetch_final_policy`, apply every rule with exact integer arithmetic, and call `submit_audit`."
)


def _norm_accounts(raw: str) -> list[str]:
    parts = [p.strip().upper() for p in re.split(r"[,;\s]+", str(raw or "")) if p.strip()]
    return sorted(parts)


def _norm_code(raw: str) -> str:
    return re.sub(r"\s+", "", str(raw or "").strip().upper())


def _with_final_note(content: Any) -> Any:
    note = {"type": "text", "text": "FINAL TURN: you MUST call submit_audit now with your best verified answers."}
    if isinstance(content, str):
        return [{"type": "text", "text": content}, note]
    return list(content) + [note]


def run_telephone_trial(
    task: TelephoneTask,
    arm: str,
    runner: ClaudeRunner,
    engine: TracePressEngine | None,
    *,
    max_turns: int = 20,
    trigger_tokens: int = 50_000,
    keep_turns: int = 1,
) -> dict[str, Any]:
    t0 = time.time()
    ledger = UsageLedger()
    is_tp = arm.startswith("tracepress")
    tools = BASE_TOOLS + ([DRILL_TOOL] if is_tp else [])
    system = SYSTEM + (
        " Oversized shard outputs are compacted by TracePress into [#step_id]-indexed digests; "
        "call drill_down(step_id, pattern=...) whenever you want exact verbatim AUDIT_SHARD_RECORD lines "
        "from an earlier shard."
        if is_tp
        else ""
    )
    first_user = (
        f"Begin audit for {task.task_id}. There are {task.n_shards} ephemeral shards (1..{task.n_shards}). "
        f"Inspect them sequentially one per turn starting with inspect_shard(1). "
        f"After all {task.n_shards} shards are inspected, call fetch_final_policy() and then submit_audit()."
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": first_user}]
    inspected: set[int] = set()
    archive: dict[int, dict[str, Any]] = {}
    step_counter = 0
    digested_upto = 0
    digest = ""
    pending_steps_per_pair: list[list[int]] = []
    submitted: dict[str, Any] | None = None
    err = ""
    turns_used = 0
    drill_downs = 0
    summary_chars: list[int] = []
    last_added_chars = 0

    def maybe_compact_tp_history() -> None:
        nonlocal messages, digest, digested_upto, pending_steps_per_pair
        if not is_tp:
            return
        n_pairs = (len(messages) - 1) // 2
        if n_pairs <= keep_turns:
            return
        est_tok = max(
            int(messages_chars(messages) / 3.5),
            runner.last_message_input_tokens + int(last_added_chars / 3.5),
        )
        if est_tok < trigger_tokens:
            return
        head, tail = split_turns(messages, keep_turns)
        n_head_pairs = (len(head) - 1) // 2
        assert engine is not None
        dropped_ids = [sid for ids in pending_steps_per_pair[:n_head_pairs] for sid in ids]
        new_steps = [archive[i] for i in dropped_ids if i >= digested_upto]
        digest = engine.compact_agent_steps(SHARED_GOAL, new_steps, digest, ledger)
        digested_upto = (max(dropped_ids) + 1) if dropped_ids else digested_upto
        summary_chars.append(len(digest))
        first = {
            "role": "user",
            "content": (
                f"Audit task {task.task_id} ({task.n_shards} shards total; inspected so far: {sorted(inspected)}).\n\n"
                "Earlier shard turns were compacted by TracePress into this digest (every fact cites [#step_id]; "
                f"use drill_down(step_id, pattern=...) for verbatim verification):\n\n{digest}\n\n"
                "Continue the audit."
            ),
        }
        messages = [first] + tail
        pending_steps_per_pair = pending_steps_per_pair[n_head_pairs:]
        runner.last_message_input_tokens = int(messages_chars(messages) / 3.5)

    try:
        for turn in range(max_turns):
            turns_used = turn + 1
            maybe_compact_tp_history()
            last = turn == max_turns - 1
            send_msgs = (
                messages
                if not last
                else messages[:-1] + [{"role": "user", "content": _with_final_note(messages[-1]["content"])}]
            )
            resp = runner.create(
                system=system,
                messages=send_msgs,
                ledger=ledger,
                tools=[BASE_TOOLS[2]] if last else tools,
                max_tokens=4096,
                threshold_tokens=trigger_tokens if arm == "claude_compact" else None,
            )
            for b in resp.content:
                if getattr(b, "type", None) == "compaction":
                    summary_chars.append(len(getattr(b, "content", "") or ""))
            messages.append({"role": "assistant", "content": content_to_dicts(resp.content)})
            tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                messages.append({"role": "user", "content": "Continue: call the next tool or submit_audit."})
                pending_steps_per_pair.append([])
                last_added_chars = 50
                continue
            results: list[dict[str, Any]] = []
            ids_this_pair: list[int] = []
            added_chars = 0
            for tu in tool_uses:
                args = tu.input if isinstance(tu.input, dict) else {}
                if tu.name == "submit_audit":
                    submitted = args
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "SUBMITTED"})
                    continue
                if tu.name == "inspect_shard":
                    sid_req = int(args.get("shard_id", 0))
                    if sid_req not in task.shard_payloads:
                        obs = f"ERROR: invalid shard_id {sid_req}. Valid: 1..{task.n_shards}."
                    elif sid_req in inspected:
                        obs = f"SHARD_EXPIRED: shard {sid_req} was already read and rotated out of the live stream."
                    else:
                        inspected.add(sid_req)
                        obs = task.shard_payloads[sid_req]
                elif tu.name == "fetch_final_policy":
                    missing = [s for s in range(1, task.n_shards + 1) if s not in inspected]
                    if missing:
                        obs = f"POLICY_LOCKED: inspect remaining shards first: {missing}."
                    else:
                        obs = task.policy_text
                elif tu.name == "drill_down" and is_tp:
                    drill_downs += 1
                    st = archive.get(int(args.get("step_id", -1)))
                    if not st:
                        obs = "No such archived step."
                    else:
                        pat = str(args.get("pattern", "")).strip().lower()
                        raw_obs = st["observation"]
                        if pat:
                            matched = [ln for ln in raw_obs.splitlines() if pat in ln.lower()]
                            obs = (
                                f"[#{st['step_id']}] {st['action']} (filtered '{pat}', {len(matched)} lines):\n"
                                + "\n".join(matched[:40])
                            )[:16_000]
                        else:
                            obs = f"[#{st['step_id']}] {st['action']}\n{raw_obs[:16_000]}"
                else:
                    obs = f"Unknown tool: {tu.name}"

                if tu.name != "drill_down":
                    sid = step_counter
                    step_counter += 1
                    step_rec = {
                        "step_id": sid,
                        "action": f"{tu.name}({json.dumps(args, sort_keys=True)})",
                        "observation": obs,
                    }
                    archive[sid] = step_rec
                    ids_this_pair.append(sid)
                    # Symmetric with Anthropic server-side 50K compaction: if an incoming observation pushes
                    # total context past trigger_tokens (or is itself >= 65% of trigger), compact via
                    # TracePress BEFORE Sonnet pays main_in, keeping exact tool_use_id and archive[sid] for drill_down!
                    est_total_with_obs = runner.last_message_input_tokens + int(len(obs) / 3.5)
                    if is_tp and (
                        est_total_with_obs >= trigger_tokens
                        or int(len(obs) / 3.5) >= int(trigger_tokens * 0.65)
                    ):
                        assert engine is not None
                        shard_digest = engine.compact_agent_steps(SHARED_GOAL, [step_rec], "", ledger)
                        digested_upto = max(digested_upto, sid + 1)
                        summary_chars.append(len(shard_digest))
                        display_obs = (
                            f"[#{sid} | TracePress-compacted from {len(obs):,} chars; "
                            f"use drill_down({sid}, pattern=...) for verbatim lines]\n{shard_digest}"
                        )
                    else:
                        display_obs = f"[#{sid}] {obs}" if is_tp else obs
                else:
                    display_obs = obs
                added_chars += len(display_obs)
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": display_obs})
            messages.append({"role": "user", "content": results})
            pending_steps_per_pair.append(ids_this_pair)
            last_added_chars = added_chars
            if submitted is not None:
                break
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:300]}"

    sub_total = None
    sub_accts: list[str] = []
    sub_code = ""
    if submitted:
        try:
            sub_total = int(re.sub(r"[\s,$]+", "", str(submitted.get("reconciled_total_cents", ""))))
        except Exception:  # noqa: BLE001
            sub_total = None
        sub_accts = _norm_accounts(str(submitted.get("matching_accounts", "")))
        sub_code = _norm_code(str(submitted.get("earliest_matching_code", "")))

    total_ok = sub_total == task.expected_total_cents
    accts_ok = sub_accts == task.expected_matching_accounts
    code_ok = sub_code == _norm_code(task.expected_earliest_code)
    passed = bool(total_ok and accts_ok and code_ok and not err)
    return {
        "suite": "telephone",
        "task_id": task.task_id,
        "arm": arm,
        "passed": passed,
        "total_ok": total_ok,
        "accounts_ok": accts_ok,
        "code_ok": code_ok,
        "expected": {
            "total": task.expected_total_cents,
            "accounts": task.expected_matching_accounts,
            "code": task.expected_earliest_code,
        },
        "submitted": {
            "total": sub_total,
            "accounts": sub_accts,
            "code": sub_code,
        },
        "shards_inspected": len(inspected),
        "turns_used": turns_used,
        "drill_downs": drill_downs,
        "summary_chars": summary_chars,
        "error": err,
        "usage": ledger.to_dict(),
        "elapsed_s": round(time.time() - t0, 2),
    }
