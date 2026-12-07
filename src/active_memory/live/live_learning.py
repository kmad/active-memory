"""Recommendation B (v2): Calibrated, Domain-Agnostic Failure-to-Rule Distillation, Hypothesis Ledger, and Loop Guard."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

from active_memory.live.adapters import url_endpoint_group
from active_memory.live.protocol import MemoryModule, ResourceRef, StepEvent
from active_memory.llm import UsageTracker, chat_completion
from active_memory.store import TraceStep, TraceStore

_VALID_HYP_STATUSES = frozenset({"ACTIVE", "CONFIRMED", "REFUTED"})


@dataclass
class LearnedRule:
    rule_id: str
    text: str
    step_id: int
    trigger: str


@dataclass
class Hypothesis:
    hyp_id: str
    statement: str
    status: str = "ACTIVE"  # ACTIVE | CONFIRMED | REFUTED
    evidence: str = ""


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    """Safely extract a JSON object from an LLM response (handles markdown code fences)."""
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(s[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _normalize_command_tokens(cmd: str) -> set[str]:
    """Normalize a shell command or structured tool call to structural tokens for Jaccard loop detection."""
    if not cmd:
        return set()
    cleaned = re.sub(r"""(['"]).*?\1""", " STR ", cmd.lower())
    cleaned = re.sub(r"\b\d+\b", " NUM ", cleaned)
    tokens = re.findall(r"[a-z_./-]{2,}", cleaned)
    return set(tokens)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _first_error_line(obs: str) -> str:
    """Extract the most informative error/failure line from any command or tool observation."""
    if not obs:
        return ""
    lines = [ln.strip() for ln in obs.splitlines() if ln.strip()]
    for ln in lines:
        low = ln.lower()
        if any(
            k in low
            for k in (
                "error:",
                "sql error",
                "log error",
                "search error",
                "exec error",
                "exception",
                "traceback",
                "failed",
                "assertionerror",
                "syntaxerror",
                "modulenotfounderror",
                "not found",
                "denied",
                "dpkg",
                "cannot ",
                "fatal:",
                "http/",
                "403 forbidden",
                "404 not found",
                "429 ",
                "rate limit",
                "500 ",
                "502 ",
                "503 ",
                "timeout",
            )
        ):
            return ln[:150]
    for ln in lines:
        if not ln.startswith(("exit_code=", "STDOUT:", "STDERR:")):
            return ln[:150]
    return lines[0][:150] if lines else ""


def _rule_fingerprint(text: str) -> str:
    """Normalize a rule string (ignoring [#step_id] citations) for deduplication."""
    no_ref = re.sub(r"\[#\d+\]", "", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", no_ref).strip()


def _event_read_resources(event: StepEvent) -> list[ResourceRef]:
    """Return non-py_open read resources for ``event``."""
    return [
        r
        for r in event.resources
        if r.op == "read" and not (r.kind == "file" and r.slice_key == "py_open")
    ]


def _event_write_targets(event: StepEvent) -> set[tuple[str, str]]:
    """Return ``(kind, uri)`` pairs mutated by ``event``."""
    targets = {(r.kind, r.uri) for r in event.resources if r.op == "write"}
    for p in event.edited_files:
        targets.add(("file", p))
    return targets


class FailureToRuleModule(MemoryModule):
    """Event-driven intra-episode failure-to-rule distillation, hypothesis ledger,
    and calibrated domain-agnostic loop/thrash guard.
    """

    name = "failure_learning"

    def __init__(
        self,
        client: OpenAI | None = None,
        model: str = "openai/gpt-6-luna",
        max_rules: int = 5,
        max_hypotheses: int = 6,
        enable_loop_guard: bool = True,
        max_distill_calls: int = 8,
        min_steps_between_alerts: int = 3,
        require_identical_slice: bool = False,
    ) -> None:
        self.client = client
        self.model = model
        self.max_rules = max(1, int(max_rules))
        self.max_hypotheses = max(1, int(max_hypotheses))
        self.enable_loop_guard = bool(enable_loop_guard)
        self.max_distill_calls = max(0, int(max_distill_calls))
        self.min_steps_between_alerts = max(1, int(min_steps_between_alerts))
        self.require_identical_slice = bool(require_identical_slice)

        self.goal: str = ""
        self.rules: list[LearnedRule] = []
        self.hypotheses: list[Hypothesis] = []
        self.loop_alert: str | None = None
        self._rule_seq: int = 0
        self._hyp_seq: int = 0
        self._recent_events: list[StepEvent] = []
        self._consecutive_errors: int = 0
        self._steps_seen: int = 0
        self._last_alert_step_num: int = -999
        self.distill_calls: int = 0
        self.loop_alerts_triggered: int = 0

    def on_init(self, goal: str, tracker: UsageTracker | None = None) -> None:
        self.goal = goal

    def add_rule(self, text: str, step_id: int, trigger: str) -> LearnedRule | None:
        cleaned = re.sub(r"\s+", " ", (text or "")).strip()[:200]
        if not cleaned:
            return None
        if f"[#{step_id}]" not in cleaned:
            cleaned = f"{cleaned} [#{step_id}]"
        fp = _rule_fingerprint(cleaned)
        for existing in self.rules:
            if _rule_fingerprint(existing.text) == fp:
                return None
        self._rule_seq += 1
        rule = LearnedRule(
            rule_id=f"L{self._rule_seq}",
            text=cleaned,
            step_id=step_id,
            trigger=trigger,
        )
        self.rules.append(rule)
        if len(self.rules) > self.max_rules:
            self.rules = self.rules[-self.max_rules :]
        return rule

    def upsert_hypothesis(
        self,
        statement: str,
        status: str = "ACTIVE",
        evidence: str = "",
        hyp_id: str | None = None,
    ) -> Hypothesis | None:
        st_norm = (status or "ACTIVE").strip().upper()
        if st_norm not in _VALID_HYP_STATUSES:
            st_norm = "ACTIVE"
        stmt = re.sub(r"\s+", " ", (statement or "")).strip()[:180]
        ev = (evidence or "").strip()[:40]

        if hyp_id:
            for h in self.hypotheses:
                if h.hyp_id == hyp_id:
                    h.status = st_norm
                    if stmt:
                        h.statement = stmt
                    if ev:
                        h.evidence = ev
                    return h

        if not stmt:
            return None

        fp = _rule_fingerprint(stmt)
        for h in self.hypotheses:
            if _rule_fingerprint(h.statement) == fp:
                h.status = st_norm
                if ev:
                    h.evidence = ev
                return h

        self._hyp_seq += 1
        hyp = Hypothesis(
            hyp_id=f"H{self._hyp_seq}",
            statement=stmt,
            status=st_norm,
            evidence=ev,
        )
        self.hypotheses.append(hyp)
        if len(self.hypotheses) > self.max_hypotheses:
            # Prefer evicting oldest REFUTED/CONFIRMED before ACTIVE if possible
            removable = [i for i, h in enumerate(self.hypotheses) if h.status != "ACTIVE"]
            if removable:
                self.hypotheses.pop(removable[0])
            else:
                self.hypotheses.pop(0)
        return hyp

    def _detect_loop(self, event: StepEvent) -> str | None:
        """Evaluate calibrated domain-agnostic loop/thrash conditions with alert cooldown."""
        if not self.enable_loop_guard:
            return None
        if (self._steps_seen - self._last_alert_step_num) < self.min_steps_between_alerts:
            return None

        window8 = self._recent_events[-8:]
        read_resources = _event_read_resources(event)

        # 1. Resource re-read / re-fetch thrash:
        #    Identical (kind, uri, slice_key) read >= 3 times in last 8 steps with 0 intervening writes
        #    (never fights WorkingSetModule over distinct slices when require_identical_slice=True).
        if read_resources and event.event_kind == "read":
            for res in read_resources:
                reads_since_write = 0
                for ev in reversed(window8):
                    if (res.kind, res.uri) in _event_write_targets(ev):
                        break
                    if ev.event_kind != "read":
                        continue
                    ev_reads = _event_read_resources(ev)
                    if self.require_identical_slice or res.kind != "file":
                        matched = any(
                            r.kind == res.kind and r.uri == res.uri and r.slice_key == res.slice_key
                            for r in ev_reads
                        )
                    else:
                        matched = any(r.kind == res.kind and r.uri == res.uri for r in ev_reads)
                    if matched:
                        reads_since_write += 1
                if reads_since_write >= 3:
                    if res.kind == "file":
                        return (
                            f"File re-read thrash: '{res.uri}' ({res.slice_key}) read {reads_since_write} times "
                            f"in the last {len(window8)} steps with zero edits. Stop re-reading; apply an edit, "
                            f"run a targeted test, or inspect prior output via trace.obs(...)."
                        )
                    return (
                        f"Resource re-read thrash: '{res.kind}:{res.uri}' ({res.slice_key}) accessed "
                        f"{reads_since_write} times in the last {len(window8)} steps without updates. "
                        f"Synthesize findings or inspect prior output via trace.obs(...)."
                    )

        # 2. Repeated URL/endpoint polling: >= 4 queries to the same URL host/repo family in last 8 steps
        #    without an intervening write or passing verification step.
        url_reads = [r for r in read_resources if r.kind == "url"]
        if url_reads:
            for res in url_reads:
                group = url_endpoint_group(res.uri)
                if not group:
                    continue
                queries_since_progress = 0
                for ev in reversed(window8):
                    if ev.event_kind == "write" or (ev.event_kind == "verify" and not ev.is_error):
                        break
                    ev_urls = [r for r in _event_read_resources(ev) if r.kind == "url"]
                    if any(url_endpoint_group(r.uri) == group for r in ev_urls):
                        queries_since_progress += 1
                if queries_since_progress >= 4:
                    return (
                        f"Repeated endpoint polling: '{group}' queried {queries_since_progress} times "
                        f"in the last {len(window8)} steps without new writes or verified progress. "
                        f"Use already-fetched data (trace.obs(...)) or pivot to a different endpoint/strategy."
                    )

        # 3. Command / action repetition loop: normalized Jaccard >= 0.70 with a failing step in last 4 steps
        cur_tokens = _normalize_command_tokens(event.action)
        prior_window = self._recent_events[-5:-1]
        if cur_tokens:
            for prev in reversed(prior_window):
                if not prev.is_error:
                    continue
                sim = _jaccard(cur_tokens, _normalize_command_tokens(prev.action))
                if sim >= 0.70:
                    return (
                        f"Command repetition loop: step #{event.step_id} repeats failing step "
                        f"#{prev.step_id} (Jaccard={sim:.2f}). Diagnose the root cause and pivot "
                        f"to a materially different action."
                    )

        # 4. Consecutive dead-ends: >= 3 consecutive error steps
        if self._consecutive_errors >= 3:
            return (
                f"Consecutive dead-end streak: {self._consecutive_errors} consecutive error steps "
                f"(latest #{event.step_id}). Stop retrying blindly; inspect learned rules/hazards "
                f"and change strategy."
            )

        return None

    def _refute_matching_hypotheses(self, event: StepEvent, ev_ref: str) -> None:
        """Deterministically refute active hypotheses contradicted by invalidation or resource failure."""
        invalidated = bool(event.score is not None and event.score.invalidates_prior >= 0.58)
        obs_low = (event.observation or "").lower()
        contradiction_cue = any(
            k in obs_low for k in ("actually", "overridden", "refuted", "wrong assumption", "revoked", "stale")
        )
        if invalidated or contradiction_cue:
            for h in reversed(self.hypotheses):
                if h.status == "ACTIVE":
                    h.status = "REFUTED"
                    h.evidence = ev_ref
                    return

        # Also refute an active hypothesis if a step targeting the same resource fails
        if event.is_error and event.resources:
            res_tokens: set[str] = set()
            for r in event.resources:
                uri_low = r.uri.lower()
                if len(uri_low) >= 3:
                    res_tokens.add(uri_low)
                base = Path(uri_low).name if "/" in uri_low else uri_low
                if len(base) >= 3:
                    res_tokens.add(base)
            for h in reversed(self.hypotheses):
                if h.status != "ACTIVE":
                    continue
                h_low = h.statement.lower()
                if any(tok in h_low for tok in res_tokens):
                    h.status = "REFUTED"
                    h.evidence = ev_ref
                    break

    def _distill_deterministic(self, event: StepEvent, trigger: str) -> None:
        """Fast deterministic rule + hypothesis extraction for offline tests or LLM fallback."""
        sid = event.step_id
        ev_ref = f"[#{sid}]"
        real_hazards = [
            h for h in event.hazards if not h.lower().startswith("prior assumption invalidated")
        ]

        # 1. Derive crisp enforceable rule
        if real_hazards:
            first_h = real_hazards[0]
            low_h = first_h.lower()
            if "dpkg was interrupted" in low_h or "e: dpkg" in low_h:
                rule_txt = f"dpkg is interrupted; run 'dpkg --configure -a' before apt or done {ev_ref}"
            elif "modulenotfounderror" in low_h:
                rule_txt = f"Missing Python module ({first_h[:90]}); install dependency or check venv {ev_ref}"
            elif "permission denied" in low_h:
                rule_txt = f"Permission denied ({first_h[:90]}); fix permissions or path before retrying {ev_ref}"
            elif "command not found" in low_h:
                rule_txt = f"Missing CLI binary ({first_h[:90]}); install package or check PATH {ev_ref}"
            elif "sql error" in low_h:
                rule_txt = f"SQL query error ({first_h[:95]}); check schema/columns before retrying {ev_ref}"
            elif "log error" in low_h or "search error" in low_h:
                rule_txt = f"Log access error ({first_h[:95]}); verify available log names first {ev_ref}"
            elif "429" in low_h or "rate limit" in low_h:
                rule_txt = f"HTTP rate limit hit ({first_h[:90]}); reduce API calls or use cached/alternative source {ev_ref}"
            elif "403" in low_h or "404" in low_h:
                rule_txt = f"HTTP client error ({first_h[:95]}); verify endpoint URL/auth before retrying {ev_ref}"
            else:
                rule_txt = f"Environment/runtime hazard detected: {first_h[:130]} {ev_ref}"
            self.add_rule(rule_txt, sid, trigger)
        elif trigger == "loop_guard" and self.loop_alert:
            self.add_rule(f"Avoid loop: {self.loop_alert[:140]} {ev_ref}", sid, trigger)
        elif event.exit_code is not None and event.exit_code != 0:
            err_ln = _first_error_line(event.observation) or (event.action or "")[:100]
            self.add_rule(
                f"Action failed (exit={event.exit_code}): {err_ln[:130]} {ev_ref}",
                sid,
                trigger,
            )
        elif event.score is not None and event.score.invalidates_prior >= 0.58:
            excerpt = _first_error_line(event.observation) or (event.observation or event.action)[:130]
            self.add_rule(f"Prior assumption invalidated: {excerpt[:130]} {ev_ref}", sid, trigger)
        elif event.is_error:
            err_ln = _first_error_line(event.observation) or (event.action or "")[:100]
            self.add_rule(f"Tool/action error: {err_ln[:130]} {ev_ref}", sid, trigger)

        # 2. Refute contradicted active hypotheses BEFORE adding any new hypothesis
        self._refute_matching_hypotheses(event, ev_ref)

        # 3. Add new active hypothesis for concrete errors/hazards
        if real_hazards:
            self.upsert_hypothesis(
                statement=f"Resolve hazard: {real_hazards[0][:120]}",
                status="ACTIVE",
                evidence=ev_ref,
            )
        elif (event.exit_code is not None and event.exit_code != 0) or event.is_error:
            err_ln = _first_error_line(event.observation)
            if err_ln:
                self.upsert_hypothesis(
                    statement=f"Root cause of failure: {err_ln[:120]}",
                    status="ACTIVE",
                    evidence=ev_ref,
                )

    def _distill_llm(
        self,
        event: StepEvent,
        steps: list[TraceStep],
        trigger: str,
        tracker: UsageTracker | None = None,
    ) -> bool:
        """Use cheap model to distill 1 enforceable rule + hypothesis updates as JSON."""
        if self.client is None or self.distill_calls >= self.max_distill_calls:
            return False

        prior_ctx = "(none)"
        if len(steps) >= 2:
            prev = steps[-2]
            prior_ctx = f"[#{prev.step_id} {prev.actor}] ACT: {(prev.action or '')[:140]} | OBS: {(prev.observation or '')[:260]}"

        rules_txt = "\n".join(f"- [{r.rule_id}] {r.text}" for r in self.rules) or "(none)"
        hyps_txt = "\n".join(f"- [{h.hyp_id}] [{h.status}] {h.statement} {h.evidence}" for h in self.hypotheses) or "(none)"

        prompt = (
            "You are a live intra-episode learning module for an autonomous agent.\n"
            "Given a failure, invalidation, or loop event, distill:\n"
            "1. `new_rule`: ONE crisp, enforceable rule/invariant the agent MUST follow from now on, "
            f"citing [#{event.step_id}] (or null if redundant).\n"
            "2. `hypothesis_updates`: list of 0-2 objects updating existing hypotheses by id "
            "(ACTIVE/CONFIRMED/REFUTED) or adding a new hypothesis.\n"
            "If the triggering error, dead-end, or invalidation contradicts any ACTIVE hypothesis in "
            "CURRENT HYPOTHESES, you MUST mark that hypothesis status='REFUTED' with evidence '[#id]'.\n"
            "Return ONLY valid JSON: "
            '{"new_rule": "... [#id]", "hypothesis_updates": [{"id": "H1", "status": "REFUTED", "statement": "...", "evidence": "[#id]"}]}\n\n'
            f"TRIGGER: {trigger}\n"
            f"CURRENT RULES:\n{rules_txt}\n\n"
            f"CURRENT HYPOTHESES:\n{hyps_txt}\n\n"
            f"PRIOR STEP:\n{prior_ctx}\n\n"
            f"TRIGGERING STEP [#{event.step_id} | kind={event.event_kind} | exit={event.exit_code} | hazards={event.hazards[:3]}]:\n"
            f"ACTION: {(event.action or '')[:300]}\n"
            f"OBSERVATION: {(event.observation or '')[:900]}"
        )
        try:
            resp = chat_completion(
                self.client,
                self.model,
                messages=[{"role": "user", "content": prompt}],
                tracker=tracker,
                temperature=0.0,
                max_tokens=260,
                is_compaction=True,
            )
            self.distill_calls += 1
            parsed = _extract_json_obj(resp.choices[0].message.content or "")
            if not parsed:
                return False

            new_rule = parsed.get("new_rule")
            if isinstance(new_rule, str) and new_rule.strip():
                self.add_rule(new_rule, event.step_id, trigger)

            updates = parsed.get("hypothesis_updates")
            if isinstance(updates, list):
                for upd in updates[:3]:
                    if not isinstance(upd, dict):
                        continue
                    self.upsert_hypothesis(
                        statement=str(upd.get("statement", "") or ""),
                        status=str(upd.get("status", "ACTIVE") or "ACTIVE"),
                        evidence=str(upd.get("evidence", f"[#{event.step_id}]") or f"[#{event.step_id}]"),
                        hyp_id=str(upd.get("id", "") or "").strip() or None,
                    )
            return True
        except Exception:
            return False

    def on_step(
        self,
        event: StepEvent,
        store: TraceStore,
        steps: list[TraceStep],
        tracker: UsageTracker | None = None,
    ) -> None:
        self._steps_seen += 1
        self._recent_events.append(event)
        if len(self._recent_events) > 12:
            self._recent_events = self._recent_events[-12:]

        if event.is_error:
            self._consecutive_errors += 1
        else:
            self._consecutive_errors = 0

        # Evaluate loop guard fresh on every step so alerts auto-clear once pattern breaks (or on cooldown)
        alert = self._detect_loop(event)
        self.loop_alert = alert
        loop_triggered = alert is not None
        if loop_triggered:
            self._last_alert_step_num = self._steps_seen
            self.loop_alerts_triggered += 1

        # Trigger distillation ONLY on genuine errors/hazards, high-confidence Jev invalidation (>=0.62), or real loop alerts
        jev_triggered = bool(
            event.score is not None
            and event.score.invalidates_prior >= 0.62
        )
        trigger: str | None = None
        if event.is_error:
            trigger = "error_or_hazard"
        elif jev_triggered:
            trigger = "jev_signal"
        elif loop_triggered:
            trigger = "loop_guard"

        if trigger is not None:
            used_llm = self._distill_llm(event, steps, trigger, tracker=tracker)
            if not used_llm:
                self._distill_deterministic(event, trigger)
        elif event.event_kind == "verify" and (event.exit_code is None or event.exit_code == 0) and not event.is_error:
            # Clean verification confirms active root-cause hypotheses
            for h in self.hypotheses:
                if h.status == "ACTIVE":
                    h.status = "CONFIRMED"
                    h.evidence = f"[#{event.step_id}]"

    def render_sections(
        self,
        steps: list[TraceStep],
        store: TraceStore,
    ) -> list[tuple[int, str]]:
        sections: list[tuple[int, str]] = []

        if self.loop_alert:
            banner = (
                "=== LIVE LEARNING ALERT: LOOP / THRASH DETECTED ===\n"
                f"- [!] {self.loop_alert}"
            )
            sections.append((0, banner))

        if self.rules or self.hypotheses:
            lines = ["=== LEARNED TASK RULES & HYPOTHESIS LEDGER (live intra-episode memory) ==="]
            if self.rules:
                lines.append("Learned rules (follow strictly):")
                for r in self.rules:
                    lines.append(f"  - [{r.rule_id}] {r.text}")
            if self.hypotheses:
                lines.append("Hypothesis ledger:")
                for h in self.hypotheses:
                    ev = f" {h.evidence}" if h.evidence else ""
                    lines.append(f"  - [{h.hyp_id}] [{h.status}] {h.statement}{ev}")
            sections.append((15, "\n".join(lines)))

        return sections

    def stats(self) -> dict[str, Any]:
        return {
            "rules_count": len(self.rules),
            "hypotheses_count": len(self.hypotheses),
            "active_hypotheses": sum(1 for h in self.hypotheses if h.status == "ACTIVE"),
            "refuted_hypotheses": sum(1 for h in self.hypotheses if h.status == "REFUTED"),
            "confirmed_hypotheses": sum(1 for h in self.hypotheses if h.status == "CONFIRMED"),
            "distill_calls": self.distill_calls,
            "loop_alerts_triggered": self.loop_alerts_triggered,
            "loop_alert_active": self.loop_alert is not None,
        }
