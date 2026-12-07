"""Recommendation A: Domain-Agnostic Working-Set & Mutable World-State Memory modules."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from active_memory.live.adapters import (
    CompositeStepAdapter,
    _HARD_TOOL_ERROR_RE,
    canonical_hazard_key,
)
from active_memory.live.parser import _strip_obs_wrapper, extract_structural_outline
from active_memory.live.protocol import MemoryModule, ResourceRef, StepAdapter, StepEvent
from active_memory.llm import UsageTracker, chat_completion
from active_memory.store import TraceStep, TraceStore


@dataclass
class _WorkingSetEntry:
    kind: str
    uri: str
    slice_key: str
    step_id: int
    char_len: int

    @property
    def path(self) -> str:
        """Backward-compatible alias for ``uri``."""
        return self.uri


class WorkingSetModule(MemoryModule):
    """Domain-agnostic LRU working-set manager preventing fresh_k=1 resource thrashing,
    superseding stale reads across all resource kinds, and emitting compressed outlines
    for evicted reads.
    """

    name = "working_set"

    def __init__(
        self,
        max_files: int = 3,
        max_file_chars: int = 12000,
        max_total_chars: int = 24000,
        enable_supersede: bool = True,
        enable_outlines: bool = True,
        max_entries: int | None = None,
        adapter: StepAdapter | None = None,
    ) -> None:
        effective_max = max_entries if max_entries is not None else max_files
        self.max_files = max(1, int(effective_max))
        self.max_entries = self.max_files
        self.max_file_chars = max(500, int(max_file_chars))
        self.max_total_chars = max(self.max_file_chars, int(max_total_chars))
        self.enable_supersede = bool(enable_supersede)
        self.enable_outlines = bool(enable_outlines)
        self.adapter: StepAdapter = adapter or CompositeStepAdapter()

        # LRU map: (kind, uri, slice_key) -> _WorkingSetEntry (most recently used at end)
        self._lru: OrderedDict[tuple[str, str, str], _WorkingSetEntry] = OrderedDict()
        # Full history of latest step_id per (kind, uri, slice_key), even if evicted from LRU
        self._latest_by_key: dict[tuple[str, str, str], int] = {}
        # All read keys recorded per step_id
        self._step_read_keys: dict[int, list[tuple[str, str, str]]] = {}
        # Steps eligible for compressed outline upon eviction: step_id -> primary ResourceRef
        self._resource_read_steps: dict[int, ResourceRef] = {}
        # Superseded key tracker: (step_id, key) -> (new_step_id, reason)
        self._superseded_keys: dict[tuple[int, tuple[str, str, str]], tuple[int, str]] = {}
        # Mutated resources: (kind, uri) -> last_write_step_id
        self.mutated_resources: dict[tuple[str, str], int] = {}
        # Backward-compatible edited files map: path -> last_edit_step_id
        self.edited_files: dict[str, int] = {}
        self._outlines_rendered: int = 0

    def _compute_dense_budgets(self) -> dict[int, int]:
        """Allocate dense char budgets across active LRU entries (MRU first) within max_total_chars."""
        budgets: dict[int, int] = {}
        remaining = self.max_total_chars
        for entry in reversed(self._lru.values()):
            if entry.step_id in budgets:
                continue
            if remaining <= 0:
                break
            alloc = min(self.max_file_chars, remaining)
            budgets[entry.step_id] = alloc
            used = min(max(entry.char_len, 1), alloc)
            remaining -= used
        return budgets

    def on_step(
        self,
        event: StepEvent,
        store: TraceStore,
        steps: list[TraceStep],
        tracker: UsageTracker | None = None,
    ) -> None:
        resources = list(event.resources)

        write_resources = [r for r in resources if r.op == "write"]
        read_resources = [
            r for r in resources
            if r.op == "read" and not (r.kind == "file" and r.slice_key == "py_open")
        ]

        # 1. Process writes first: any write supersedes ALL prior reads of the same (kind, uri)
        for res in write_resources:
            self.mutated_resources[(res.kind, res.uri)] = event.step_id
            if res.kind == "file":
                self.edited_files[res.uri] = event.step_id
            reason = "edited" if res.kind == "file" else "updated"

            for key in list(self._lru.keys()):
                if key[0] == res.kind and key[1] == res.uri:
                    del self._lru[key]
            for prev_sid, keys in self._step_read_keys.items():
                if prev_sid == event.step_id:
                    continue
                for k in keys:
                    if k[0] == res.kind and k[1] == res.uri:
                        self._superseded_keys[(prev_sid, k)] = (event.step_id, reason)

        # 2. Process reads (only if observation succeeded without exit error or hard tool error)
        obs = event.observation or ""
        hard_tool_err = bool(_HARD_TOOL_ERROR_RE.search(obs))
        succeeded = (event.exit_code is None or event.exit_code == 0) and not hard_tool_err
        if not read_resources or not succeeded:
            return

        # Skip pinning non-file reads that produced an empty stdout body (e.g., `curl ... > out.json`)
        obs_body = _strip_obs_wrapper(obs).strip()
        effective_reads: list[ResourceRef] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for res in read_resources:
            if res.kind != "file" and not obs_body:
                continue
            key = (res.kind, res.uri, res.slice_key)
            if key not in seen_keys:
                seen_keys.add(key)
                effective_reads.append(res)

        if not effective_reads:
            return

        obs_len = len(obs)
        read_keys = [(r.kind, r.uri, r.slice_key) for r in effective_reads]
        self._step_read_keys[event.step_id] = read_keys

        if event.event_kind in ("read", "inspect") or (effective_reads and not write_resources):
            self._resource_read_steps[event.step_id] = effective_reads[0]

        for res in effective_reads:
            key = (res.kind, res.uri, res.slice_key)
            prev_sid = self._latest_by_key.get(key)
            if prev_sid is not None and prev_sid != event.step_id:
                self._superseded_keys[(prev_sid, key)] = (event.step_id, "re-read")

            self._latest_by_key[key] = event.step_id
            if key in self._lru:
                self._lru.move_to_end(key)
            self._lru[key] = _WorkingSetEntry(
                kind=res.kind,
                uri=res.uri,
                slice_key=res.slice_key,
                step_id=event.step_id,
                char_len=obs_len,
            )
            while len(self._lru) > self.max_files:
                self._lru.popitem(last=False)

    def should_keep_dense(self, step: TraceStep, idx: int, total: int) -> int | None:
        if self.is_superseded(step) is not None:
            return None
        budgets = self._compute_dense_budgets()
        return budgets.get(step.step_id)

    def is_superseded(self, step: TraceStep) -> str | None:
        if not self.enable_supersede:
            return None
        keys = self._step_read_keys.get(step.step_id)
        if not keys:
            return None
        # Mark step superseded only when every read key in that step has been superseded
        reasons: list[tuple[int, tuple[str, str, str], str]] = []
        for k in keys:
            info = self._superseded_keys.get((step.step_id, k))
            if info is None:
                return None
            reasons.append((info[0], k, info[1]))
        latest_sid, (kind, uri, _), reason = max(reasons, key=lambda x: x[0])
        label = uri if kind == "file" else f"{kind}:{uri}"
        return f"[SUPERSEDED by step #{latest_sid}: {label} was {reason}]"

    def format_decayed(self, step: TraceStep) -> str | None:
        if not self.enable_outlines:
            return None
        res = self._resource_read_steps.get(step.step_id)
        if res is None:
            return None
        if self.is_superseded(step) is not None:
            return None
        if step.step_id in self._compute_dense_budgets():
            return None

        self._outlines_rendered += 1
        outline = self.adapter.compress_decayed(step.observation, resource=res, max_chars=1200)
        if outline is None:
            outline = extract_structural_outline(step.observation, file_hint=res.uri, max_chars=1200)

        if res.kind == "file":
            pointer = f"[container file: {res.uri} | full L2: trace.obs({step.step_id})]"
        else:
            pointer = f"[resource: {res.kind}:{res.uri} | full L2: trace.obs({step.step_id})]"
        body = f"{outline}\n{pointer}"
        act = step.action or ""
        if len(act) > 1000:
            act = act[:600] + f"\n... [action truncated {len(act) - 800} chars; L2 step #{step.step_id}] ...\n" + act[-200:]
        return f"ACTION: {act}\n{body}" if act else body

    def render_sections(
        self,
        steps: list[TraceStep],
        store: TraceStore,
    ) -> list[tuple[int, str]]:
        if not self._lru and not self.mutated_resources:
            return []
        lines = ["=== ACTIVE WORKING SET (pinned hot resources) ==="]
        if self._lru:
            hot_items = [
                (
                    f"{e.uri} ({e.slice_key}, step #{e.step_id})"
                    if e.kind == "file"
                    else f"{e.kind}:{e.uri} ({e.slice_key}, step #{e.step_id})"
                )
                for e in self._lru.values()
            ]
            lines.append("- Hot dense reads: " + "; ".join(hot_items))
        if self.edited_files:
            ed_items = [
                f"{path} (last edit #{sid})"
                for path, sid in sorted(self.edited_files.items(), key=lambda kv: kv[1])
            ]
            lines.append("- Edited files: " + "; ".join(ed_items))
        non_file_mutated = [
            ((kind, uri), sid)
            for (kind, uri), sid in self.mutated_resources.items()
            if kind != "file"
        ]
        if non_file_mutated:
            mut_items = [
                f"{kind}:{uri} (last update #{sid})"
                for (kind, uri), sid in sorted(non_file_mutated, key=lambda kv: kv[1])
            ]
            lines.append("- Mutated resources: " + "; ".join(mut_items))
        return [(20, "\n".join(lines))]

    def stats(self) -> dict[str, Any]:
        superseded_sids = {
            sid
            for sid, keys in self._step_read_keys.items()
            if keys and all((sid, k) in self._superseded_keys for k in keys)
        }
        return {
            "hot_entries": len(self._lru),
            "hot_files": [f"{e.uri}:{e.slice_key}" for e in self._lru.values()],
            "hot_resources": [f"{e.kind}:{e.uri}:{e.slice_key}" for e in self._lru.values()],
            "edited_files": dict(self.edited_files),
            "mutated_resources": {f"{k}:{u}": sid for (k, u), sid in self.mutated_resources.items()},
            "superseded_steps": len(superseded_sids),
            "outlines_rendered": self._outlines_rendered,
        }


# ---------------------------------------------------------------------------
# WorldStateModule
# ---------------------------------------------------------------------------

_VALID_STATUSES = frozenset({"UNVERIFIED", "IN_PROGRESS", "FAILING", "PASSING"})
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "must",
        "should", "will", "have", "make", "sure", "file", "files", "code", "all",
        "are", "not", "can", "use", "using", "when", "then", "also", "been", "only",
    }
)
_SYSTEM_LOCK_HAZARDS = frozenset({"dpkg was interrupted", "e: dpkg", "no space left on device"})


@dataclass
class RequirementItem:
    req_id: str
    text: str
    status: str = "UNVERIFIED"
    evidence: str = ""


def _extract_json_block(raw: str) -> Any:
    """Safely parse a JSON array or object from an LLM response (handles markdown fences)."""
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = s.find(open_ch)
        end = s.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(s[start : end + 1])
            except Exception:
                continue
    return None


def _canonical_hazard_key(hazard_line: str) -> str:
    return canonical_hazard_key(hazard_line)


def _tokenize_keywords(text: str) -> set[str]:
    toks = re.findall(r"[a-zA-Z0-9_./-]{3,}", (text or "").lower())
    return {t for t in toks if t not in _STOPWORDS}


class WorldStateModule(MemoryModule):
    """Live domain-agnostic structured task state: Turn-0 requirement checklist,
    mutated resources / modified files, active/resolved hazards, and conservative
    checklist verification updates.
    """

    name = "world_state"

    def __init__(
        self,
        client: OpenAI | None = None,
        model: str = "openai/gpt-6-luna",
        update_every: int = 4,
        max_requirements: int = 6,
        adapter: StepAdapter | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.update_every = max(1, int(update_every))
        self.max_requirements = max(1, int(max_requirements))
        self.adapter: StepAdapter = adapter or CompositeStepAdapter()

        self.goal: str = ""
        self.requirements: list[RequirementItem] = []
        # Domain-agnostic mutated resources (uri -> last_step_id) + file-only view for backward compat
        self.mutated_resources: dict[str, int] = {}
        self.modified_files: dict[str, int] = {}
        # hazard_key -> (step_id, detail_line)
        self.active_hazards: dict[str, tuple[int, str]] = {}
        # hazard_key -> set of (kind, uri) active when hazard was recorded (for generic recovery)
        self._hazard_resources: dict[str, set[tuple[str, str]]] = {}
        self.resolved_hazards: list[tuple[str, int]] = []
        self.test_events: list[dict[str, Any]] = []
        self._steps_seen: int = 0
        self._last_update_step_idx: int = 0
        self._llm_updates: int = 0

    def _extract_requirements_deterministic(self, goal: str) -> list[str]:
        """Extract 3..max_requirements crisp verifiable items from goal text without LLM calls."""
        if not goal or not goal.strip():
            return []
        candidates: list[str] = []
        # 1. Prefer explicit bullet/numbered lines if present
        for raw_line in goal.splitlines():
            ln = raw_line.strip()
            if not ln:
                continue
            m = re.match(r"^(?:[-*•]|\d+[.)])\s+(.+)$", ln)
            if m:
                item = m.group(1).strip()
                if len(item) >= 8:
                    candidates.append(item[:160])

        # 2. If fewer than 3 bullet items, split sentences / clauses
        if len(candidates) < 3:
            cleaned = re.sub(r"\s+", " ", goal).strip()
            parts = re.split(r"(?<=[.!?])\s+|;\s+", cleaned)
            for part in parts:
                p = part.strip(" -*•")
                if len(p) >= 10 and p not in candidates:
                    candidates.append(p[:160])
                if len(candidates) >= self.max_requirements:
                    break

        if not candidates and goal.strip():
            candidates = [goal.strip()[:160]]
        return candidates[: self.max_requirements]

    def on_init(self, goal: str, tracker: UsageTracker | None = None) -> None:
        self.goal = goal
        extracted: list[str] = []

        if self.client is not None and goal.strip():
            prompt = (
                f"Extract 3 to {self.max_requirements} crisp, concrete, verifiable requirements "
                "from this task goal. Return ONLY a JSON array of short strings "
                "(each <= 120 chars), no prose.\n\n"
                f"GOAL:\n{goal[:2400]}"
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
                self._llm_updates += 1
                parsed = _extract_json_block(resp.choices[0].message.content or "")
                if isinstance(parsed, list):
                    extracted = [str(x).strip()[:160] for x in parsed if str(x).strip()][: self.max_requirements]
            except Exception:
                extracted = []

        if not extracted:
            extracted = self._extract_requirements_deterministic(goal)

        self.requirements = [
            RequirementItem(req_id=f"R{i + 1}", text=txt, status="UNVERIFIED", evidence="")
            for i, txt in enumerate(extracted)
        ]

    def _clear_resolved_hazards(self, event: StepEvent) -> None:
        """Clear active hazards via the pluggable StepAdapter plus domain-agnostic recovery rules."""
        if not self.active_hazards:
            return
        if event.is_error or (event.exit_code is not None and event.exit_code != 0):
            return

        event_res_pairs = {(r.kind, r.uri) for r in event.resources}
        new_hazard_keys = {_canonical_hazard_key(h) for h in event.hazards}
        to_clear: list[str] = []

        for hkey in list(self.active_hazards.keys()):
            if hkey in new_hazard_keys:
                continue
            # 1. Domain-specific adapter recovery check
            if self.adapter.clears_hazard(hkey, event):
                to_clear.append(hkey)
                continue
            # 2. Generic recovery: clean step operating on the same resource or clean verify pass
            h_res = self._hazard_resources.get(hkey, set())
            if h_res and (h_res & event_res_pairs) and hkey.lower() not in _SYSTEM_LOCK_HAZARDS:
                to_clear.append(hkey)
            elif event.event_kind == "verify" and hkey.lower() not in _SYSTEM_LOCK_HAZARDS:
                to_clear.append(hkey)

        for hkey in to_clear:
            del self.active_hazards[hkey]
            self._hazard_resources.pop(hkey, None)
            self.resolved_hazards.append((hkey, event.step_id))

    def _update_requirements_deterministic(self, event: StepEvent) -> None:
        if not self.requirements:
            return
        step_tokens = _tokenize_keywords(f"{event.action} {event.observation[:600]}")
        ev_ref = f"[#{event.step_id}]"
        clean_ok = (event.exit_code is None or event.exit_code == 0) and not event.is_error

        for req in self.requirements:
            req_tokens = _tokenize_keywords(req.text)
            overlap = len(req_tokens & step_tokens)
            if event.event_kind == "verify":
                if clean_ok:
                    if overlap >= 1 or req.status in ("IN_PROGRESS", "FAILING"):
                        req.status = "PASSING"
                        req.evidence = ev_ref
                else:
                    if overlap >= 1 or req.status == "IN_PROGRESS":
                        req.status = "FAILING"
                        req.evidence = ev_ref
            elif event.event_kind == "write":
                if overlap >= 1 and req.status == "UNVERIFIED":
                    req.status = "IN_PROGRESS"
                    req.evidence = ev_ref
            elif event.is_error and overlap >= 2:
                req.status = "FAILING"
                req.evidence = ev_ref

    def _update_requirements_llm(self, steps: list[TraceStep], tracker: UsageTracker | None = None) -> None:
        if self.client is None or not self.requirements:
            return
        recent_batch = steps[self._last_update_step_idx :]
        if not recent_batch:
            return
        req_lines = [
            f"- {r.req_id} [{r.status}] {r.text} {r.evidence}".strip()
            for r in self.requirements
        ]
        step_lines = []
        for s in recent_batch[-6:]:
            obs = s.observation or ""
            obs_snip = obs if len(obs) <= 520 else (obs[:260] + " ... " + obs[-260:])
            step_lines.append(f"[#{s.step_id} {s.actor}] ACT: {(s.action or '')[:180]} | OBS: {obs_snip}")
        prompt = (
            "Update requirement verification statuses based on recent execution steps. "
            "Valid statuses: UNVERIFIED, IN_PROGRESS, FAILING, PASSING. "
            "Be STRICT and CONSERVATIVE with PASSING: mark PASSING ONLY when concrete observed "
            "command, query, test, or verification output explicitly proves the requirement is satisfied "
            "(never mark PASSING merely because a file was edited or a command ran without verifying output). "
            "Mark IN_PROGRESS when actively worked on and FAILING when observed checks fail. "
            "Return ONLY a JSON array of changed items: "
            '[{"id": "R1", "status": "PASSING", "evidence": "[#5]"}].\n\n'
            "CHECKLIST:\n" + "\n".join(req_lines) + "\n\n"
            "RECENT STEPS:\n" + "\n".join(step_lines)
        )
        try:
            resp = chat_completion(
                self.client,
                self.model,
                messages=[{"role": "user", "content": prompt}],
                tracker=tracker,
                temperature=0.0,
                max_tokens=340,
                is_compaction=True,
            )
            self._llm_updates += 1
            parsed = _extract_json_block(resp.choices[0].message.content or "")
            if isinstance(parsed, list):
                req_map = {r.req_id: r for r in self.requirements}
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    rid = str(item.get("id", "")).strip()
                    st = str(item.get("status", "")).strip().upper()
                    ev = str(item.get("evidence", "")).strip()[:40]
                    if rid in req_map and st in _VALID_STATUSES:
                        req_map[rid].status = st
                        if ev:
                            req_map[rid].evidence = ev
        except Exception:
            pass

    def on_step(
        self,
        event: StepEvent,
        store: TraceStore,
        steps: list[TraceStep],
        tracker: UsageTracker | None = None,
    ) -> None:
        self._steps_seen += 1

        # 1. Track mutated resources & keep modified_files synchronized for file resources
        for res in event.resources:
            if res.op == "write":
                self.mutated_resources[res.uri] = event.step_id
                if res.kind == "file":
                    self.modified_files[res.uri] = event.step_id
        for path in event.edited_files:
            self.mutated_resources[path] = event.step_id
            self.modified_files[path] = event.step_id

        # 2. Track verification events
        if event.event_kind == "verify":
            self.test_events.append(
                {
                    "step_id": event.step_id,
                    "action": (event.action or "")[:120],
                    "exit_code": event.exit_code,
                    "passed": ((event.exit_code is None or event.exit_code == 0) and not event.is_error),
                }
            )

        # 3. Clear resolved hazards BEFORE recording any newly detected hazards
        self._clear_resolved_hazards(event)
        res_pairs = {(r.kind, r.uri) for r in event.resources}
        for h in event.hazards:
            hkey = _canonical_hazard_key(h)
            self.active_hazards[hkey] = (event.step_id, h)
            if res_pairs:
                self._hazard_resources[hkey] = set(res_pairs)

        # 4. Update requirement statuses on cadence or key milestones
        should_update = (
            (self._steps_seen % self.update_every == 0)
            or (self._steps_seen >= 3 and event.event_kind in ("verify", "write"))
        )
        if should_update and self.requirements:
            if self.client is not None:
                self._update_requirements_llm(steps, tracker=tracker)
            else:
                self._update_requirements_deterministic(event)
            self._last_update_step_idx = len(steps)

    def render_sections(
        self,
        steps: list[TraceStep],
        store: TraceStore,
    ) -> list[tuple[int, str]]:
        if not self.requirements and not self.mutated_resources and not self.active_hazards:
            return []
        lines = ["=== LIVE WORLD STATE & REQUIREMENT CHECKLIST ==="]
        if self.modified_files:
            mf = ", ".join(
                f"{p} [#{sid}]"
                for p, sid in sorted(self.modified_files.items(), key=lambda kv: kv[1])
            )
            lines.append(f"Modified files: {mf}")
        elif not self.mutated_resources:
            lines.append("Modified files: (none yet)")

        non_file_mutated = {
            uri: sid for uri, sid in self.mutated_resources.items() if uri not in self.modified_files
        }
        if non_file_mutated:
            mr = ", ".join(
                f"{u} [#{sid}]"
                for u, sid in sorted(non_file_mutated.items(), key=lambda kv: kv[1])
            )
            lines.append(f"Mutated resources: {mr}")

        if self.active_hazards:
            lines.append("Unresolved hazards:")
            for hkey, (sid, detail) in self.active_hazards.items():
                lines.append(f"  - [!] {hkey} [#{sid}]: {detail[:140]}")

        if self.requirements:
            lines.append("Requirements:")
            for r in self.requirements:
                ev = f" {r.evidence}" if r.evidence else ""
                lines.append(f"  - [{r.req_id}] [{r.status}] {r.text}{ev}")

        return [(10, "\n".join(lines))]

    def stats(self) -> dict[str, Any]:
        return {
            "requirements_total": len(self.requirements),
            "requirements_passing": sum(1 for r in self.requirements if r.status == "PASSING"),
            "requirements_failing": sum(1 for r in self.requirements if r.status == "FAILING"),
            "modified_files_count": len(self.modified_files),
            "mutated_resources_count": len(self.mutated_resources),
            "active_hazards_count": len(self.active_hazards),
            "resolved_hazards_count": len(self.resolved_hazards),
            "test_events_count": len(self.test_events),
            "llm_updates": self._llm_updates,
        }
