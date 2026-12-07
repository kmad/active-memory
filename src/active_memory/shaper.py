"""Working-context shapers: ShapedContext (TracePress + Shape + Jev), SlidingWindowContext, RawLogContext."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from active_memory.llm import UsageTracker, chat_completion
from active_memory.scorer import StepScorerProtocol
from active_memory.store import LineageGroup, StepScore, TraceStep, TraceStore


def _clean_one_line(text: str, max_chars: int = 140) -> str:
    s = re.sub(r"\s+", " ", text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 3] + "..."


def _extract_pin_snippet(step: TraceStep, max_chars: int = 380) -> str:
    """Deterministic, lossless-key-fact distillation for pinned steps (zero generative LLM cost)."""
    act = _clean_one_line(step.action, 110)
    obs = step.observation or ""
    if len(obs) <= max_chars - len(act) - 10:
        obs_s = _clean_one_line(obs, max_chars)
    else:
        # Keep informative lines (numbers, IDs, errors, conclusions) + head/tail
        lines = [ln.strip() for ln in obs.splitlines() if ln.strip()]
        if len(lines) <= 4:
            obs_s = _clean_one_line(obs, max_chars - len(act) - 10)
        else:
            budget = max(120, max_chars - len(act) - 15)
            head = _clean_one_line(" | ".join(lines[:2]), budget // 2)
            tail = _clean_one_line(" | ".join(lines[-2:]), budget - len(head) - 5)
            obs_s = f"{head} ... {tail}"
    if act and obs_s:
        return f"{act} => {obs_s}"
    return act or obs_s


def _clip_verbatim(text: str, max_chars: int, step_id: int) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head
    omitted = len(text) - max_chars
    return (
        text[:head]
        + f"\n... [truncated {omitted} chars; call drill_down({step_id}) for full L2 step] ...\n"
        + text[-tail:]
    )


class RawLogContext:
    """Baseline 1: Full verbatim history (no shaping, no compaction, no drill-down)."""

    name = "raw_log"

    def __init__(self, goal: str, max_total_chars: int = 180_000) -> None:
        self.goal = goal
        self.max_total_chars = max_total_chars
        self.store = TraceStore()
        self._steps: list[TraceStep] = []

    def add_step(
        self,
        step_id: int,
        actor: str,
        action: str,
        observation: str,
        metadata: dict[str, Any] | None = None,
        tracker: UsageTracker | None = None,
    ) -> TraceStep:
        step = TraceStep(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            metadata=metadata or {},
        )
        self.store.append(step)
        self._steps.append(step)
        return step

    def render(self) -> str:
        blocks = []
        total = 0
        # Keep most recent if we ever hit safety ceiling
        for st in reversed(self._steps):
            blk = f"[Step #{st.step_id} | {st.actor}]\n{st.raw_text}"
            if total + len(blk) > self.max_total_chars and blocks:
                blocks.append(f"... [older steps omitted due to {self.max_total_chars}-char safety cap] ...")
                break
            blocks.append(blk)
            total += len(blk)
        blocks.reverse()
        return "\n\n".join(blocks)

    def stats(self) -> dict[str, Any]:
        rendered = self.render()
        return {
            "total_steps": len(self._steps),
            "rendered_chars": len(rendered),
            "drill_downs": len(self.store.drill_downs),
        }


class SlidingWindowContext:
    """Baseline 2: Standard blind sliding-window compaction (verbatim tail + blind LLM rolling summary)."""

    name = "sliding_window"

    def __init__(
        self,
        goal: str,
        client: OpenAI | None = None,
        compaction_model: str = "openai/gpt-6-luna",
        recent_k: int = 5,
        compact_every: int = 4,
        max_verbatim_step_chars: int = 2600,
    ) -> None:
        self.goal = goal
        self.client = client
        self.compaction_model = compaction_model
        self.recent_k = recent_k
        self.compact_every = compact_every
        self.max_verbatim_step_chars = max_verbatim_step_chars
        self.store = TraceStore()
        self._steps: list[TraceStep] = []
        self._rolling_summary: str = ""
        self._compacted_up_to: int = 0  # count of steps folded into _rolling_summary
        self.compaction_events: int = 0

    def add_step(
        self,
        step_id: int,
        actor: str,
        action: str,
        observation: str,
        metadata: dict[str, Any] | None = None,
        tracker: UsageTracker | None = None,
    ) -> TraceStep:
        step = TraceStep(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            metadata=metadata or {},
        )
        self.store.append(step)
        self._steps.append(step)

        uncompacted_older = len(self._steps) - self.recent_k - self._compacted_up_to
        if uncompacted_older >= self.compact_every:
            self._compact_older(tracker=tracker)
        return step

    def _compact_older(self, tracker: UsageTracker | None = None) -> None:
        cutoff = len(self._steps) - self.recent_k
        if cutoff <= self._compacted_up_to:
            return
        batch = self._steps[self._compacted_up_to:cutoff]
        batch_text = "\n\n".join(
            f"[Step #{s.step_id} | {s.actor}]\n{_clip_verbatim(s.raw_text, 1200, s.step_id)}"
            for s in batch
        )
        if self.client is not None:
            prompt = (
                "Update the rolling summary of this agent execution history. "
                "Keep it concise (max ~220 words), capturing key actions, observations, and outcomes.\n\n"
                f"PRIOR SUMMARY:\n{self._rolling_summary or '(none)'}\n\n"
                f"NEW STEPS TO FOLD IN:\n{batch_text}"
            )
            resp = chat_completion(
                self.client,
                self.compaction_model,
                messages=[{"role": "user", "content": prompt}],
                tracker=tracker,
                temperature=0.0,
                max_tokens=360,
                is_compaction=True,
            )
            self._rolling_summary = (resp.choices[0].message.content or "").strip()
        else:
            # Offline test fallback
            lines = [f"#{s.step_id}({s.actor}): {_clean_one_line(s.raw_text, 90)}" for s in batch]
            self._rolling_summary = (self._rolling_summary + "\n" + "\n".join(lines)).strip()[-1200:]
        self._compacted_up_to = cutoff
        self.compaction_events += 1

    def flush_compaction(self, tracker: UsageTracker | None = None) -> None:
        """Compact any remaining older steps outside recent_k (useful at end of stream)."""
        if len(self._steps) - self.recent_k > self._compacted_up_to:
            self._compact_older(tracker=tracker)

    def render(self) -> str:
        parts: list[str] = []
        if self._rolling_summary:
            parts.append(
                f"=== COMPACTED HISTORY (steps 0..{self._compacted_up_to - 1}) ===\n{self._rolling_summary}"
            )
        # Render any uncompacted middle steps + recent_k verbatim
        tail_steps = self._steps[self._compacted_up_to :]
        if tail_steps:
            tail_blocks = []
            for st in tail_steps:
                text = st.raw_text
                if len(text) > self.max_verbatim_step_chars:
                    half = self.max_verbatim_step_chars // 2
                    text = text[:half] + f"\n... [truncated {len(text) - self.max_verbatim_step_chars} chars] ...\n" + text[-half:]
                tail_blocks.append(f"[Step #{st.step_id} | {st.actor}]\n{text}")
            parts.append("=== RECENT TURNS ===\n" + "\n\n".join(tail_blocks))
        return "\n\n".join(parts)

    def stats(self) -> dict[str, Any]:
        rendered = self.render()
        return {
            "total_steps": len(self._steps),
            "compaction_events": self.compaction_events,
            "compacted_steps": self._compacted_up_to,
            "rendered_chars": len(rendered),
            "drill_downs": 0,
        }


@dataclass
class ShaperConfig:
    recent_k: int = 5
    pin_adv_thresh: float = 0.62
    pin_inv_thresh: float = 0.60
    dead_end_thresh: float = 0.65
    immediate_trim_dead_thresh: float = 0.78
    immediate_trim_chars: int = 1100
    max_pins: int = 12
    decay_rate: float = 0.94
    invalidation_decay: float = 0.75
    engage_chars: int = 0
    min_group_span: int = 3
    max_group_span: int = 8
    max_verbatim_step_chars: int = 2400
    pin_snippet_chars: int = 360


class ShapedContext:
    """
    Live, goal-conditioned working-context shaper (TracePress + Shape + TypeSafe Jev).

    - lm_map: Scores each incoming (action_t, observation_t) against live goal G with Jev
      (advances_goal, is_dead_end, invalidates_prior).
    - Shape: Keeps recent_k turns verbatim (trimming giant noisy dead-ends immediately with L2 pointers),
      pins high-signal discoveries/invalidations with age & invalidation decay, and collapses
      dead ends / low-signal history into 1-line tombstones and grouped lineage spans (lm_reduce).
    - Lineage: Every collapsed item points to immutable L2 TraceStore via drill_down(step_id)
      or drill_down_group(group_id).
    """

    name = "shaped_context"

    def __init__(
        self,
        goal: str,
        scorer: StepScorerProtocol,
        config: ShaperConfig | None = None,
    ) -> None:
        self.goal = goal
        self.scorer = scorer
        self.cfg = config or ShaperConfig()
        self.store = TraceStore()
        self._steps: list[TraceStep] = []
        self._invalidation_steps: list[int] = []
        self._group_counter: int = 0
        self._span_cache: dict[tuple[int, ...], LineageGroup] = {}

    def _prior_state_brief(self) -> str:
        """Compact running state fed to Jev so invalidates_prior is well-conditioned."""
        if not self._steps:
            return "(start of run)"
        pins = [
            s for s in self._steps
            if s.score and (s.score.advances_goal >= self.cfg.pin_adv_thresh or s.score.invalidates_prior >= self.cfg.pin_inv_thresh)
        ]
        recent = pins[-4:] if pins else self._steps[-2:]
        lines = [f"#{s.step_id}[{s.actor}]: {_clean_one_line(s.observation or s.action, 140)}" for s in recent]
        return "\n".join(lines)

    def add_step(
        self,
        step_id: int,
        actor: str,
        action: str,
        observation: str,
        metadata: dict[str, Any] | None = None,
        tracker: UsageTracker | None = None,
    ) -> TraceStep:
        if actor == "drill_down":
            # Do not burn a Jev call re-scoring an L2 drill-down replay
            score = StepScore(advances_goal=0.55, is_dead_end=0.10, invalidates_prior=0.10, cached=True)
        else:
            prior_state = self._prior_state_brief()
            raw_for_score = f"[{actor}] ACTION: {action}\nOBSERVATION: {observation}" if action else f"[{actor}] {observation}"
            score = self.scorer.score_step(
                goal=self.goal,
                step_text=raw_for_score,
                prior_state=prior_state,
                tracker=tracker,
            )
        step = TraceStep(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            score=score,
            metadata=metadata or {},
        )
        self.store.append(step)
        self._steps.append(step)
        if score.invalidates_prior >= self.cfg.pin_inv_thresh:
            self._invalidation_steps.append(step_id)
        return step

    def _pin_priority(self, step: TraceStep, current_idx: int, step_idx: int) -> float:
        assert step.score is not None
        base = max(step.score.advances_goal, step.score.invalidates_prior * 1.1)
        age = max(0, current_idx - step_idx)
        val = base * (self.cfg.decay_rate ** age)
        # Apply gentle decay if a later step invalidated prior assumptions
        later_invs = sum(1 for inv_id in self._invalidation_steps if inv_id > step.step_id)
        if later_invs > 0 and step.score.invalidates_prior < self.cfg.pin_inv_thresh:
            val *= self.cfg.invalidation_decay ** min(later_invs, 3)
        return val

    def _get_or_create_group(self, span: list[TraceStep]) -> LineageGroup:
        key = tuple(s.step_id for s in span)
        if key in self._span_cache:
            return self._span_cache[key]
        self._group_counter += 1
        gid = f"G{self._group_counter}"
        dead_cnt = sum(1 for s in span if s.score and s.score.is_dead_end >= self.cfg.dead_end_thresh)
        max_dead = max((s.score.is_dead_end for s in span if s.score), default=0.0)
        max_adv = max((s.score.advances_goal for s in span if s.score), default=0.0)
        actors = sorted({s.actor for s in span})
        kind = "dead_end_span" if dead_cnt >= max(1, len(span) // 2) else "coarse_span"
        total_chars = sum(s.char_len for s in span)
        first_gist = _clean_one_line(span[0].action or span[0].observation, 75)
        last_gist = _clean_one_line(span[-1].action or span[-1].observation, 75)
        summary = (
            f"[{gid}: steps #{span[0].step_id}-#{span[-1].step_id} | {len(span)} steps "
            f"({dead_cnt} dead-end, max_dead={max_dead:.2f}, max_adv={max_adv:.2f}, {total_chars:,} chars) | "
            f"actors={','.join(actors[:3])}] {first_gist} ... {last_gist} -> drill_down_group(\"{gid}\")"
        )
        grp = LineageGroup(group_id=gid, step_ids=list(key), kind=kind, summary=summary)
        self.store.register_group(grp)
        self._span_cache[key] = grp
        return grp

    def render(self) -> str:
        n = len(self._steps)
        if n == 0:
            return "(no steps yet)"

        if self.cfg.engage_chars > 0:
            approx_size = sum(min(s.char_len, self.cfg.max_verbatim_step_chars) for s in self._steps)
            if approx_size < self.cfg.engage_chars:
                blocks = [f"=== WORKING CONTEXT ({n} steps, verbatim below {self.cfg.engage_chars:,}-char watermark) ==="]
                for st in self._steps:
                    body = _clip_verbatim(st.raw_text, self.cfg.max_verbatim_step_chars, st.step_id)
                    blocks.append(f"[Step #{st.step_id} | {st.actor}]\n{body}")
                return "\n\n".join(blocks)

        tail_start = max(0, n - self.cfg.recent_k)
        older = self._steps[:tail_start]
        recent = self._steps[tail_start:]

        # 1. Select pinned steps among older history using Shape decay + goal relevance
        pin_candidates: list[tuple[float, int, TraceStep]] = []
        for idx, st in enumerate(older):
            sc = st.score
            if sc is None:
                continue
            is_high_adv = sc.advances_goal >= self.cfg.pin_adv_thresh and sc.is_dead_end < 0.78
            is_inv = sc.invalidates_prior >= self.cfg.pin_inv_thresh
            if is_high_adv or is_inv:
                prio = self._pin_priority(st, n - 1, idx)
                pin_candidates.append((prio, idx, st))

        pin_candidates.sort(key=lambda x: x[0], reverse=True)
        selected_pins = sorted(pin_candidates[: self.cfg.max_pins], key=lambda x: x[1])
        pinned_ids = {st.step_id for _, _, st in selected_pins}

        parts: list[str] = []

        # 2. Render Pinned High-Signal Discoveries & Invalidations
        if selected_pins:
            pin_lines = ["=== PINNED HIGH-SIGNAL DISCOVERIES & INVALIDATIONS (call drill_down(step_id) for full L2 text) ==="]
            for _, _, st in selected_pins:
                sc = st.score
                assert sc is not None
                tags = []
                if sc.invalidates_prior >= self.cfg.pin_inv_thresh:
                    tags.append(f"INVALIDATES p={sc.invalidates_prior:.2f}")
                if sc.advances_goal >= self.cfg.pin_adv_thresh:
                    tags.append(f"GOAL+ p={sc.advances_goal:.2f}")
                later_invs = [i for i in self._invalidation_steps if i > st.step_id]
                warn = f" [NOTE: later invalidation at #{later_invs[-1]}]" if later_invs and sc.invalidates_prior < self.cfg.pin_inv_thresh else ""
                snippet = _extract_pin_snippet(st, self.cfg.pin_snippet_chars)
                pin_lines.append(
                    f"- [step #{st.step_id} | {' / '.join(tags)} | {st.actor}]{warn} {snippet} -> drill_down({st.step_id})"
                )
            parts.append("\n".join(pin_lines))

        # 3. Render Coarse Decaying History (1-line tombstones + grouped lineage spans)
        if older:
            hist_lines = ["=== COARSE HISTORY & TOMBSTONES (older steps; drill down on demand) ==="]
            non_pinned_run: list[TraceStep] = []

            def flush_run() -> None:
                nonlocal non_pinned_run
                if not non_pinned_run:
                    return
                if len(non_pinned_run) >= self.cfg.min_group_span:
                    # Chunk into bounded phase-level lineage groups (max_group_span)
                    for i in range(0, len(non_pinned_run), self.cfg.max_group_span):
                        chunk = non_pinned_run[i : i + self.cfg.max_group_span]
                        if len(chunk) >= self.cfg.min_group_span:
                            grp = self._get_or_create_group(chunk)
                            hist_lines.append(f"- {grp.summary}")
                        else:
                            for s in chunk:
                                sc = s.score
                                tag = f"DEAD_END p={sc.is_dead_end:.2f}" if (sc and sc.is_dead_end >= self.cfg.dead_end_thresh) else "COARSE"
                                gist = _clean_one_line(s.action or s.observation, 110)
                                hist_lines.append(
                                    f"- [step #{s.step_id} | {tag} | {s.actor} | {s.char_len:,} chars] {gist} -> drill_down({s.step_id})"
                                )
                else:
                    for s in non_pinned_run:
                        sc = s.score
                        tag = f"DEAD_END p={sc.is_dead_end:.2f}" if (sc and sc.is_dead_end >= self.cfg.dead_end_thresh) else "COARSE"
                        gist = _clean_one_line(s.action or s.observation, 110)
                        hist_lines.append(
                            f"- [step #{s.step_id} | {tag} | {s.actor} | {s.char_len:,} chars] {gist} -> drill_down({s.step_id})"
                        )
                non_pinned_run = []

            for st in older:
                if st.step_id in pinned_ids:
                    flush_run()
                    # Brief chronological anchor showing where the pinned step occurred
                    hist_lines.append(f"- [step #{st.step_id} | PINNED ABOVE | {st.actor}]")
                else:
                    non_pinned_run.append(st)
            flush_run()
            parts.append("\n".join(hist_lines))

        # 4. Render Dense Verbatim Recent Tail
        recent_blocks = ["=== RECENT TURNS (dense verbatim tail) ==="]
        for st in recent:
            sc = st.score
            sc_badge = (
                f" | adv={sc.advances_goal:.2f} dead={sc.is_dead_end:.2f} inv={sc.invalidates_prior:.2f}"
                if sc
                else ""
            )
            # Immediate noisy dead-end trim even inside recent tail if huge and clearly dead-end
            if (
                sc is not None
                and sc.is_dead_end >= self.cfg.immediate_trim_dead_thresh
                and sc.advances_goal < 0.45
                and st.char_len > self.cfg.immediate_trim_chars
            ):
                excerpt = _extract_pin_snippet(st, 320)
                body = (
                    f"[NOISY DEAD-END TRIMMED ({st.char_len:,} chars) -> drill_down({st.step_id})]\n{excerpt}"
                )
            else:
                body = _clip_verbatim(st.raw_text, self.cfg.max_verbatim_step_chars, st.step_id)
            recent_blocks.append(f"[Step #{st.step_id} | {st.actor}{sc_badge}]\n{body}")
        parts.append("\n\n".join(recent_blocks))

        return "\n\n".join(parts)

    def stats(self) -> dict[str, Any]:
        rendered = self.render()
        dead_cnt = sum(1 for s in self._steps if s.score and s.score.is_dead_end >= self.cfg.dead_end_thresh)
        pin_cnt = sum(
            1 for s in self._steps
            if s.score and (s.score.advances_goal >= self.cfg.pin_adv_thresh or s.score.invalidates_prior >= self.cfg.pin_inv_thresh)
        )
        inv_cnt = len(self._invalidation_steps)
        return {
            "total_steps": len(self._steps),
            "dead_end_steps": dead_cnt,
            "pinned_candidates": pin_cnt,
            "invalidation_steps": inv_cnt,
            "lineage_groups": len(self.store.groups),
            "rendered_chars": len(rendered),
            "drill_downs": len(self.store.drill_downs),
        }


def _structural_spill_preview(obs: str, step_id: int, max_chars: int = 1200) -> str:
    """Compact structural preview for an oversized observation spilled to external L2 SQLite/FTS5."""
    lines = [ln for ln in (obs or "").splitlines() if ln.strip()]
    n_lines = len(lines)
    n_chars = len(obs or "")
    if n_lines <= 12:
        body = obs[:max_chars] + ("..." if len(obs) > max_chars else "")
    else:
        head = lines[:8]
        tail = lines[-6:]
        # Surface high-signal error/audit/failure lines deterministically
        sig = [
            ln for ln in lines[8:-6]
            if any(k in ln.upper() for k in ("ERROR", "TRACEBACK", "FAILED", "EXCEPTION", "WARN", "AUDIT", "ROOT_CAUSE", "FINAL", "REVOKE", "OVERRIDE", "QUARANTINE"))
        ][:5]
        picked = head + (["... [signal lines] ..."] + sig if sig else []) + ["... [tail] ..."] + tail
        body = "\n".join(ln[:180] for ln in picked)
        if len(body) > max_chars:
            body = body[:max_chars] + "..."
    return f"[L2 SPILLED step #{step_id} ({n_chars:,} chars, {n_lines} lines) -> use python_repl trace.obs({step_id}) or trace.fts(...) if needed]\n{body}"


@dataclass
class RLMShaperConfig:
    recent_k: int = 6
    fresh_k: int = 1               # Latest step kept dense (up to fresh_max_chars); age>=1 decays immediately
    fresh_max_chars: int = 18000   # Never blind the agent to a normal file/diff it just read
    engage_chars: int = 24000      # Watermark: stay flat/no eviction below this raw working size
    spill_chars: int = 2400        # Age-decayed spill threshold for non-fresh steps
    pin_adv_thresh: float = 0.65
    pin_inv_thresh: float = 0.58
    dead_end_thresh: float = 0.65
    max_pins: int = 8
    decay_rate: float = 0.94
    invalidation_decay: float = 0.75
    min_group_span: int = 3
    max_group_span: int = 8
    pin_snippet_chars: int = 320
    eager_score: bool = False      # False = watermark + eviction-only selective Jev; True = score all (for Who&When SQL cols)
    fold_every: int = 5            # TracePress lm_fold cadence (newly evicted steps per semantic fold)
    fold_model: str = "openai/gpt-6-luna"  # Cheap fold model ($0.10/$0.50 per 1M)


class RLMSqliteShapedContext:
    """
    Hybrid RLM + Immutable SQLite/FTS5 + Shape + TracePress context shaper.

    - L2 (External): All raw steps live in SQLite + FTS5 (`TraceStore`) outside the prompt,
      accessed via a persistent Python REPL (`trace.fts`, `trace.sql`, `trace.step`, `trace.obs`, `trace.span`, `trace.group`).
    - Deterministic L2 Spill-on-Write: Oversized tool outputs (>spill_chars) spill straight to L2
      with a compact structural preview (zero model calls).
    - Watermark-Gated + Selective Jev: Below engage_chars, zero eviction and zero Jev calls;
      above watermark, structural steps (list_artifacts) auto-pin, obvious errors/empty outputs
      auto-collapse, and only ambiguous evicted steps invoke Jev.
    """

    name = "rlm_sqlite_shaped"

    def __init__(
        self,
        goal: str,
        scorer: StepScorerProtocol | None = None,
        config: RLMShaperConfig | None = None,
        fold_client: OpenAI | None = None,
    ) -> None:
        from active_memory.rlm_repl import TraceREPL

        self.goal = goal
        self.scorer = scorer
        self.cfg = config or RLMShaperConfig()
        self.fold_client = fold_client
        self.store = TraceStore()
        self.repl = TraceREPL(self.store)
        self._steps: list[TraceStep] = []
        self._structural_pin_ids: set[int] = set()
        self._invalidation_steps: list[int] = []
        self._group_counter: int = 0
        self._span_cache: dict[tuple[int, ...], LineageGroup] = {}
        self.spilled_steps: int = 0
        self._folded_state: str = ""
        self._folded_up_to: int = 0
        self.fold_events: int = 0

    def _prior_state_brief(self) -> str:
        pins = [
            s for s in self._steps
            if s.score and (s.score.advances_goal >= self.cfg.pin_adv_thresh or s.score.invalidates_prior >= self.cfg.pin_inv_thresh)
        ]
        recent = pins[-4:] if pins else self._steps[-2:]
        return "\n".join(f"#{s.step_id}[{s.actor}]: {_clean_one_line(s.observation or s.action, 140)}" for s in recent) or "(start)"

    def _classify_or_score_step(self, step: TraceStep, tracker: UsageTracker | None = None) -> StepScore:
        """Deterministic fast-path for structural/obvious steps; selective Jev only for ambiguous steps."""
        act_low = (step.action or "").lower()
        obs_raw = step.observation or ""
        obs_low = obs_raw.lower()

        # 1. Structural schema / artifact listings -> auto-pin (zero Jev)
        if "list_artifacts" in act_low or step.actor == "python_repl":
            if "list_artifacts" in act_low:
                self._structural_pin_ids.add(step.step_id)
                return StepScore(advances_goal=0.95, is_dead_end=0.05, invalidates_prior=0.05, cached=True)
            return StepScore(advances_goal=0.60, is_dead_end=0.10, invalidates_prior=0.10, cached=True)

        # 2. Obvious deterministic dead-ends -> auto-collapse (zero Jev)
        if any(tok in obs_low for tok in ("sql error:", "log error:", "search error:", ": 0 matches.", "sql ok (0 rows)")):
            return StepScore(advances_goal=0.10, is_dead_end=0.92, invalidates_prior=0.05, cached=True)

        # 3. Explicit TOOL CALL ERROR -> auto-collapse dead-end (zero Jev)
        if "tool call error" in obs_low:
            return StepScore(advances_goal=0.05, is_dead_end=0.95, invalidates_prior=0.05, cached=True)

        # 4. Terminal-native fast-paths for bash / exit_code outputs (zero Jev)
        if step.actor == "bash" or "exit_code=" in obs_low:
            # 4a. System/environment hazards -> high-signal invalidation/discovery (never silently buried)
            hazard_tokens = (
                "dpkg was interrupted",
                "e: dpkg",
                "permission denied",
                "temporary failure in name resolution",
                "no space left on device",
                "segmentation fault",
                "assertionerror",
                "modulenotfounderror",
            )
            if any(tok in obs_low for tok in hazard_tokens):
                return StepScore(advances_goal=0.78, is_dead_end=0.65, invalidates_prior=0.78, cached=True)

            # Strip optional "[THOUGHT] ...\n" prefix before matching bash commands
            cmd_low = act_low
            if cmd_low.startswith("[thought]"):
                nl = cmd_low.find("\n")
                cmd_low = cmd_low[nl + 1 :].strip() if nl != -1 else ""

            is_exit_zero = (
                obs_low.startswith("exit_code=0\n")
                or obs_low.strip() == "exit_code=0"
                or "\nexit_code=0\n" in obs_low
                or step.metadata.get("exit_code") == 0
            )
            if is_exit_zero:
                # 4b. Noisy boilerplate installs/downloads that succeeded cleanly -> auto-collapse
                install_cmds = ("apt-get update", "apt-get install", "pip install", "pip3 install", "wget ", "curl ")
                install_warn_tokens = (
                    "dpkg was interrupted",
                    "e: dpkg",
                    "e: ",
                    "error:",
                    "warning:",
                    "traceback",
                    "failed",
                    "permission denied",
                )
                if (
                    len(obs_raw) > 1500
                    and any(tok in cmd_low for tok in install_cmds)
                    and not any(tok in obs_low for tok in install_warn_tokens)
                ):
                    return StepScore(advances_goal=0.22, is_dead_end=0.72, invalidates_prior=0.05, cached=True)

                # 4c. Clean small structural inspection -> structural pin (capped to first 4)
                inspect_cmds = ("ls ", "find ", "git status", "git log", "cat /etc/os-release")
                if len(obs_raw) <= 2200 and (
                    any(tok in cmd_low for tok in inspect_cmds) or cmd_low in ("ls", "find")
                ):
                    if len(self._structural_pin_ids) < 4:
                        self._structural_pin_ids.add(step.step_id)
                    return StepScore(advances_goal=0.70, is_dead_end=0.08, invalidates_prior=0.05, cached=True)

        # 5. Otherwise use Jev if available
        if self.scorer is not None:
            raw_for_score = f"[{step.actor}] ACTION: {step.action}\nOBSERVATION: {step.observation}" if step.action else f"[{step.actor}] {step.observation}"
            sc = self.scorer.score_step(
                goal=self.goal,
                step_text=raw_for_score,
                prior_state=self._prior_state_brief(),
                tracker=tracker,
            )
            return sc
        return StepScore(advances_goal=0.40, is_dead_end=0.30, invalidates_prior=0.10, cached=True)

    def add_step(
        self,
        step_id: int,
        actor: str,
        action: str,
        observation: str,
        metadata: dict[str, Any] | None = None,
        tracker: UsageTracker | None = None,
    ) -> TraceStep:
        step = TraceStep(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            score=None,
            metadata=metadata or {},
        )
        if len(observation or "") > self.cfg.spill_chars:
            self.spilled_steps += 1
        if "list_artifacts" in (action or "").lower():
            self._structural_pin_ids.add(step_id)

        if self.cfg.eager_score:
            sc = self._classify_or_score_step(step, tracker=tracker)
            step.score = sc
            if sc.invalidates_prior >= self.cfg.pin_inv_thresh:
                self._invalidation_steps.append(step_id)

        self.store.append(step)
        self._steps.append(step)

        # Watermark-gated lazy eviction scoring + periodic TracePress lm_fold
        if not self.cfg.eager_score and len(self._steps) > self.cfg.recent_k:
            fresh_start = max(0, len(self._steps) - self.cfg.fresh_k)
            approx_size = sum(
                min(s.char_len, self.cfg.fresh_max_chars if i >= fresh_start else self.cfg.spill_chars)
                for i, s in enumerate(self._steps)
            )
            if approx_size >= self.cfg.engage_chars:
                cutoff = len(self._steps) - self.cfg.recent_k
                for older_st in self._steps[:cutoff]:
                    if older_st.score is None:
                        sc = self._classify_or_score_step(older_st, tracker=tracker)
                        self.store.update_score(older_st.step_id, sc)
                        if sc.invalidates_prior >= self.cfg.pin_inv_thresh:
                            self._invalidation_steps.append(older_st.step_id)
                if self.cfg.fold_every > 0 and (cutoff - self._folded_up_to) >= self.cfg.fold_every:
                    self._run_lm_fold(cutoff, tracker=tracker)
        return step

    def _run_lm_fold(self, cutoff: int, tracker: UsageTracker | None = None) -> None:
        """TracePress lm_fold: update goal- & Jev-conditioned semantic state with [#step_id] L2 citations."""
        batch = self._steps[self._folded_up_to:cutoff]
        if not batch:
            return
        if self.fold_client is None:
            # Offline/test deterministic fold fallback
            lines = [
                f"- [#{s.step_id} {s.actor}] {_clean_one_line(s.action or s.observation, 90)}"
                for s in batch
            ]
            self._folded_state = (self._folded_state + "\n" + "\n".join(lines)).strip()[-1000:]
            self._folded_up_to = cutoff
            self.fold_events += 1
            return

        batch_blocks = []
        for s in batch:
            sc = s.score
            tag = (
                f"adv={sc.advances_goal:.2f} dead={sc.is_dead_end:.2f} inv={sc.invalidates_prior:.2f}"
                if sc
                else "unscored"
            )
            excerpt = _clip_verbatim(s.raw_text, 900, s.step_id)
            batch_blocks.append(f"[Step #{s.step_id} | {s.actor} | {tag}]\n{excerpt}")

        prompt = (
            "Update the compact semantic working state for an active coding/terminal agent. "
            "Keep it <= 180 words in 4 tight bullet sections, ALWAYS citing step IDs like [#7]:\n"
            "1. Verified facts & key file paths\n"
            "2. Edits / container state changes already applied\n"
            "3. Dead ends / invalidated assumptions (do NOT repeat these)\n"
            "4. Current blocker / immediate next step\n\n"
            f"TASK GOAL:\n{self.goal[:600]}\n\n"
            f"PRIOR STATE:\n{self._folded_state or '(none)'}\n\n"
            f"NEWLY EVICTED STEPS:\n" + "\n\n".join(batch_blocks)
        )
        try:
            resp = chat_completion(
                self.fold_client,
                self.cfg.fold_model,
                messages=[{"role": "user", "content": prompt}],
                tracker=tracker,
                temperature=0.0,
                max_tokens=340,
                is_compaction=True,
            )
            folded = (resp.choices[0].message.content or "").strip()
            if folded:
                self._folded_state = folded
        except Exception:
            pass
        self._folded_up_to = cutoff
        self.fold_events += 1

    def _pin_priority(self, step: TraceStep, current_idx: int, step_idx: int) -> float:
        if step.step_id in self._structural_pin_ids:
            return 2.0  # Always keep structural schema pinned
        sc = step.score
        if sc is None:
            return 0.0
        base = max(sc.advances_goal, sc.invalidates_prior * 1.1)
        age = max(0, current_idx - step_idx)
        val = base * (self.cfg.decay_rate ** age)
        later_invs = sum(1 for inv_id in self._invalidation_steps if inv_id > step.step_id)
        if later_invs > 0 and sc.invalidates_prior < self.cfg.pin_inv_thresh:
            val *= self.cfg.invalidation_decay ** min(later_invs, 3)
        return val

    def _get_or_create_group(self, span: list[TraceStep]) -> LineageGroup:
        key = tuple(s.step_id for s in span)
        if key in self._span_cache:
            return self._span_cache[key]
        self._group_counter += 1
        gid = f"G{self._group_counter}"
        dead_cnt = sum(1 for s in span if s.score and s.score.is_dead_end >= self.cfg.dead_end_thresh)
        max_dead = max((s.score.is_dead_end for s in span if s.score), default=0.0)
        max_adv = max((s.score.advances_goal for s in span if s.score), default=0.0)
        actors = sorted({s.actor for s in span})
        kind = "dead_end_span" if dead_cnt >= max(1, len(span) // 2) else "coarse_span"
        total_chars = sum(s.char_len for s in span)
        first_gist = _clean_one_line(span[0].action or span[0].observation, 70)
        last_gist = _clean_one_line(span[-1].action or span[-1].observation, 70)
        summary = (
            f"[{gid}: steps #{span[0].step_id}-#{span[-1].step_id} | {len(span)} steps "
            f"({dead_cnt} dead-end, max_dead={max_dead:.2f}, max_adv={max_adv:.2f}, {total_chars:,} chars) | "
            f"actors={','.join(actors[:3])}] {first_gist} ... {last_gist} -> trace.group(\"{gid}\")"
        )
        grp = LineageGroup(group_id=gid, step_ids=list(key), kind=kind, summary=summary)
        self.store.register_group(grp)
        self._span_cache[key] = grp
        return grp

    def _render_step_body(self, st: TraceStep, *, is_fresh: bool = False) -> str:
        limit = self.cfg.fresh_max_chars if is_fresh else self.cfg.spill_chars
        action = st.action or ""
        obs = st.observation or ""

        if is_fresh:
            if len(action) > self.cfg.fresh_max_chars:
                head = int(self.cfg.fresh_max_chars * 0.75)
                tail = self.cfg.fresh_max_chars - head
                act_rendered = (
                    action[:head]
                    + f"\n... [action truncated {len(action) - self.cfg.fresh_max_chars} chars; L2 step #{st.step_id}] ...\n"
                    + action[-tail:]
                )
            else:
                act_rendered = action
        elif len(action) > 1000:
            act_rendered = (
                action[:600]
                + f"\n... [action truncated {len(action) - 800} chars; L2 step #{st.step_id}] ...\n"
                + action[-200:]
            )
        else:
            act_rendered = action

        parts: list[str] = []
        if act_rendered:
            parts.append(f"ACTION: {act_rendered}")
        if obs:
            if len(obs) > limit:
                parts.append(_structural_spill_preview(obs, st.step_id))
            else:
                parts.append(f"OBSERVATION: {obs}")
        return "\n".join(parts) if parts else ""

    def render(self) -> str:
        n = len(self._steps)
        if n == 0:
            return "(no steps yet; L2 SQLite+FTS5 `trace` is ready in python_repl)"

        fresh_start = max(0, n - self.cfg.fresh_k)
        approx_size = sum(
            min(s.char_len, self.cfg.fresh_max_chars if i >= fresh_start else self.cfg.spill_chars)
            for i, s in enumerate(self._steps)
        )
        # Watermark gate: if still compact and not eager_score, render all steps with age-decaying spill
        if not self.cfg.eager_score and approx_size < self.cfg.engage_chars:
            blocks = [f"=== WORKING CONTEXT ({n} steps; fresh tip dense, older large dumps decayed to L2 SQLite `trace`) ==="]
            for i, st in enumerate(self._steps):
                blocks.append(f"[Step #{st.step_id} | {st.actor}]\n{self._render_step_body(st, is_fresh=(i >= fresh_start))}")
            return "\n\n".join(blocks)

        tail_start = max(0, n - self.cfg.recent_k)
        older = self._steps[:tail_start]
        recent = self._steps[tail_start:]

        pin_candidates: list[tuple[float, int, TraceStep]] = []
        for idx, st in enumerate(older):
            is_struct = st.step_id in self._structural_pin_ids
            sc = st.score
            is_high_adv = sc is not None and sc.advances_goal >= self.cfg.pin_adv_thresh and sc.is_dead_end < 0.78
            is_inv = sc is not None and sc.invalidates_prior >= self.cfg.pin_inv_thresh
            if is_struct or is_high_adv or is_inv:
                pin_candidates.append((self._pin_priority(st, n - 1, idx), idx, st))

        pin_candidates.sort(key=lambda x: x[0], reverse=True)
        selected_pins = sorted(pin_candidates[: self.cfg.max_pins], key=lambda x: x[1])
        pinned_ids = {st.step_id for _, _, st in selected_pins}

        parts: list[str] = []
        if self._folded_state:
            parts.append(
                f"=== SEMANTIC STATE FOLD (TracePress lm_fold, steps #0..#{self._folded_up_to - 1}; verify any detail via trace.obs(k) / trace.fts(...)) ===\n"
                f"{self._folded_state}"
            )
        if selected_pins:
            pin_lines = ["=== PINNED FACTS & SCHEMA (full raw data in L2 SQLite `trace`) ==="]
            for _, _, st in selected_pins:
                if st.step_id in self._structural_pin_ids:
                    snippet = _extract_pin_snippet(st, 420) if st.actor == "bash" else _clean_one_line(st.observation, 420)
                    pin_lines.append(f"- [step #{st.step_id} | SCHEMA | {st.actor}] {snippet}")
                else:
                    sc = st.score
                    assert sc is not None
                    tags = []
                    if sc.invalidates_prior >= self.cfg.pin_inv_thresh:
                        tags.append(f"INVALIDATES p={sc.invalidates_prior:.2f}")
                    if sc.advances_goal >= self.cfg.pin_adv_thresh:
                        tags.append(f"GOAL+ p={sc.advances_goal:.2f}")
                    snippet = _extract_pin_snippet(st, self.cfg.pin_snippet_chars)
                    pin_lines.append(f"- [step #{st.step_id} | {' / '.join(tags)} | {st.actor}] {snippet} -> trace.step({st.step_id})")
            parts.append("\n".join(pin_lines))

        if older:
            hist_lines = ["=== COARSE HISTORY MAP (external L2 SQLite+FTS5: use python_repl `trace.fts(...)`, `trace.sql(...)`, `trace.span(a,b)`) ==="]
            run_buf: list[TraceStep] = []

            def flush_run() -> None:
                nonlocal run_buf
                if not run_buf:
                    return
                if len(run_buf) >= self.cfg.min_group_span:
                    for i in range(0, len(run_buf), self.cfg.max_group_span):
                        chunk = run_buf[i : i + self.cfg.max_group_span]
                        if len(chunk) >= self.cfg.min_group_span:
                            grp = self._get_or_create_group(chunk)
                            hist_lines.append(f"- {grp.summary}")
                        else:
                            for s in chunk:
                                sc = s.score
                                tag = f"DEAD_END p={sc.is_dead_end:.2f}" if (sc and sc.is_dead_end >= self.cfg.dead_end_thresh) else "COARSE"
                                hist_lines.append(
                                    f"- [step #{s.step_id} | {tag} | {s.actor} | {s.char_len:,} chars] {_clean_one_line(s.action or s.observation, 100)} -> trace.step({s.step_id})"
                                )
                else:
                    for s in run_buf:
                        sc = s.score
                        tag = f"DEAD_END p={sc.is_dead_end:.2f}" if (sc and sc.is_dead_end >= self.cfg.dead_end_thresh) else "COARSE"
                        hist_lines.append(
                            f"- [step #{s.step_id} | {tag} | {s.actor} | {s.char_len:,} chars] {_clean_one_line(s.action or s.observation, 100)} -> trace.step({s.step_id})"
                        )
                run_buf = []

            for st in older:
                if st.step_id in pinned_ids:
                    flush_run()
                    hist_lines.append(f"- [step #{st.step_id} | PINNED ABOVE | {st.actor}]")
                else:
                    run_buf.append(st)
            flush_run()
            parts.append("\n".join(hist_lines))

        recent_blocks = ["=== RECENT TURNS (fresh tip dense; earlier recent dumps decayed to L2 `trace`) ==="]
        for offset, st in enumerate(recent):
            global_idx = tail_start + offset
            recent_blocks.append(f"[Step #{st.step_id} | {st.actor}]\n{self._render_step_body(st, is_fresh=(global_idx >= fresh_start))}")
        parts.append("\n\n".join(recent_blocks))
        return "\n\n".join(parts)

    def stats(self) -> dict[str, Any]:
        rendered = self.render()
        return {
            "total_steps": len(self._steps),
            "spilled_steps": self.spilled_steps,
            "structural_pins": len(self._structural_pin_ids),
            "invalidation_steps": len(self._invalidation_steps),
            "lineage_groups": len(self.store.groups),
            "fold_events": self.fold_events,
            "folded_steps": self._folded_up_to,
            "repl_calls": self.repl.calls,
            "rendered_chars": len(rendered),
            "drill_downs": len(self.store.drill_downs),
        }
