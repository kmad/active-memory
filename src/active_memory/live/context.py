"""LiveMemoryContext: Composable plugin-driven working-context shaper built on RLMSqliteShapedContext."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from active_memory.live.adapters import CompositeStepAdapter
from active_memory.live.live_learning import FailureToRuleModule
from active_memory.live.protocol import MemoryModule, StepAdapter, StepEvent
from active_memory.live.world_state import WorkingSetModule, WorldStateModule
from active_memory.llm import UsageTracker
from active_memory.scorer import StepScorerProtocol
from active_memory.shaper import (
    RLMShaperConfig,
    RLMSqliteShapedContext,
    _clean_one_line,
    _extract_pin_snippet,
    _structural_spill_preview,
)
from active_memory.store import TraceStep


@dataclass
class LiveMemoryConfig:
    """Configuration for ``LiveMemoryContext`` covering base RLM shaping and live-learning modules."""

    # Base RLM / TracePress knobs
    recent_k: int = 6
    fresh_k: int = 1
    fresh_max_chars: int = 18000
    engage_chars: int = 24000
    spill_chars: int = 2400
    fold_every: int = 5
    fold_model: str = "openai/gpt-6-luna"
    max_pins: int = 6
    pin_adv_thresh: float = 0.65
    pin_inv_thresh: float = 0.58
    dead_end_thresh: float = 0.65
    min_group_span: int = 3
    max_group_span: int = 8
    eager_score: bool = False

    # Module toggles
    enable_working_set: bool = False
    enable_world_state: bool = False
    enable_failure_learning: bool = False
    enable_loop_guard: bool = False

    # Module tuning knobs
    working_set_files: int = 3
    working_set_max_chars: int = 24000
    working_set_file_max_chars: int = 12000
    enable_supersede: bool = True
    enable_outlines: bool = True
    world_state_update_every: int = 4
    world_state_max_requirements: int = 6
    max_rules: int = 5
    max_hypotheses: int = 6
    max_distill_calls: int = 8
    loop_guard_min_steps_between_alerts: int = 3
    loop_guard_require_identical_slice: bool = True

    def to_rlm_config(self) -> RLMShaperConfig:
        return RLMShaperConfig(
            recent_k=self.recent_k,
            fresh_k=self.fresh_k,
            fresh_max_chars=self.fresh_max_chars,
            engage_chars=self.engage_chars,
            spill_chars=self.spill_chars,
            pin_adv_thresh=self.pin_adv_thresh,
            pin_inv_thresh=self.pin_inv_thresh,
            dead_end_thresh=self.dead_end_thresh,
            max_pins=self.max_pins,
            min_group_span=self.min_group_span,
            max_group_span=self.max_group_span,
            eager_score=self.eager_score,
            fold_every=self.fold_every,
            fold_model=self.fold_model,
        )


class LiveMemoryContext(RLMSqliteShapedContext):
    """Composable live-learning context manager combining L2 SQLite+FTS5 ``TraceStore``,
    ``TraceREPL``, selective Jev, TracePress ``lm_fold``, and pluggable ``MemoryModule`` layers.
    """

    name = "live_memory"

    def __init__(
        self,
        goal: str,
        scorer: StepScorerProtocol | None = None,
        config: LiveMemoryConfig | None = None,
        client: OpenAI | None = None,
        extra_modules: list[MemoryModule] | None = None,
        tracker: UsageTracker | None = None,
        arm_name: str | None = None,
        adapter: StepAdapter | None = None,
    ) -> None:
        self.live_cfg = config or LiveMemoryConfig()
        self.client = client
        self.adapter: StepAdapter = adapter or CompositeStepAdapter()
        if arm_name:
            self.name = arm_name

        super().__init__(
            goal=goal,
            scorer=scorer,
            config=self.live_cfg.to_rlm_config(),
            fold_client=client,
        )

        self.modules: list[MemoryModule] = []
        self._events: dict[int, StepEvent] = {}

        if self.live_cfg.enable_working_set:
            self.modules.append(
                WorkingSetModule(
                    max_files=self.live_cfg.working_set_files,
                    max_file_chars=self.live_cfg.working_set_file_max_chars,
                    max_total_chars=self.live_cfg.working_set_max_chars,
                    enable_supersede=self.live_cfg.enable_supersede,
                    enable_outlines=self.live_cfg.enable_outlines,
                    adapter=self.adapter,
                )
            )
        if self.live_cfg.enable_world_state:
            self.modules.append(
                WorldStateModule(
                    client=client,
                    model=self.live_cfg.fold_model,
                    update_every=self.live_cfg.world_state_update_every,
                    max_requirements=self.live_cfg.world_state_max_requirements,
                    adapter=self.adapter,
                )
            )
        if self.live_cfg.enable_failure_learning or self.live_cfg.enable_loop_guard:
            self.modules.append(
                FailureToRuleModule(
                    client=client,
                    model=self.live_cfg.fold_model,
                    max_rules=self.live_cfg.max_rules,
                    max_hypotheses=self.live_cfg.max_hypotheses,
                    enable_loop_guard=self.live_cfg.enable_loop_guard,
                    max_distill_calls=self.live_cfg.max_distill_calls,
                    min_steps_between_alerts=self.live_cfg.loop_guard_min_steps_between_alerts,
                    require_identical_slice=self.live_cfg.loop_guard_require_identical_slice,
                )
            )
        if extra_modules:
            self.modules.extend(extra_modules)

        for mod in self.modules:
            mod.on_init(goal, tracker=tracker)

    def get_module(self, name: str) -> MemoryModule | None:
        """Retrieve a registered module by ``name``, or ``None`` if absent."""
        for mod in self.modules:
            if mod.name == name:
                return mod
        return None

    def add_step(
        self,
        step_id: int,
        actor: str,
        action: str,
        observation: str,
        metadata: dict[str, Any] | None = None,
        tracker: UsageTracker | None = None,
    ) -> TraceStep:
        step = super().add_step(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            metadata=metadata,
            tracker=tracker,
        )
        event = self.adapter.parse(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            metadata=step.metadata,
            score=step.score,
        )
        self._events[step_id] = event
        for mod in self.modules:
            mod.on_step(event, self.store, self._steps, tracker=tracker)
        return step

    # --- Module hook dispatch helpers ---

    def _check_superseded(self, step: TraceStep) -> str | None:
        for mod in self.modules:
            notice = mod.is_superseded(step)
            if notice is not None:
                return notice
        return None

    def _check_dense_budget(self, step: TraceStep, idx: int, total: int) -> int | None:
        budgets: list[int] = []
        for mod in self.modules:
            b = mod.should_keep_dense(step, idx, total)
            if b is not None and b > 0:
                budgets.append(b)
        return max(budgets) if budgets else None

    def _check_format_decayed(self, step: TraceStep) -> str | None:
        for mod in self.modules:
            formatted = mod.format_decayed(step)
            if formatted is not None:
                return formatted
        return None

    def _collect_module_sections(self) -> tuple[list[str], list[str]]:
        collected: list[tuple[int, int, str]] = []
        order_idx = 0
        for mod in self.modules:
            for prio, text in mod.render_sections(self._steps, self.store):
                if text and text.strip():
                    collected.append((prio, order_idx, text.strip()))
                    order_idx += 1
        collected.sort(key=lambda x: (x[0], x[1]))
        top = [txt for prio, _, txt in collected if prio < 50]
        bottom = [txt for prio, _, txt in collected if prio >= 50]
        return top, bottom

    def _format_action(self, st: TraceStep, *, is_fresh: bool) -> str:
        act = st.action or ""
        if not is_fresh and len(act) > 1000:
            return (
                act[:600]
                + f"\n... [action truncated {len(act) - 800} chars; L2 step #{st.step_id}] ...\n"
                + act[-200:]
            )
        return act

    def _render_step_body(
        self,
        st: TraceStep,
        *,
        is_fresh: bool = False,
        idx: int = 0,
        total: int = 1,
    ) -> str:
        act_str = self._format_action(st, is_fresh=is_fresh)

        # 1. Superseding takes precedence: never keep stale re-read/pre-edit dumps in prompt
        superseded_notice = self._check_superseded(st)
        if superseded_notice is not None:
            return f"ACTION: {act_str}\n{superseded_notice}" if act_str else superseded_notice

        # 2. Dense budget (fresh tip or working-set LRU / custom module retention)
        dense_budget = self._check_dense_budget(st, idx, total)
        if is_fresh and dense_budget is not None:
            limit = max(self.cfg.fresh_max_chars, dense_budget)
        elif is_fresh:
            limit = self.cfg.fresh_max_chars
        elif dense_budget is not None:
            limit = dense_budget
        else:
            limit = self.cfg.spill_chars

        obs = st.observation or ""
        if len(obs) <= limit:
            if not is_fresh and act_str != (st.action or ""):
                return f"ACTION: {act_str}\nOBSERVATION: {obs}" if obs else f"ACTION: {act_str}"
            return st.raw_text

        # If explicitly kept dense (fresh or working-set), clip verbatim to budget rather than spilling
        if is_fresh or dense_budget is not None:
            head = int(limit * 0.70)
            tail = max(0, limit - head)
            omitted = len(obs) - limit
            clipped = (
                obs[:head]
                + f"\n... [clipped {omitted:,} chars; full L2: trace.obs({st.step_id})] ...\n"
                + (obs[-tail:] if tail > 0 else "")
            )
            return f"ACTION: {act_str}\nOBSERVATION: {clipped}" if act_str else clipped

        # 3. Decayed non-fresh step: let modules supply structural outline before default preview
        custom_decayed = self._check_format_decayed(st)
        if custom_decayed is not None:
            return custom_decayed

        prev = _structural_spill_preview(obs, st.step_id)
        return f"ACTION: {act_str}\n{prev}" if act_str else prev

    def render(self) -> str:
        n = len(self._steps)
        top_sections, bottom_sections = self._collect_module_sections()

        if n == 0:
            parts = list(top_sections)
            parts.append("(no steps yet; L2 SQLite+FTS5 `trace` is ready in python_repl)")
            parts.extend(bottom_sections)
            return "\n\n".join(parts)

        fresh_start = max(0, n - self.cfg.fresh_k)
        approx_size = sum(
            min(s.char_len, self.cfg.fresh_max_chars if i >= fresh_start else self.cfg.spill_chars)
            for i, s in enumerate(self._steps)
        )

        # Below watermark: render all steps with working-set dense retention, superseding, and outlines
        if not self.cfg.eager_score and approx_size < self.cfg.engage_chars:
            parts = list(top_sections)
            blocks = [
                f"=== WORKING CONTEXT ({n} steps; fresh tip & hot working set dense, older dumps decayed to L2 SQLite `trace`) ==="
            ]
            for i, st in enumerate(self._steps):
                body = self._render_step_body(st, is_fresh=(i >= fresh_start), idx=i, total=n)
                blocks.append(f"[Step #{st.step_id} | {st.actor}]\n{body}")
            parts.append("\n\n".join(blocks))
            parts.extend(bottom_sections)
            return "\n\n".join(parts)

        # Above watermark: full shaped layout + live-memory sections + hot older working-set retention
        tail_start = max(0, n - self.cfg.recent_k)
        older = self._steps[:tail_start]
        recent = self._steps[tail_start:]

        # Identify older steps kept dense by a module (e.g. WorkingSetModule hot files)
        hot_older: list[tuple[int, TraceStep]] = []
        hot_older_ids: set[int] = set()
        for idx, st in enumerate(older):
            if self._check_superseded(st) is None and self._check_dense_budget(st, idx, n) is not None:
                hot_older.append((idx, st))
                hot_older_ids.add(st.step_id)

        pin_candidates: list[tuple[float, int, TraceStep]] = []
        for idx, st in enumerate(older):
            if st.step_id in hot_older_ids:
                continue
            is_struct = st.step_id in self._structural_pin_ids
            sc = st.score
            is_high_adv = sc is not None and sc.advances_goal >= self.cfg.pin_adv_thresh and sc.is_dead_end < 0.78
            is_inv = sc is not None and sc.invalidates_prior >= self.cfg.pin_inv_thresh
            if is_struct or is_high_adv or is_inv:
                pin_candidates.append((self._pin_priority(st, n - 1, idx), idx, st))

        pin_candidates.sort(key=lambda x: x[0], reverse=True)
        selected_pins = sorted(pin_candidates[: self.cfg.max_pins], key=lambda x: x[1])
        pinned_ids = {st.step_id for _, _, st in selected_pins}

        parts = list(top_sections)

        if self._folded_state:
            parts.append(
                f"=== SEMANTIC STATE FOLD (TracePress lm_fold, steps #0..#{self._folded_up_to - 1}; verify any detail via trace.obs(k) / trace.fts(...)) ===\n"
                f"{self._folded_state}"
            )

        if selected_pins:
            pin_lines = ["=== PINNED FACTS & SCHEMA (full raw data in L2 SQLite `trace`) ==="]
            for _, _, st in selected_pins:
                if st.step_id in self._structural_pin_ids:
                    snippet = _clean_one_line(st.observation, 420)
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
                    pin_lines.append(
                        f"- [step #{st.step_id} | {' / '.join(tags)} | {st.actor}] {snippet} -> trace.step({st.step_id})"
                    )
            parts.append("\n".join(pin_lines))

        if hot_older:
            hot_blocks = ["=== HOT WORKING-SET FILES / RESOURCES (pinned dense from earlier turns) ==="]
            for idx, st in hot_older:
                body = self._render_step_body(st, is_fresh=False, idx=idx, total=n)
                hot_blocks.append(f"[Step #{st.step_id} | {st.actor}]\n{body}")
            parts.append("\n\n".join(hot_blocks))

        if older:
            hist_lines = [
                "=== COARSE HISTORY MAP (external L2 SQLite+FTS5: use python_repl `trace.fts(...)`, `trace.sql(...)`, `trace.span(a,b)`) ==="
            ]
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
                elif st.step_id in hot_older_ids:
                    flush_run()
                    hist_lines.append(f"- [step #{st.step_id} | HOT WORKING SET ABOVE | {st.actor}]")
                else:
                    run_buf.append(st)
            flush_run()
            parts.append("\n".join(hist_lines))

        recent_blocks = ["=== RECENT TURNS (fresh tip & hot working set dense; earlier dumps decayed to L2 `trace`) ==="]
        for offset, st in enumerate(recent):
            global_idx = tail_start + offset
            body = self._render_step_body(
                st,
                is_fresh=(global_idx >= fresh_start),
                idx=global_idx,
                total=n,
            )
            recent_blocks.append(f"[Step #{st.step_id} | {st.actor}]\n{body}")
        parts.append("\n\n".join(recent_blocks))
        parts.extend(bottom_sections)
        return "\n\n".join(parts)

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base["arm"] = self.name
        base["adapter"] = self.adapter.name
        base["modules"] = {mod.name: mod.stats() for mod in self.modules}
        return base
