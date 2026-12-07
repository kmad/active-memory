"""Composable arm presets and factory for domain-agnostic live-learning memory contexts."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from openai import OpenAI

from active_memory.live.context import LiveMemoryConfig, LiveMemoryContext
from active_memory.live.protocol import MemoryModule, StepAdapter
from active_memory.llm import UsageTracker
from active_memory.scorer import StepScorerProtocol

LIVE_PRESETS: dict[str, dict[str, Any]] = {
    "live_mem_a": {
        "enable_working_set": True,
        "enable_world_state": True,
        "enable_failure_learning": False,
        "enable_loop_guard": False,
    },
    "live_mem_b": {
        "enable_working_set": False,
        "enable_world_state": False,
        "enable_failure_learning": True,
        "enable_loop_guard": True,
        "max_rules": 5,
        "max_distill_calls": 8,
    },
    "live_mem_ab": {
        "enable_working_set": True,
        "enable_world_state": True,
        "enable_failure_learning": True,
        "enable_loop_guard": True,
        "max_rules": 5,
        "max_distill_calls": 8,
    },
}

_CONFIG_FIELDS = frozenset(f.name for f in fields(LiveMemoryConfig))


def is_live_arm(arm: str) -> bool:
    """Return True if ``arm`` is a registered live-memory preset."""
    return arm in LIVE_PRESETS


def build_live_context(
    arm: str,
    goal: str,
    scorer: StepScorerProtocol | None = None,
    client: OpenAI | None = None,
    overrides: dict[str, Any] | None = None,
    extra_modules: list[MemoryModule] | None = None,
    tracker: UsageTracker | None = None,
    adapter: StepAdapter | None = None,
) -> LiveMemoryContext:
    """Instantiate a configured ``LiveMemoryContext`` for a named preset arm."""
    if arm not in LIVE_PRESETS:
        raise ValueError(f"Unknown live memory arm: {arm!r} (valid: {sorted(LIVE_PRESETS.keys())})")

    merged: dict[str, Any] = dict(LIVE_PRESETS[arm])
    if overrides:
        for k, v in overrides.items():
            if k not in _CONFIG_FIELDS:
                raise ValueError(f"Unknown LiveMemoryConfig override field: {k!r}")
            merged[k] = v

    cfg = LiveMemoryConfig(**merged)
    return LiveMemoryContext(
        goal=goal,
        scorer=scorer,
        config=cfg,
        client=client,
        extra_modules=extra_modules,
        tracker=tracker,
        arm_name=arm,
        adapter=adapter,
    )
