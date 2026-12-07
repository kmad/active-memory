"""Modular domain-agnostic live-learning memory package for Active Memory."""

from active_memory.live.adapters import (
    CompositeStepAdapter,
    GenericToolAdapter,
    ShellStepAdapter,
)
from active_memory.live.context import LiveMemoryConfig, LiveMemoryContext
from active_memory.live.live_learning import FailureToRuleModule, Hypothesis, LearnedRule
from active_memory.live.parser import (
    analyze_step,
    detect_hazards,
    extract_file_slices,
    extract_structural_outline,
    parse_exit_code,
)
from active_memory.live.protocol import MemoryModule, ResourceRef, StepAdapter, StepEvent
from active_memory.live.registry import LIVE_PRESETS, build_live_context, is_live_arm
from active_memory.live.world_state import RequirementItem, WorkingSetModule, WorldStateModule

__all__ = [
    "LIVE_PRESETS",
    "CompositeStepAdapter",
    "FailureToRuleModule",
    "GenericToolAdapter",
    "Hypothesis",
    "LearnedRule",
    "LiveMemoryConfig",
    "LiveMemoryContext",
    "MemoryModule",
    "RequirementItem",
    "ResourceRef",
    "ShellStepAdapter",
    "StepAdapter",
    "StepEvent",
    "WorkingSetModule",
    "WorldStateModule",
    "analyze_step",
    "build_live_context",
    "detect_hazards",
    "extract_file_slices",
    "extract_structural_outline",
    "is_live_arm",
    "parse_exit_code",
]
