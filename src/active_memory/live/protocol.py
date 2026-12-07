"""Composable plugin protocol for domain-agnostic live-learning working-context memory modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from active_memory.llm import UsageTracker
from active_memory.store import StepScore, TraceStep, TraceStore

_CMD_TO_EVENT_KIND: dict[str, str] = {
    "file_read": "read",
    "file_write": "write",
    "test_verify": "verify",
    "build_install": "install_build",
    "inspect_env": "inspect",
    "other": "other",
}

_EVENT_TO_CMD_KIND: dict[str, str] = {v: k for k, v in _CMD_TO_EVENT_KIND.items()}


@dataclass(frozen=True)
class ResourceRef:
    """Domain-agnostic reference to an external resource accessed or mutated by a step."""

    kind: str  # "file", "url", "log", "table", "query", "artifact", etc.
    uri: str  # normalized resource identifier: file path, canonical URL, log name, table name, etc.
    slice_key: str = "full"  # "full", "lines:1-240", "head:80", "query:<hash>", etc.
    op: str = "read"  # "read" | "write"


@dataclass
class StepEvent:
    """Structured deterministic analysis of a single execution step."""

    step_id: int
    actor: str
    action: str
    observation: str
    exit_code: int | None = None
    is_error: bool = False
    command_kind: str = "other"
    event_kind: str = "other"
    resources: list[ResourceRef] = field(default_factory=list)
    read_files: list[str] = field(default_factory=list)
    edited_files: list[str] = field(default_factory=list)
    hazards: list[str] = field(default_factory=list)
    reasoning: str = ""
    score: StepScore | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Keep event_kind and legacy command_kind synchronized when only one is supplied.
        if self.event_kind == "other" and self.command_kind != "other":
            self.event_kind = _CMD_TO_EVENT_KIND.get(self.command_kind, "other")
        elif self.command_kind == "other" and self.event_kind != "other":
            self.command_kind = _EVENT_TO_CMD_KIND.get(self.event_kind, "other")

        # Keep read_files / edited_files and file ResourceRefs synchronized for backward compat.
        if self.resources:
            for res in self.resources:
                if res.kind != "file":
                    continue
                if res.op == "write":
                    if res.uri not in self.edited_files:
                        self.edited_files.append(res.uri)
                elif res.op == "read":
                    if res.uri not in self.read_files:
                        self.read_files.append(res.uri)
        elif self.read_files or self.edited_files:
            raw_slices = self.metadata.get("read_slices") or []
            seen_reads: set[tuple[str, str]] = set()
            for p, sk in raw_slices:
                key = (str(p), str(sk))
                if key not in seen_reads:
                    seen_reads.add(key)
                    self.resources.append(ResourceRef(kind="file", uri=key[0], slice_key=key[1], op="read"))
            read_uris = {p for p, _ in seen_reads}
            for p in self.read_files:
                if p not in read_uris:
                    self.resources.append(ResourceRef(kind="file", uri=p, slice_key="full", op="read"))
            for p in self.edited_files:
                self.resources.append(ResourceRef(kind="file", uri=p, slice_key="full", op="write"))


class StepAdapter:
    """Pluggable domain adapter translating raw agent steps into domain-agnostic ``StepEvent``s."""

    name: str = "generic"

    def parse(
        self,
        step_id: int,
        actor: str,
        action: str,
        observation: str,
        metadata: dict[str, Any] | None = None,
        score: StepScore | None = None,
    ) -> StepEvent:
        """Deterministically parse a raw step into a structured ``StepEvent``."""
        return StepEvent(
            step_id=step_id,
            actor=actor,
            action=action,
            observation=observation,
            score=score,
            metadata=dict(metadata or {}),
        )

    def compress_decayed(
        self,
        text: str,
        resource: ResourceRef | None = None,
        max_chars: int = 1200,
    ) -> str | None:
        """Return a compact structural representation for a decayed observation, or ``None``."""
        return None

    def clears_hazard(self, hazard_key: str, event: StepEvent) -> bool:
        """Return True if a clean ``event`` resolves the active hazard ``hazard_key``."""
        return False


class MemoryModule:
    """Base class for composable live-memory plugins with no-op default hooks.

    Subclasses override only the hooks they need. Future techniques (proactive
    retrieval, branch pruning, epoch packing, sub-agent probes) can be plugged
    into ``LiveMemoryContext`` without modifying core shaping logic.
    """

    name: str = "base"

    def on_init(self, goal: str, tracker: UsageTracker | None = None) -> None:
        """Called once when the episode starts with the live task goal."""

    def on_step(
        self,
        event: StepEvent,
        store: TraceStore,
        steps: list[TraceStep],
        tracker: UsageTracker | None = None,
    ) -> None:
        """Called synchronously after every step is appended to the trace."""

    def should_keep_dense(self, step: TraceStep, idx: int, total: int) -> int | None:
        """Return custom max char budget to keep ``step`` dense, or ``None`` to defer."""
        return None

    def is_superseded(self, step: TraceStep) -> str | None:
        """Return a 1-line superseding notice if ``step`` has been replaced, else ``None``."""
        return None

    def format_decayed(self, step: TraceStep) -> str | None:
        """Return a custom decayed representation (e.g. structural outline), else ``None``."""
        return None

    def render_sections(
        self,
        steps: list[TraceStep],
        store: TraceStore,
    ) -> list[tuple[int, str]]:
        """Return ``(priority, section_text)`` pairs; lower priority renders earlier."""
        return []

    def stats(self) -> dict[str, Any]:
        """Return JSON-serializable telemetry for this module."""
        return {}
