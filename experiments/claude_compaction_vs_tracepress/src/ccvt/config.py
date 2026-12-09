"""Pricing + unified token/cost ledger shared by every arm (OpenRouter + direct Anthropic)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# USD per 1M tokens (input, output). OpenRouter live prices verified 2026-12-08;
# when OpenRouter returns exact `usage.cost`, we prefer that over list-price estimation.
ANTHROPIC_PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5.5": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5.5": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5.5": (0.10, 0.50),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-4.6": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-4.6": (3.0, 15.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4.5": (1.0, 5.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
CACHE_READ_MULT = 0.10
CACHE_WRITE_MULT = 1.25


def price_for(model: str) -> tuple[float, float]:
    name = model.split("/")[-1].split(":")[-1]
    return ANTHROPIC_PRICING.get(name, (2.0, 10.0))


def estimate_tokens(obj: Any) -> int:
    """Cheap chars/3.5 heuristic used to trigger matched-budget compaction without an extra API call."""
    return int(len(str(obj)) / 3.5)


def _est_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read: int = 0,
    cache_creation: int = 0,
) -> float:
    p_in, p_out = price_for(model)
    return (
        input_tokens * p_in
        + output_tokens * p_out
        + cache_read * p_in * CACHE_READ_MULT
        + cache_creation * p_in * CACHE_WRITE_MULT
    ) / 1e6


@dataclass
class UsageLedger:
    """Separates the agent's own calls (main_*) from context-management overhead (compact_*).

    `compact_*` covers: Anthropic compaction iterations, and every TracePress lm_map / lm_reduce / lm_fold call.
    """

    main_calls: int = 0
    main_input_tokens: int = 0
    main_output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    main_cost_usd: float = 0.0
    compact_calls: int = 0
    compact_input_tokens: int = 0
    compact_output_tokens: int = 0
    compact_cost_usd: float = 0.0
    compaction_events: int = 0

    def add(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        *,
        compaction: bool = False,
        cache_read: int = 0,
        cache_creation: int = 0,
        cost_override: float | None = None,
    ) -> None:
        cost = (
            cost_override
            if cost_override is not None
            else _est_cost(model, input_tokens, output_tokens, cache_read, cache_creation)
        )
        if compaction:
            self.compact_calls += 1
            self.compact_input_tokens += input_tokens + cache_read + cache_creation
            self.compact_output_tokens += output_tokens
            self.compact_cost_usd += cost
        else:
            self.main_calls += 1
            self.main_input_tokens += input_tokens + cache_read + cache_creation
            self.main_output_tokens += output_tokens
            self.cache_read_tokens += cache_read
            self.cache_creation_tokens += cache_creation
            self.main_cost_usd += cost

    def add_usage(self, model: str, usage: Any, *, force_compaction: bool = False) -> bool:
        """Record an Anthropic/OpenRouter `usage` object, splitting `usage.iterations` into compaction vs message.

        Prefers exact OpenRouter `usage.cost` when present (distributing proportionally across iterations).
        Returns True if a compaction iteration was present.
        """
        saw_compaction = False
        raw_cost = getattr(usage, "cost", None)
        reported_cost = float(raw_cost) if isinstance(raw_cost, (int, float)) and raw_cost > 0 else None
        iterations = getattr(usage, "iterations", None)
        if iterations:
            est_costs = []
            items = []
            for it in iterations:
                itype = getattr(it, "type", "message")
                is_c = force_compaction or itype == "compaction"
                saw_compaction = saw_compaction or itype == "compaction"
                in_t = getattr(it, "input_tokens", 0) or 0
                out_t = getattr(it, "output_tokens", 0) or 0
                cr = getattr(it, "cache_read_input_tokens", 0) or 0
                cc = getattr(it, "cache_creation_input_tokens", 0) or 0
                items.append((is_c, in_t, out_t, cr, cc))
                est_costs.append(_est_cost(model, in_t, out_t, cr, cc))
            est_sum = sum(est_costs)
            for (is_c, in_t, out_t, cr, cc), ec in zip(items, est_costs):
                if reported_cost is not None:
                    share = (reported_cost * (ec / est_sum)) if est_sum > 0 else (reported_cost / len(items))
                else:
                    share = None
                self.add(
                    model,
                    in_t,
                    out_t,
                    compaction=is_c,
                    cache_read=cr,
                    cache_creation=cc,
                    cost_override=share,
                )
        else:
            self.add(
                model,
                getattr(usage, "input_tokens", 0) or 0,
                getattr(usage, "output_tokens", 0) or 0,
                compaction=force_compaction,
                cache_read=getattr(usage, "cache_read_input_tokens", 0) or 0,
                cache_creation=getattr(usage, "cache_creation_input_tokens", 0) or 0,
                cost_override=reported_cost,
            )
        return saw_compaction

    # ---- aggregates ----
    @property
    def total_input_tokens(self) -> int:
        return self.main_input_tokens + self.compact_input_tokens

    @property
    def total_output_tokens(self) -> int:
        return self.main_output_tokens + self.compact_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return self.main_cost_usd + self.compact_cost_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "main_calls": self.main_calls,
            "main_input_tokens": self.main_input_tokens,
            "main_output_tokens": self.main_output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "main_cost_usd": round(self.main_cost_usd, 6),
            "compact_calls": self.compact_calls,
            "compact_input_tokens": self.compact_input_tokens,
            "compact_output_tokens": self.compact_output_tokens,
            "compact_cost_usd": round(self.compact_cost_usd, 6),
            "compaction_events": self.compaction_events,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
        }
