"""Anthropic / OpenRouter Messages API wrapper supporting raw calls and native Claude compaction.

Verified live on OpenRouter (2026-12-08):
  * Client      : anthropic.Anthropic(base_url="https://openrouter.ai/api", auth_token=OPENROUTER_API_KEY)
                  (do NOT pass api_key= alongside auth_token=; anthropic==2.18 raises ValueError).
  * Threshold   : beta `compact-2026-01-12`, `context_management={"edits":[{"type":"compact_20260112",
                  "trigger":{"type":"input_tokens","value":N}}]}`; N >= 50000 (forwarded end-to-end by OpenRouter,
                  returning real `compaction` blocks, `usage.iterations`, and exact `usage.cost`).
  * On-demand   : beta `compact-2026-09-04` works on direct Anthropic (`provider="anthropic"`),
                  NOT forwarded by OpenRouter (OpenRouter strips `compaction`).
  * Thinking    : OpenRouter enables thinking by default on Claude 5.5; default `max_tokens=4096` prevents truncation.
"""

from __future__ import annotations

import json
import os
from typing import Any

import anthropic

from ccvt.config import UsageLedger

BETA_ONDEMAND = "compact-2026-09-04"
BETA_THRESHOLD = "compact-2026-01-12"
THRESHOLD_MIN = 50_000
OPENROUTER_BASE_URL = "https://openrouter.ai/api"


def block_to_dict(b: Any) -> dict[str, Any]:
    return b if isinstance(b, dict) else b.model_dump()


def content_to_dicts(content: Any) -> Any:
    if isinstance(content, list):
        return [block_to_dict(b) for b in content]
    return content


def jsonable(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"role": m["role"], "content": content_to_dicts(m["content"])} for m in messages]


def has_compaction_block(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        c = m["content"]
        if isinstance(c, list) and any(block_to_dict(b).get("type") == "compaction" for b in c):
            return True
    return False


def messages_chars(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(jsonable(messages), default=str))


_CACHEABLE_BLOCK_TYPES = frozenset({"text", "tool_result"})
_EPHEMERAL = {"type": "ephemeral"}


def _tag_message_last_cacheable_block(msg: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow-copied message with ephemeral cache_control on its last cacheable block."""
    content = msg.get("content")
    if isinstance(content, str):
        if not content:
            return dict(msg)
        return {
            "role": msg["role"],
            "content": [{"type": "text", "text": content, "cache_control": dict(_EPHEMERAL)}],
        }
    if isinstance(content, list) and content:
        blocks = [dict(block_to_dict(b)) for b in content]
        for idx in range(len(blocks) - 1, -1, -1):
            btype = blocks[idx].get("type")
            if btype in _CACHEABLE_BLOCK_TYPES:
                # Anthropic rejects cache_control on empty text blocks.
                if btype == "text" and not blocks[idx].get("text"):
                    continue
                blocks[idx] = {**blocks[idx], "cache_control": dict(_EPHEMERAL)}
                return {"role": msg["role"], "content": blocks}
    return dict(msg)


def apply_prompt_cache_breakpoints(
    system: str | list[dict[str, Any]],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str | list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Return non-mutating copies with up to 4 Anthropic ephemeral cache breakpoints.

    Layout (identical across native compaction and TracePress):
      1. System prompt (if non-empty)
      2. Last tool definition (if tools present)
      3. Immutable epoch boundary inside messages[0] (when messages[0] has >=2 text blocks and len(messages) > 1)
      4. Last user message (rolling conversation prefix cache)
    """
    # 1. System prompt
    cached_system: str | list[dict[str, Any]] = system
    if isinstance(system, str) and system:
        cached_system = [{"type": "text", "text": system, "cache_control": dict(_EPHEMERAL)}]
    elif isinstance(system, list) and system:
        sblocks = [dict(block_to_dict(b)) for b in system]
        for idx in range(len(sblocks) - 1, -1, -1):
            if sblocks[idx].get("type") == "text" and sblocks[idx].get("text"):
                sblocks[idx] = {**sblocks[idx], "cache_control": dict(_EPHEMERAL)}
                break
        cached_system = sblocks

    # 2. Last tool definition
    cached_tools: list[dict[str, Any]] | None = tools
    if tools:
        cached_tools = [dict(t) for t in tools]
        cached_tools[-1] = {**cached_tools[-1], "cache_control": dict(_EPHEMERAL)}

    # 3 & 4. Messages (never mutate caller's list)
    cached_messages = [dict(m) for m in messages]
    if not cached_messages:
        return cached_system, cached_messages, cached_tools

    # Find last user message index for rolling prefix cache
    last_user_idx: int | None = None
    for idx in range(len(cached_messages) - 1, -1, -1):
        if cached_messages[idx].get("role") == "user":
            last_user_idx = idx
            break

    # Optional epoch boundary breakpoint on messages[0] when it holds multiple immutable text blocks
    m0 = cached_messages[0]
    m0_content = m0.get("content")
    if (
        len(cached_messages) > 1
        and last_user_idx != 0
        and isinstance(m0_content, list)
        and len(m0_content) >= 2
    ):
        cached_messages[0] = _tag_message_last_cacheable_block(m0)

    if last_user_idx is not None:
        cached_messages[last_user_idx] = _tag_message_last_cacheable_block(cached_messages[last_user_idx])

    return cached_system, cached_messages, cached_tools


def _iteration_total_input_tokens(obj: Any) -> int:
    return (
        int(getattr(obj, "input_tokens", 0) or 0)
        + int(getattr(obj, "cache_read_input_tokens", 0) or 0)
        + int(getattr(obj, "cache_creation_input_tokens", 0) or 0)
    )


def normalize_model(model: str, provider: str) -> str:
    if provider == "openrouter":
        if "/" in model:
            return model
        # Convert hyphenated Anthropic ids like claude-sonnet-5-5 -> anthropic/claude-sonnet-5.5
        if model.endswith(("-5-5", "-4-6", "-4-5")):
            model = model[:-4] + "-" + model[-3] + "." + model[-1]
        return f"anthropic/{model}"
    return model.split("/")[-1]


class ClaudeRunner:
    def __init__(
        self,
        model: str = "anthropic/claude-sonnet-5.5",
        *,
        provider: str = "openrouter",
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.provider = provider
        self.model = normalize_model(model, provider)
        if client is not None:
            self.client = client
        elif provider == "openrouter":
            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise RuntimeError("OPENROUTER_API_KEY is not set.")
            self.client = anthropic.Anthropic(
                base_url=OPENROUTER_BASE_URL,
                auth_token=key,
                max_retries=6,
                timeout=300.0,
            )
        elif provider == "anthropic":
            self.client = anthropic.Anthropic(max_retries=6, timeout=300.0)
        else:
            raise ValueError(f"Unknown provider: {provider!r}")
        self.last_message_input_tokens: int = 0

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        ledger: UsageLedger,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        threshold_tokens: int | None = None,
        enable_prompt_cache: bool = False,
    ) -> Any:
        req_system: str | list[dict[str, Any]] = system
        req_messages = messages
        req_tools = tools
        if enable_prompt_cache:
            req_system, req_messages, req_tools = apply_prompt_cache_breakpoints(system, messages, tools)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": req_system,
            "messages": req_messages,
        }
        if req_tools:
            kwargs["tools"] = req_tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        if threshold_tokens is not None:
            if threshold_tokens < THRESHOLD_MIN:
                raise ValueError(f"threshold compaction needs trigger >= {THRESHOLD_MIN}")
            resp = self.client.beta.messages.create(
                betas=[BETA_THRESHOLD],
                context_management={
                    "edits": [
                        {
                            "type": "compact_20260112",
                            "trigger": {"type": "input_tokens", "value": threshold_tokens},
                        }
                    ]
                },
                **kwargs,
            )
        elif has_compaction_block(messages):
            resp = self.client.beta.messages.create(betas=[BETA_ONDEMAND], **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)

        if ledger.add_usage(self.model, resp.usage):
            ledger.compaction_events += 1
        # Track the most recent main-message total input size (including cached prompt tokens)
        iterations = getattr(resp.usage, "iterations", None)
        if iterations:
            msg_its = [it for it in iterations if getattr(it, "type", "message") == "message"]
            if msg_its:
                self.last_message_input_tokens = _iteration_total_input_tokens(msg_its[-1])
            else:
                self.last_message_input_tokens = _iteration_total_input_tokens(resp.usage)
        else:
            self.last_message_input_tokens = _iteration_total_input_tokens(resp.usage)
        return resp

    def compact(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        ledger: UsageLedger,
        tools: list[dict[str, Any]] | None = None,
        instructions: str | None = None,
        max_tokens: int = 4096,
    ) -> list[dict[str, Any]]:
        """Direct Anthropic on-demand compaction (`compact-2026-09-04`). Not supported on OpenRouter."""
        if self.provider == "openrouter":
            raise RuntimeError(
                "On-demand compaction (compact-2026-09-04) is not forwarded by OpenRouter; "
                "use threshold_tokens >= 50000 (compact-2026-01-12)."
            )
        comp: dict[str, Any] = {"type": "summarize"}
        if instructions:
            comp["instructions"] = instructions
        kwargs: dict[str, Any] = {
            "betas": [BETA_ONDEMAND],
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "compaction": comp,
        }
        if tools:
            kwargs["tools"] = tools
        resp = self.client.beta.messages.create(**kwargs)
        ledger.add_usage(self.model, resp.usage, force_compaction=True)
        ledger.compaction_events += 1
        blocks = [block_to_dict(b) for b in resp.content if getattr(b, "type", None) == "compaction"]
        if not blocks:
            raise RuntimeError(f"compaction returned no compaction block (stop_reason={resp.stop_reason})")
        return blocks


def split_turns(messages: list[dict[str, Any]], keep_turns: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a tool-use conversation at a complete-turn boundary so no tool_result is orphaned."""
    n_pairs = (len(messages) - 1) // 2
    keep = max(0, min(keep_turns, n_pairs))
    cut = 1 + 2 * (n_pairs - keep)
    return messages[:cut], messages[cut:]


def choose_keep_turns(
    messages: list[dict[str, Any]],
    max_keep_turns: int,
    trigger_tokens: int,
    *,
    max_tail_fraction: float = 0.45,
) -> int:
    """Pick largest k in [0..max_keep_turns] whose kept tail stays below max_tail_fraction * trigger_tokens.

    Preserves the fresh tip when small (coding edits/test output), while compacting giant observations in
    one shot instead of leaving them in the tail and causing back-to-back double compactions.
    """
    n_pairs = (len(messages) - 1) // 2
    budget_chars = int(trigger_tokens * max_tail_fraction * 3.5)
    for k in range(min(max_keep_turns, n_pairs), 0, -1):
        _, tail = split_turns(messages, k)
        if messages_chars(tail) <= budget_chars:
            return k
    return 0


def rebuild_with_compaction(
    blocks: list[dict[str, Any]], note: str, tail: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    first = {"role": "user", "content": list(blocks) + [{"type": "text", "text": note}]}
    return [first] + tail
