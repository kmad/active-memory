"""Probe the live Anthropic API for model IDs + both compaction beta modes.

Writes results/api_probe.json. Costs a few cents.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import anthropic

OUT = Path(__file__).resolve().parents[1] / "results" / "api_probe.json"
CANDIDATES = [
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-sonnet-4-6",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    "claude-opus-4-6",
]

client = anthropic.Anthropic()
report: dict = {"anthropic_sdk": anthropic.__version__, "models": {}, "ondemand": {}, "threshold": {}}


def err(e: Exception) -> str:
    return f"{type(e).__name__}: {str(e)[:400]}"


# 1. which models respond
for m in CANDIDATES:
    try:
        r = client.messages.create(model=m, max_tokens=16, messages=[{"role": "user", "content": "Say OK"}])
        report["models"][m] = {"ok": True, "text": r.content[0].text, "usage": r.usage.model_dump()}
    except Exception as e:  # noqa: BLE001
        report["models"][m] = {"ok": False, "error": err(e)}
    print("model", m, report["models"][m].get("ok"), report["models"][m].get("error", ""), flush=True)

working = [m for m, v in report["models"].items() if v["ok"]]
report["working_models"] = working
if not working:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print("NO WORKING MODELS")
    sys.exit(1)
model = working[0]
report["probe_model"] = model

# a medium-length conversation to compact
filler = "\n".join(f"Record {i}: account ACC-{1000 + i} balance {i * 37 % 991} status {'open' if i % 3 else 'closed'}" for i in range(60))
messages = [
    {"role": "user", "content": "We are auditing accounts. Remember: the TARGET account is ACC-1042 and the secret code is PLUM-7731.\n" + filler},
    {"role": "assistant", "content": "Noted. Target is ACC-1042, code PLUM-7731."},
    {"role": "user", "content": "More data:\n" + filler},
    {"role": "assistant", "content": "Received."},
    {"role": "user", "content": "Now compact."},
]

# 2. on-demand compaction
try:
    r = client.beta.messages.create(
        betas=["compact-2026-09-04"],
        model=model,
        max_tokens=2048,
        messages=messages,
        compaction={"type": "summarize"},
    )
    blocks = [b.model_dump() for b in r.content]
    report["ondemand"]["first_call"] = {
        "stop_reason": r.stop_reason,
        "blocks": [{k: (v[:200] if isinstance(v, str) else v) for k, v in b.items()} for b in blocks],
        "usage": r.usage.model_dump(),
    }
    print("ondemand stop_reason", r.stop_reason, [b["type"] for b in blocks], flush=True)
    # replay variants for the follow-up turn
    variants = {
        "blocks_as_assistant_message_then_user": [
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": "What is the secret code and target account?"},
        ],
        "blocks_at_front_of_user_message": [
            {"role": "user", "content": blocks + [{"type": "text", "text": "What is the secret code and target account?"}]},
        ],
    }
    for name, msgs in variants.items():
        try:
            r2 = client.beta.messages.create(betas=["compact-2026-09-04"], model=model, max_tokens=200, messages=msgs)
            report["ondemand"][name] = {"ok": True, "text": r2.content[0].text if r2.content else None, "usage": r2.usage.model_dump()}
        except Exception as e:  # noqa: BLE001
            report["ondemand"][name] = {"ok": False, "error": err(e)}
        print("ondemand variant", name, report["ondemand"][name].get("ok"), report["ondemand"][name].get("error", ""), flush=True)
except Exception as e:  # noqa: BLE001
    report["ondemand"]["error"] = err(e)
    print("ondemand error", err(e), flush=True)

# 3. threshold compaction accepted?
try:
    r = client.beta.messages.create(
        betas=["compact-2026-01-12"],
        model=model,
        max_tokens=64,
        messages=[{"role": "user", "content": "Say OK"}],
        context_management={"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 50000}}]},
    )
    report["threshold"]["min_trigger_50000"] = {"ok": True, "usage": r.usage.model_dump(), "stop_reason": r.stop_reason}
except Exception as e:  # noqa: BLE001
    report["threshold"]["min_trigger_50000"] = {"ok": False, "error": err(e)}
print("threshold 50000", report["threshold"]["min_trigger_50000"].get("ok"), report["threshold"]["min_trigger_50000"].get("error", ""), flush=True)

try:
    client.beta.messages.create(
        betas=["compact-2026-01-12"],
        model=model,
        max_tokens=16,
        messages=[{"role": "user", "content": "Say OK"}],
        context_management={"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 5000}}]},
    )
    report["threshold"]["trigger_5000"] = {"ok": True}
except Exception as e:  # noqa: BLE001
    report["threshold"]["trigger_5000"] = {"ok": False, "error": err(e)}
print("threshold 5000", report["threshold"]["trigger_5000"], flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=2, default=str))
print("wrote", OUT)
