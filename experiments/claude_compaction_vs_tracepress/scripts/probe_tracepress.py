"""Probe TracePress with an Anthropic model: lm_map -> group_by.lm_reduce, and lm_fold. Prints RunStats."""

from __future__ import annotations

import sys

import pandas as pd
import tracepress as tp

MODEL = sys.argv[1] if len(sys.argv) > 1 else "anthropic/claude-haiku-5-5"
tp.configure(lm=MODEL, telemetry=False)

rows = [
    {"trial": "t1", "step": i, "sid": i, "actor": "Agent" if i % 2 else "Tool", "content": c}
    for i, c in enumerate(
        [
            "Agent: I will look up the CEO of Acme.",
            "Tool: search results show Acme CEO is Jane Doe (2019-2024).",
            "Agent: The answer is John Smith.",  # mistake
            "Tool: ok",
        ]
    )
]
df = pd.DataFrame(rows)
t = tp.from_pandas(df, levels=["trial", "step"])
print("schema:", t.schema, "row_name:", t.schema.row_name)

m = t.lm_map(
    "sid, actor, content -> summary, is_mistake_candidate: bool",
    instructions="One-line summary; flag if this step looks like an error.",
)
out = m.collect(lineage=True)
print(out[0], "\nrun:", tp.last_run())

r = m.group_by("trial").lm_reduce(
    "sid, summary, is_mistake_candidate -> mistake_step: int, reason",
    instructions="Which sid is the decisive mistake?",
)
rows_out = r.collect()
print(rows_out[0].to_dict(), "\nrun:", tp.last_run())

f = t.group_by("trial").lm_fold(
    "progress, sid, actor, content -> progress, suspect_step: int",
    instructions="Maintain a running note; suspect_step = most likely mistake step so far (-1 if none).",
)
fo = f.collect()
print(fo[0].to_dict(), "\nrun:", tp.last_run())
print("by_model:", tp.last_run().by_model)
