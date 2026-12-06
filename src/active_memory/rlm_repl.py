"""Persistent RLM Python REPL bound to external L2 TraceStore (with auto-echo last expression)."""

from __future__ import annotations

import ast
import io
import json
import math
import re
import traceback
from contextlib import redirect_stdout
from typing import Any

from active_memory.store import TraceStore


class TraceREPL:
    """Lightweight persistent Python REPL exposing L2 TraceStore (`trace`) outside the prompt."""

    def __init__(self, store: TraceStore, extra_globals: dict[str, Any] | None = None, max_out_chars: int = 3200) -> None:
        self.store = store
        self.max_out_chars = max_out_chars
        self.ns: dict[str, Any] = {
            "__builtins__": __builtins__,
            "trace": store,
            "re": re,
            "json": json,
            "math": math,
        }
        if extra_globals:
            self.ns.update(extra_globals)
        self.calls: int = 0

    def run(self, code: str) -> str:
        """Execute Python code in the persistent namespace; auto-echoes last expression."""
        self.calls += 1
        buf = io.StringIO()
        try:
            tree = ast.parse(code, mode="exec")
            last_expr_val = None
            has_last_expr = False
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_node = tree.body.pop()
                has_last_expr = True
                expr_code = compile(ast.Expression(last_node.value), "<repl>", "eval")
            exec_code = compile(tree, "<repl>", "exec")
            with redirect_stdout(buf):
                exec(exec_code, self.ns)
                if has_last_expr:
                    last_expr_val = eval(expr_code, self.ns)
            out = buf.getvalue()
            if has_last_expr and last_expr_val is not None:
                val_str = last_expr_val if isinstance(last_expr_val, str) else repr(last_expr_val)
                out = (out + ("\n" if out and not out.endswith("\n") else "") + val_str)
            if not out.strip():
                out = "(ok, no output)"
        except Exception:
            out = buf.getvalue() + "\n" + traceback.format_exc(limit=3)
        out = out.strip()
        if len(out) > self.max_out_chars:
            half = self.max_out_chars // 2
            out = out[:half] + f"\n... [REPL output truncated {len(out) - self.max_out_chars} chars; slice in Python] ...\n" + out[-half:]
        return out
