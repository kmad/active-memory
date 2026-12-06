"""Immutable L2 TraceStore with SQLite + FTS5, queryable score columns, and TracePress lineage groups."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepScore:
    advances_goal: float
    is_dead_end: float
    invalidates_prior: float
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "advances_goal": round(self.advances_goal, 4),
            "is_dead_end": round(self.is_dead_end, 4),
            "invalidates_prior": round(self.invalidates_prior, 4),
        }


@dataclass
class TraceStep:
    step_id: int
    actor: str
    action: str
    observation: str
    score: StepScore | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def raw_text(self) -> str:
        parts = []
        if self.action:
            parts.append(f"ACTION: {self.action}")
        if self.observation:
            parts.append(f"OBSERVATION: {self.observation}")
        return "\n".join(parts) if parts else ""

    @property
    def char_len(self) -> int:
        return len(self.action) + len(self.observation)


@dataclass
class LineageGroup:
    group_id: str
    step_ids: list[int]
    kind: str  # "dead_end_span", "coarse_span", "fold"
    summary: str


class TraceStore:
    """Append-only L2 store for raw (action_t, observation_t) steps, SQLite+FTS5, and lineage groups."""

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE steps (
                step_id INTEGER PRIMARY KEY,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                observation TEXT NOT NULL,
                char_len INTEGER NOT NULL,
                advances_goal REAL,
                is_dead_end REAL,
                invalidates_prior REAL,
                score_json TEXT,
                meta_json TEXT
            )
            """
        )
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE steps_fts USING fts5(
                step_id UNINDEXED,
                actor,
                action,
                observation
            )
            """
        )
        self.steps: dict[int, TraceStep] = {}
        self.ordered_ids: list[int] = []
        self.groups: dict[str, LineageGroup] = {}
        self.drill_downs: list[dict[str, Any]] = []

    def append(self, step: TraceStep) -> None:
        if step.step_id in self.steps:
            raise ValueError(f"Duplicate step_id {step.step_id} in immutable TraceStore")
        self.steps[step.step_id] = step
        self.ordered_ids.append(step.step_id)
        sc = step.score
        self._conn.execute(
            """
            INSERT INTO steps (
                step_id, actor, action, observation, char_len,
                advances_goal, is_dead_end, invalidates_prior, score_json, meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                step.step_id,
                step.actor,
                step.action,
                step.observation,
                step.char_len,
                sc.advances_goal if sc else None,
                sc.is_dead_end if sc else None,
                sc.invalidates_prior if sc else None,
                json.dumps(sc.to_dict()) if sc else None,
                json.dumps(step.metadata),
            ),
        )
        self._conn.execute(
            "INSERT INTO steps_fts (step_id, actor, action, observation) VALUES (?, ?, ?, ?)",
            (step.step_id, step.actor, step.action, step.observation),
        )
        self._conn.commit()

    def update_score(self, step_id: int, score: StepScore) -> None:
        """Attach a deferred/eviction-time Jev score to an existing immutable L2 step."""
        st = self.steps.get(step_id)
        if st is None:
            return
        st.score = score
        self._conn.execute(
            """
            UPDATE steps
            SET advances_goal = ?, is_dead_end = ?, invalidates_prior = ?, score_json = ?
            WHERE step_id = ?
            """,
            (
                score.advances_goal,
                score.is_dead_end,
                score.invalidates_prior,
                json.dumps(score.to_dict()),
                step_id,
            ),
        )
        self._conn.commit()

    def register_group(self, group: LineageGroup) -> None:
        self.groups[group.group_id] = group

    # --- Tool & RLM Query API ---

    def drill_down(self, step_id: int, max_chars: int = 4000) -> str:
        """Return verbatim L2 step content for a given step_id."""
        self.drill_downs.append({"kind": "step", "target": step_id})
        step = self.steps.get(step_id)
        if step is None:
            rng = f"{self.ordered_ids[0]}..{self.ordered_ids[-1]}" if self.ordered_ids else "empty"
            return f"[L2 ERROR] step #{step_id} not found (valid range: {rng})"
        score_str = ""
        if step.score:
            score_str = (
                f" | scores: adv={step.score.advances_goal:.2f}, "
                f"dead={step.score.is_dead_end:.2f}, inv={step.score.invalidates_prior:.2f}"
            )
        text = step.raw_text
        if len(text) > max_chars:
            half = max_chars // 2
            text = (
                text[:half]
                + f"\n... [truncated {len(text) - max_chars} chars of L2 step #{step_id}] ...\n"
                + text[-half:]
            )
        return f"[L2 VERBATIM step #{step.step_id} | actor={step.actor}{score_str}]\n{text}"

    def drill_down_group(self, group_id: str) -> str:
        """Expand a collapsed lineage group into per-step headers so the agent can inspect any step."""
        self.drill_downs.append({"kind": "group", "target": group_id})
        grp = self.groups.get(group_id)
        if grp is None:
            return f"[L2 ERROR] group {group_id} not found (known: {sorted(self.groups.keys())})"
        lines = [f"[L2 GROUP {grp.group_id} ({grp.kind}) | {len(grp.step_ids)} steps: {grp.step_ids}]"]
        for sid in grp.step_ids:
            st = self.steps.get(sid)
            if not st:
                continue
            sc = st.score
            sc_str = f"adv={sc.advances_goal:.2f} dead={sc.is_dead_end:.2f} inv={sc.invalidates_prior:.2f}" if sc else "unscored"
            preview = " ".join(st.raw_text.split())[:220]
            lines.append(f"  - step #{sid} [{st.actor}] ({sc_str}): {preview}")
        lines.append("Call drill_down(step_id) or trace.step(step_id) for full verbatim L2 text.")
        return "\n".join(lines)

    def search_trace(self, query: str, limit: int = 8) -> str:
        """FTS5 search over raw L2 steps."""
        self.drill_downs.append({"kind": "search", "target": query})
        safe_q = " ".join(tok for tok in query.replace('"', " ").split() if tok)
        if not safe_q:
            return "[L2 SEARCH] Empty query."
        try:
            rows = self._conn.execute(
                "SELECT step_id, actor, snippet(steps_fts, 3, '[', ']', '...', 24) "
                "FROM steps_fts WHERE steps_fts MATCH ? LIMIT ?",
                (safe_q, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = self._conn.execute(
                "SELECT step_id, actor, substr(observation, 1, 200) "
                "FROM steps WHERE action LIKE ? OR observation LIKE ? LIMIT ?",
                (f"%{safe_q}%", f"%{safe_q}%", limit),
            ).fetchall()
        if not rows:
            return f"[L2 SEARCH] No matches for '{query}'."
        lines = [f"[L2 SEARCH '{query}' -> {len(rows)} hits]"]
        for sid, actor, snip in rows:
            lines.append(f"  - step #{sid} [{actor}]: {snip}")
        return "\n".join(lines)

    # --- Concise RLM Python REPL helpers ---

    def step(self, step_id: int) -> str:
        """Return full raw text of a step (untruncated for Python slicing/parsing)."""
        self.drill_downs.append({"kind": "repl_step", "target": step_id})
        st = self.steps.get(step_id)
        return st.raw_text if st else ""

    def obs(self, step_id: int) -> str:
        """Return raw observation string of a step for programmatic parsing."""
        self.drill_downs.append({"kind": "repl_obs", "target": step_id})
        st = self.steps.get(step_id)
        return st.observation if st else ""

    def span(self, start: int, end: int, max_per_step: int = 600) -> str:
        """Return compact view of steps [start..end] inclusive."""
        self.drill_downs.append({"kind": "repl_span", "target": f"{start}..{end}"})
        lines = []
        for sid in range(start, end + 1):
            st = self.steps.get(sid)
            if not st:
                continue
            sc = st.score
            sc_str = f" (adv={sc.advances_goal:.2f} dead={sc.is_dead_end:.2f} inv={sc.invalidates_prior:.2f})" if sc else ""
            txt = st.raw_text
            if len(txt) > max_per_step:
                txt = txt[:max_per_step] + f"... [{len(txt) - max_per_step} chars]"
            lines.append(f"[#{sid} {st.actor}{sc_str}] {txt}")
        return "\n".join(lines)

    def fts(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """FTS5 search returning structured list of dicts for Python filtering."""
        self.drill_downs.append({"kind": "repl_fts", "target": query})
        safe_q = " ".join(tok for tok in query.replace('"', " ").split() if tok)
        if not safe_q:
            return []
        try:
            rows = self._conn.execute(
                "SELECT step_id, actor, snippet(steps_fts, 3, '[', ']', '...', 24) "
                "FROM steps_fts WHERE steps_fts MATCH ? LIMIT ?",
                (safe_q, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = self._conn.execute(
                "SELECT step_id, actor, substr(observation, 1, 200) "
                "FROM steps WHERE action LIKE ? OR observation LIKE ? LIMIT ?",
                (f"%{safe_q}%", f"%{safe_q}%", limit),
            ).fetchall()
        return [{"step_id": int(r[0]), "actor": r[1], "snippet": r[2]} for r in rows]

    def sql(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        """Run a read-only SQL query over the L2 `steps` table."""
        self.drill_downs.append({"kind": "repl_sql", "target": query[:80]})
        q = query.strip()
        if not q.lower().startswith(("select", "with", "pragma")):
            raise ValueError("Only read-only SELECT/WITH/PRAGMA queries are allowed on trace.sql().")
        cur = self._conn.execute(q)
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(limit)
        return [dict(zip(cols, r)) for r in rows]

    def group(self, group_id: str) -> str:
        return self.drill_down_group(group_id)
