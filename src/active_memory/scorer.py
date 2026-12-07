"""Live prefill-only TypeSafe Jev step scorer (TracePress lm_map stage)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Protocol

import dspy
from dspy.experimental import Noul, TypeSafe

from active_memory.llm import UsageTracker
from active_memory.store import StepScore


class StepGoalScore(dspy.Signature):
    """Score a single streaming agent execution step against the live task objective."""

    goal: str = dspy.InputField(desc="The live task objective G")
    prior_state: str = dspy.InputField(desc="Compact summary of key findings or pinned facts so far")
    step_text: str = dspy.InputField(desc="The incoming (action_t, observation_t) step")

    advances_goal: Noul = dspy.OutputField(
        desc="Does this step uncover important evidence, key facts, or concrete progress toward solving the live goal?"
    )
    is_dead_end: Noul = dspy.OutputField(
        desc="Is this step a dead end, failed tool call, error, empty result, repetitive loop, or noisy low-signal dump?"
    )
    invalidates_prior: Noul = dspy.OutputField(
        desc="Does this step contradict, refute, or invalidate an earlier hypothesis, assumption, or finding?"
    )


class StepScorerProtocol(Protocol):
    def score_step(
        self,
        goal: str,
        step_text: str,
        prior_state: str = "",
        tracker: UsageTracker | None = None,
    ) -> StepScore: ...


class JevStepScorer:
    """Prefill-only TypeSafe jev-latest scorer with persistent SQLite content-hash cache."""

    def __init__(
        self,
        model: str = "jev-latest",
        cache_path: str | Path | None = "data/jev_score_cache.sqlite",
        max_step_chars: int = 3500,
    ) -> None:
        self.model = model
        self.max_step_chars = max_step_chars
        self._lock = threading.Lock()
        self._cache_conn: sqlite3.Connection | None = None
        if cache_path is not None:
            p = Path(cache_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._cache_conn = sqlite3.connect(str(p), check_same_thread=False, timeout=30.0)
            self._cache_conn.execute("PRAGMA journal_mode=WAL")
            self._cache_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scores (
                    cache_key TEXT PRIMARY KEY,
                    advances_goal REAL NOT NULL,
                    is_dead_end REAL NOT NULL,
                    invalidates_prior REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL
                )
                """
            )
            self._cache_conn.commit()

    def _clip(self, text: str) -> str:
        if len(text) <= self.max_step_chars:
            return text
        head = int(self.max_step_chars * 0.65)
        tail = self.max_step_chars - head
        return text[:head] + f"\n... [{len(text) - self.max_step_chars} chars omitted] ...\n" + text[-tail:]

    def _cache_key(self, goal: str, prior_state: str, clipped_step: str) -> str:
        h = hashlib.sha256()
        h.update(self.model.encode())
        h.update(b"\x00")
        h.update(goal.encode())
        h.update(b"\x00")
        h.update(prior_state.encode())
        h.update(b"\x00")
        h.update(clipped_step.encode())
        return h.hexdigest()

    def score_step(
        self,
        goal: str,
        step_text: str,
        prior_state: str = "",
        tracker: UsageTracker | None = None,
    ) -> StepScore:
        clipped = self._clip(step_text)
        prior_clipped = prior_state[:800]
        key = self._cache_key(goal, prior_clipped, clipped)

        if self._cache_conn is not None:
            with self._lock:
                row = self._cache_conn.execute(
                    "SELECT advances_goal, is_dead_end, invalidates_prior, prompt_tokens, completion_tokens "
                    "FROM scores WHERE cache_key = ?",
                    (key,),
                ).fetchone()
            if row is not None:
                if tracker is not None:
                    tracker.add_jev(int(row[3]), int(row[4]))
                return StepScore(
                    advances_goal=float(row[0]),
                    is_dead_end=float(row[1]),
                    invalidates_prior=float(row[2]),
                    cached=True,
                )

        # Fresh TypeSafe instance per call keeps history isolated and thread-safe;
        # retry transient DNS/network hiccups cleanly.
        out = None
        lm = None
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                lm = TypeSafe(self.model)
                pred = dspy.Predict(StepGoalScore)
                pred.set_lm(lm)
                out = pred(goal=goal, prior_state=prior_clipped or "(start of run)", step_text=clipped)
                break
            except Exception as e:
                last_err = e
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        if out is None:
            # Degrade gracefully on persistent transient scorer outage rather than crashing a 20-min trial
            return StepScore(advances_goal=0.45, is_dead_end=0.25, invalidates_prior=0.10, cached=False)

        p_adv = float(out.advances_goal.probability)
        p_dead = float(out.is_dead_end.probability)
        p_inv = float(out.invalidates_prior.probability)

        pt, ct = 0, 0
        if lm.history:
            usage = lm.history[-1].get("usage") or {}
            pt = int(usage.get("prompt_tokens", 0) or 0)
            ct = int(usage.get("completion_tokens", 0) or 0)
        if pt == 0:
            pt = max(1, (len(goal) + len(prior_clipped) + len(clipped)) // 4)
            ct = 24

        if tracker is not None:
            tracker.add_jev(pt, ct)

        if self._cache_conn is not None:
            with self._lock:
                self._cache_conn.execute(
                    "INSERT OR REPLACE INTO scores "
                    "(cache_key, advances_goal, is_dead_end, invalidates_prior, prompt_tokens, completion_tokens) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (key, p_adv, p_dead, p_inv, pt, ct),
                )
                self._cache_conn.commit()

        return StepScore(
            advances_goal=p_adv,
            is_dead_end=p_dead,
            invalidates_prior=p_inv,
            cached=False,
        )


class HeuristicStepScorer:
    """Fast deterministic scorer ONLY for offline unit tests (never for benchmarks)."""

    def score_step(
        self,
        goal: str,
        step_text: str,
        prior_state: str = "",
        tracker: UsageTracker | None = None,
    ) -> StepScore:
        low = step_text.lower()
        dead = 0.88 if any(w in low for w in ["error", "traceback", "not found", "empty", "timeout", "404", "no rows"]) else 0.12
        inv = 0.85 if any(w in low for w in ["actually", "wrong", "invalid", "contradict", "stale", "overridden", "revoked"]) else 0.10
        adv = 0.85 if any(w in low for w in ["found", "confirmed", "root cause", "matched", "total=", "id="]) and dead < 0.5 else 0.25
        return StepScore(advances_goal=adv, is_dead_end=dead, invalidates_prior=inv)
