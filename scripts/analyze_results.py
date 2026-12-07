"""Reproduce all headline tables and paired McNemar/Wilcoxon stats from results/*.jsonl."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z / d) * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (max(0.0, c - h) * 100.0, min(1.0, c + h) * 100.0)


def mcnemar(a: list[bool], b: list[bool]) -> tuple[float, int, int, float]:
    ao = sum(1 for x, y in zip(a, b) if x and not y)
    bo = sum(1 for x, y in zip(a, b) if not x and y)
    d = ao + bo
    p = float(binomtest(ao, d, 0.5).pvalue) if d > 0 else 1.0
    return ((sum(a) - sum(b)) / len(a) * 100.0, ao, bo, p)


def ratio_w(a: list[float], b: list[float]) -> tuple[float, float]:
    aa, bb = np.array(a, float), np.array(b, float)
    pct = (aa.sum() - bb.sum()) / bb.sum() * 100.0 if bb.sum() > 0 else 0.0
    diffs = aa - bb
    p = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
    return (pct, p)


def load_by_arm(path: str, id_key: str) -> dict[str, dict[str, dict[str, Any]]]:
    by: dict[str, dict[str, dict[str, Any]]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error"):
            continue
        by.setdefault(r["arm"], {})[str(r[id_key])] = r
    return by


def summarize_pass_bench(title: str, path: str, id_key: str, arms: list[str]) -> None:
    by = load_by_arm(path, id_key)
    arms = [a for a in arms if a in by]
    ids = sorted(set.intersection(*(set(by[a]) for a in arms)))
    print(f"\n=== {title} (paired N={len(ids)}) ===")
    for a in arms:
        rs = [by[a][k] for k in ids]
        p = sum(bool(r["passed"]) for r in rs)
        lo, hi = wilson_ci(p, len(rs))
        in_t = sum(r["usage"]["total_input_tokens"] for r in rs)
        cost = sum(r["usage"]["total_cost_usd"] for r in rs)
        turns = sum(r.get("turns_used", 0) for r in rs) / len(rs)
        print(f"  {a:18s}: pass={p:2d}/{len(rs)} ({p/len(rs)*100:5.1f}%, CI [{lo:4.1f},{hi:4.1f}]) | turns={turns:4.1f} | in_tok={in_t:10,d} | cost=${cost:.4f}")
    if "raw_log" in arms:
        for a in arms:
            if a == "raw_log":
                continue
            d, ao, bo, mp = mcnemar([bool(by[a][k]["passed"]) for k in ids], [bool(by["raw_log"][k]["passed"]) for k in ids])
            tp, tw = ratio_w([by[a][k]["usage"]["total_input_tokens"] for k in ids], [by["raw_log"][k]["usage"]["total_input_tokens"] for k in ids])
            cp, cw = ratio_w([by[a][k]["usage"]["total_cost_usd"] for k in ids], [by["raw_log"][k]["usage"]["total_cost_usd"] for k in ids])
            print(f"  {a:18s} vs raw_log: pass {d:+5.1f}pp ({ao}-{bo}, p={mp:.4f}) | in_tok {tp:+5.1f}% (p={tw:.4f}) | cost {cp:+5.1f}% (p={cw:.4f})")


def summarize_whowhen(path: str) -> None:
    arms = ["raw_log", "sliding_window", "shaped_context", "rlm_sqlite_shaped"]
    by = load_by_arm(path, "question_id")
    arms = [a for a in arms if a in by]
    ids = sorted(set.intersection(*(set(by[a]) for a in arms)))
    print(f"\n=== Who&When Hand-Crafted (paired N={len(ids)}) ===")
    for a in arms:
        rs = [by[a][k] for k in ids]
        n = len(rs)
        s1 = sum(r["step_within_1"] for r in rs)
        se = sum(r["step_exact"] for r in rs)
        ag = sum(r["agent_exact"] for r in rs)
        jp = sum(r["joint_pass"] for r in rs)
        in_t = sum(r["usage"]["total_input_tokens"] for r in rs)
        cost = sum(r["usage"]["total_cost_usd"] for r in rs)
        print(f"  {a:18s}: step±1={s1:2d}/{n} ({s1/n*100:4.1f}%) | exact={se:2d}/{n} ({se/n*100:4.1f}%) | agent={ag:2d}/{n} ({ag/n*100:4.1f}%) | joint={jp:2d}/{n} ({jp/n*100:4.1f}%) | in_tok={in_t:7,d} | cost=${cost:.4f}")


def main() -> None:
    summarize_pass_bench(
        "Live DB & Log Investigation",
        "results/live_24.jsonl",
        "task_id",
        ["raw_log", "sliding_window", "shaped_context", "rlm_sqlite_shaped", "live_mem_a", "live_mem_ab"],
    )
    summarize_whowhen("results/whowhen_30.jsonl")
    summarize_pass_bench("Terminal-Bench 2.0 Sample (gpt-6.1-terra)", "results/tb2_sample_terra_10.jsonl", "task_name", ["raw_log", "sliding_window", "shaped_context", "rlm_sqlite_shaped", "rlm_v3", "rlm_v4_fold"])
    summarize_pass_bench("Scaled Terminal-Bench 2.0 v0.3.0 (gpt-6.1-terra)", "results/tb2_scaled_terra.jsonl", "task_name", ["raw_log", "sliding_window", "rlm_v4_fold"])
    summarize_pass_bench(
        "Live Memory Pilot TB 2.0 v0.4.0 (gpt-6.1-terra)",
        "results/tb2_live_v04_8.jsonl",
        "task_name",
        ["raw_log", "rlm_sqlite_shaped", "live_mem_a", "live_mem_ab"],
    )
    summarize_pass_bench(
        "Scaled Generalized Live Memory TB 2.0 v0.5.0 (gpt-6.1-terra)",
        "results/tb2_scaled20_v05.jsonl",
        "task_name",
        ["raw_log", "rlm_sqlite_shaped", "live_mem_a", "live_mem_ab"],
    )


if __name__ == "__main__":
    main()
