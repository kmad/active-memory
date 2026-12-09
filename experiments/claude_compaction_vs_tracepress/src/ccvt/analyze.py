"""Summaries over results/*.jsonl: pass rates + Wilson CIs, tokens/cost split, McNemar, paired Wilcoxon."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table
from scipy.stats import binomtest, wilcoxon

console = Console()


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z / d) * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    d = a_only + b_only
    p = float(binomtest(a_only, d, 0.5).pvalue) if d else 1.0
    return {"a_only": a_only, "b_only": b_only, "p": round(p, 4)}


def load(paths: list[Path], *, dedupe: bool = True) -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = []
    for p in paths:
        if p.exists():
            raw += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    if not dedupe:
        return raw
    # Keep the latest clean row (or latest row if all errored) per (suite, task_id, arm)
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in raw:
        key = (str(r.get("suite", "")), str(r["task_id"]), str(r["arm"]))
        prev = by_key.get(key)
        if prev is None or (prev.get("error") and not r.get("error")) or (bool(prev.get("error")) == bool(r.get("error"))):
            by_key[key] = r
    return list(by_key.values())


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    out: dict[str, dict[str, Any]] = {}
    for arm, rs in by_arm.items():
        n = len(rs)
        k = sum(1 for r in rs if r["passed"])
        lo, hi = wilson_ci(k, n)
        u = [r["usage"] for r in rs]
        comp_fired = sum(1 for x in u if x["compaction_events"] > 0)
        entry: dict[str, Any] = {
            "n": n,
            "passed": k,
            "rate": k / n if n else 0.0,
            "ci": (round(lo, 3), round(hi, 3)),
            "errors": sum(1 for r in rs if r.get("error")),
            "comp_fired": comp_fired,
            "compactions": sum(x["compaction_events"] for x in u),
            "main_in": sum(x["main_input_tokens"] for x in u),
            "compact_in": sum(x["compact_input_tokens"] for x in u),
            "total_in": sum(x["total_input_tokens"] for x in u),
            "total_out": sum(x["total_output_tokens"] for x in u),
            "cost": sum(x["total_cost_usd"] for x in u),
            "secs": float(np.mean([r["elapsed_s"] for r in rs])) if rs else 0.0,
        }
        if "step_exact" in rs[0]:
            entry["step_exact"] = sum(1 for r in rs if r.get("step_exact"))
            entry["step_within_1"] = sum(1 for r in rs if r.get("step_within_1"))
            entry["agent_exact"] = sum(1 for r in rs if r.get("agent_exact"))
        if "turns_used" in rs[0]:
            entry["avg_turns"] = float(np.mean([r.get("turns_used", 0) for r in rs]))
            entry["drill_downs"] = sum(int(r.get("drill_downs", 0)) for r in rs)
        out[arm] = entry
    return out


def paired(rows: list[dict[str, Any]], arm_a: str, arm_b: str) -> dict[str, Any] | None:
    ka = {str(r["task_id"]): r for r in rows if r["arm"] == arm_a}
    kb = {str(r["task_id"]): r for r in rows if r["arm"] == arm_b}
    common = sorted(set(ka) & set(kb))
    if not common:
        return None
    res: dict[str, Any] = {
        "n_pairs": len(common),
        **mcnemar_exact([ka[t]["passed"] for t in common], [kb[t]["passed"] for t in common]),
    }
    ca = np.array([ka[t]["usage"]["total_cost_usd"] for t in common], dtype=float)
    cb = np.array([kb[t]["usage"]["total_cost_usd"] for t in common], dtype=float)
    ta = np.array([ka[t]["usage"]["total_input_tokens"] for t in common], dtype=float)
    tb = np.array([kb[t]["usage"]["total_input_tokens"] for t in common], dtype=float)
    res["cost_a"], res["cost_b"] = round(float(ca.sum()), 4), round(float(cb.sum()), 4)
    res["cost_pct_change_a_vs_b"] = round(float((ca.sum() - cb.sum()) / cb.sum() * 100), 1) if cb.sum() else 0.0
    res["tok_pct_change_a_vs_b"] = round(float((ta.sum() - tb.sum()) / tb.sum() * 100), 1) if tb.sum() else 0.0
    try:
        res["cost_wilcoxon_p"] = round(float(wilcoxon(ca - cb).pvalue), 4) if np.any(ca != cb) and len(common) >= 5 else None
    except Exception:  # noqa: BLE001
        res["cost_wilcoxon_p"] = None
    try:
        res["tok_wilcoxon_p"] = round(float(wilcoxon(ta - tb).pvalue), 4) if np.any(ta != tb) and len(common) >= 5 else None
    except Exception:  # noqa: BLE001
        res["tok_wilcoxon_p"] = None
    return res


def report(rows: list[dict[str, Any]], title: str) -> None:
    if not rows:
        console.print(f"[yellow]{title}: no rows[/]")
        return
    s = summarize(rows)
    t = Table(title=title)
    cols = ["arm", "pass", "95% CI", "err", "comp_tasks", "comp_ev", "main_in", "comp_in", "out", "cost $", "avg s"]
    for c in cols:
        t.add_column(c)
    for arm, m in s.items():
        t.add_row(
            arm,
            f"{m['passed']}/{m['n']} ({100*m['rate']:.1f}%)",
            f"[{100*m['ci'][0]:.1f}, {100*m['ci'][1]:.1f}]",
            str(m["errors"]),
            f"{m['comp_fired']}/{m['n']}",
            str(m["compactions"]),
            f"{m['main_in']:,}",
            f"{m['compact_in']:,}",
            f"{m['total_out']:,}",
            f"${m['cost']:.4f}",
            f"{m['secs']:.1f}",
        )
    console.print(t)

    # Extra domain metrics
    first_m = next(iter(s.values()))
    if "step_exact" in first_m:
        et = Table(title=f"{title}: attribution sub-metrics")
        for c in ["arm", "step_exact", "step_±1", "agent_exact", "joint_pass"]:
            et.add_column(c)
        for arm, m in s.items():
            et.add_row(
                arm,
                f"{m['step_exact']}/{m['n']}",
                f"{m['step_within_1']}/{m['n']}",
                f"{m['agent_exact']}/{m['n']}",
                f"{m['passed']}/{m['n']}",
            )
        console.print(et)

    arms = list(s)
    pt = Table(title=f"{title}: paired comparisons (A vs B)")
    for c in ["A", "B", "pairs", "A-only", "B-only", "McNemar p", "cost A", "cost B", "A vs B $%", "Wilcoxon $ p", "A vs B tok%"]:
        pt.add_column(c)
    for i, a in enumerate(arms):
        for b in arms[i + 1 :]:
            r = paired(rows, a, b)
            if r:
                pt.add_row(
                    a,
                    b,
                    str(r["n_pairs"]),
                    str(r["a_only"]),
                    str(r["b_only"]),
                    str(r["p"]),
                    f"${r['cost_a']:.4f}",
                    f"${r['cost_b']:.4f}",
                    f"{r['cost_pct_change_a_vs_b']:+.1f}%",
                    str(r["cost_wilcoxon_p"]),
                    f"{r['tok_pct_change_a_vs_b']:+.1f}%",
                )
    console.print(pt)

    tasks = sorted({str(r["task_id"]) for r in rows})
    mt = Table(title=f"{title}: per-task outcomes")
    mt.add_column("task")
    for a in arms:
        mt.add_column(a)
    idx = {(str(r["task_id"]), r["arm"]): r for r in rows}
    for tid in tasks:
        cells = []
        for a in arms:
            r = idx.get((tid, a))
            if r is None:
                cells.append("-")
            elif r.get("error"):
                cells.append("ERR")
            else:
                tag = "PASS" if r["passed"] else "fail"
                comp = r["usage"]["compaction_events"]
                cells.append(f"{tag} (c={comp}, ${r['usage']['total_cost_usd']:.2f})")
        mt.add_row(tid, *cells)
    console.print(mt)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="*", default=None, help="Explicit JSONL file(s) to analyze")
    p.add_argument("--results-dir", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--glob-attribution", default="openrouter_attribution*.jsonl")
    p.add_argument("--glob-live", default="openrouter_live_agent*.jsonl")
    a = p.parse_args()
    if a.files:
        for f in a.files:
            fp = Path(f)
            report(load([fp]), fp.name)
        return
    d = Path(a.results_dir)
    report(load(sorted(d.glob(a.glob_attribution))), "Suite 1: attribution (OpenRouter)")
    report(load(sorted(d.glob(a.glob_live))), "Suite 2: live agent (OpenRouter)")


if __name__ == "__main__":
    main()
