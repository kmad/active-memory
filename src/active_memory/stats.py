"""Statistical helpers: paired McNemar's test, Wilson 95% CIs, paired token/cost summaries."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(a_pass: list[bool], b_pass: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing paired binary outcomes A vs B.

    b = A passed & B failed (A wins)
    c = A failed & B passed (B wins)
    """
    assert len(a_pass) == len(b_pass)
    n = len(a_pass)
    both_pass = sum(1 for a, b in zip(a_pass, b_pass) if a and b)
    both_fail = sum(1 for a, b in zip(a_pass, b_pass) if not a and not b)
    a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
    b_only = sum(1 for a, b in zip(a_pass, b_pass) if not a and b)
    discordant = a_only + b_only
    p_val = float(binomtest(a_only, discordant, 0.5).pvalue) if discordant > 0 else 1.0
    diff_pp = (sum(a_pass) - sum(b_pass)) / n * 100.0 if n > 0 else 0.0
    return {
        "n": n,
        "a_rate": sum(a_pass) / n if n else 0.0,
        "b_rate": sum(b_pass) / n if n else 0.0,
        "diff_pp": round(diff_pp, 2),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "a_only": a_only,
        "b_only": b_only,
        "discordant": discordant,
        "p_value": round(p_val, 4),
    }


def paired_ratio_summary(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    """Compare paired positive resource metrics (e.g., input tokens or cost): A relative to B."""
    a = np.array(a_vals, dtype=float)
    b = np.array(b_vals, dtype=float)
    ratios = np.where(b > 0, a / b, 1.0)
    mean_pct_change = (a.sum() - b.sum()) / b.sum() * 100.0 if b.sum() > 0 else 0.0
    med_pct_change = float(np.median(ratios) - 1.0) * 100.0
    try:
        diffs = a - b
        p_val = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
    except Exception:
        p_val = 1.0
    return {
        "a_mean": float(a.mean()) if len(a) else 0.0,
        "b_mean": float(b.mean()) if len(b) else 0.0,
        "total_pct_change": round(mean_pct_change, 1),
        "median_pct_change": round(med_pct_change, 1),
        "wilcoxon_p": round(p_val, 4),
    }
