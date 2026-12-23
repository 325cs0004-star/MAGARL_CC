"""Aggregation and significance testing.

Deliberately does *not* produce a peer-relative composite "efficiency score".
Min-max normalising a metric across the models in the table makes every score
depend on which other models happen to be present, and rewards degenerate
policies: a model that accepts nothing scores a perfect 1.0 on delay, energy,
path latency and SLA, because none of those are defined when nothing is placed.
Absolute per-metric means with dispersion and paired tests are reported instead.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

PRIMARY = "reward_mean"


# ------------------------------------------------------------- Student's t CDF
def _betacf(a: float, b: float, x: float, itmax: int = 200, eps: float = 3e-12) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta + b * math.log(1.0 - x) + a * math.log(x)) * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    return float(_betainc(df / 2.0, 0.5, df / (df + t * t)))


def paired_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired (by seed) two-sided t-test of a - b."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = d.size
    if n < 2:
        return {"mean_diff": float(d.mean()) if n else 0.0, "t": float("nan"), "p": float("nan"), "n": n, "wins": int((d > 0).sum())}
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t = float(d.mean() / se) if se > 0 else float("inf" if d.mean() > 0 else "-inf" if d.mean() < 0 else 0.0)
    return {
        "mean_diff": float(d.mean()),
        "std_diff": sd,
        "t": t,
        "p": t_two_sided_p(t, n - 1),
        "n": int(n),
        "wins": int((d > 0).sum()),
    }


def holm_bonferroni(pvalues: Dict[str, float], alpha: float = 0.05) -> Dict[str, Tuple[float, bool]]:
    """Holm step-down correction. Returns {key: (adjusted_p, reject_null)}."""
    items = [(k, v) for k, v in pvalues.items() if not math.isnan(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, Tuple[float, bool]] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[k] = (adj, adj < alpha)
    for k, v in pvalues.items():
        out.setdefault(k, (float("nan"), False))
    return out


# ------------------------------------------------------------------ aggregate
def aggregate(rows: List[Dict], metrics: Sequence[str]) -> List[Dict]:
    """Collapse per-seed rows into one row per model with mean/std/n."""
    by_model: Dict[str, List[Dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)

    out = []
    for model, group in by_model.items():
        head = group[0]
        entry: Dict[str, object] = {
            "model": model,
            "family": head["family"],
            "algo": head["algo"],
            "encoder": head["encoder"],
            "temporal": head["temporal"],
            "masking": head["masking"],
            "prior": head["prior"],
            "proposed": head["proposed"],
            "seeds": len(group),
        }
        for m in metrics:
            vals = [float(g[m]) for g in group if m in g]
            entry[f"{m}_mean"] = float(np.mean(vals)) if vals else float("nan")
            entry[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(entry)
    out.sort(key=lambda e: -float(e.get(f"{PRIMARY}_mean", 0.0)))
    return out


def compare_against(rows: List[Dict], target: str, metric: str = PRIMARY) -> List[Dict]:
    """Paired comparison of every model against `target`, matched on seed."""
    by_model: Dict[str, Dict[int, float]] = {}
    for r in rows:
        by_model.setdefault(r["model"], {})[int(r["seed"])] = float(r[metric])
    if target not in by_model:
        return []

    ref = by_model[target]
    raw: Dict[str, Dict[str, float]] = {}
    for model, series in by_model.items():
        if model == target:
            continue
        seeds = sorted(set(series) & set(ref))
        if not seeds:
            continue
        raw[model] = paired_test([series[s] for s in seeds], [ref[s] for s in seeds])

    corrected = holm_bonferroni({m: v["p"] for m, v in raw.items()})
    results = []
    for model, test in raw.items():
        adj_p, reject = corrected.get(model, (float("nan"), False))
        results.append(
            {
                "model": model,
                "vs": target,
                "metric": metric,
                "mean_diff": test["mean_diff"],
                "t": test["t"],
                "p_raw": test["p"],
                "p_holm": adj_p,
                "significant": bool(reject),
                "seeds": test["n"],
                "wins_over_target": test["wins"],
            }
        )
    results.sort(key=lambda r: -r["mean_diff"])
    return results
