"""Forecast errors (Section 5.1) and bootstrap confidence intervals.

Records are (sample_id, seed, value) triples. Both bootstraps resample samples, so the seeds of a
sample stay together.
"""
from __future__ import annotations

import numpy as np


def _finite_pairs(y, gt):
    y = np.asarray(y, dtype=float).flatten()
    gt = np.asarray(gt, dtype=float).flatten()
    n = min(y.size, gt.size)
    keep = np.isfinite(y[:n]) & np.isfinite(gt[:n])
    return y[:n][keep], gt[:n][keep]


def mae(y, gt) -> float:
    """Mean absolute error over the positions where forecast and ground truth are finite."""
    y, gt = _finite_pairs(y, gt)
    return float(np.mean(np.abs(y - gt))) if y.size else float("nan")


def smape(y, gt) -> float:
    """Symmetric MAPE (%) over the positions where forecast and ground truth are finite."""
    y, gt = _finite_pairs(y, gt)
    if not y.size:
        return float("nan")
    denom = np.maximum((np.abs(y) + np.abs(gt)) / 2.0, 1e-12)
    return float(np.mean(np.abs(y - gt) / denom)) * 100.0


def bootstrap_mean_ci(records, seed: int = 0, n_boot: int = 1000) -> dict:
    """The mean of the records with a 95 % CI from resampling whole samples (Figure 4)."""
    if not records:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    by_sample: dict = {}
    for sid, _seed, v in records:
        by_sample.setdefault(sid, []).append(v)
    sids = list(by_sample)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        vals = [v for i in rng.integers(0, len(sids), len(sids))
                for v in by_sample[sids[i]] if np.isfinite(v)]
        boots.append(float(np.mean(vals)) if vals else np.nan)
    flat = [v for _, _, v in records if np.isfinite(v)]
    fin = np.asarray([b for b in boots if np.isfinite(b)])
    if fin.size < 2:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": len(records)}
    return {"mean": float(np.mean(flat)) if flat else float("nan"),
            "ci_low": float(np.percentile(fin, 2.5)),
            "ci_high": float(np.percentile(fin, 97.5)),
            "n": len(records)}


def bootstrap_median_ci(records, seed: int = 0, n_boot: int = 1000) -> dict:
    """The median of the finite records with a 95 % CI from a hierarchical bootstrap: samples
    with replacement, then the seeds of each drawn sample with replacement (Table 5)."""
    finite = [(sid, sd, v) for sid, sd, v in records if np.isfinite(v)]
    if len(finite) < 2:
        return {"median": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n": len(finite),
                "n_total": len(records), "n_dropped": len(records) - len(finite)}
    by_sample: dict = {}
    for sid, _sd, v in finite:
        by_sample.setdefault(sid, []).append(v)
    sids = list(by_sample.keys())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        vals: list[float] = []
        for oi in rng.integers(0, len(sids), len(sids)):
            pool = by_sample[sids[oi]]
            vals += [pool[ii] for ii in rng.integers(0, len(pool), len(pool))]
        boots[b] = float(np.median(vals)) if vals else np.nan
    finite_boots = boots[np.isfinite(boots)]
    flat = np.asarray([v for _, _, v in finite], dtype=float)
    return {
        "median": float(np.median(flat)),
        "mean": float(np.mean(flat)),
        "ci_low": float(np.percentile(finite_boots, 2.5)),
        "ci_high": float(np.percentile(finite_boots, 97.5)),
        "n": len(finite),
        "n_total": len(records),
        "n_dropped": len(records) - len(finite),
    }
