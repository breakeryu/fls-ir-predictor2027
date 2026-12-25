# -*- coding: utf-8 -*-
"""Evaluation metrics for 2-D target position prediction."""
from __future__ import annotations

import numpy as np


def euclidean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((np.asarray(a) - np.asarray(b)) ** 2, axis=1))


def summarize(err: np.ndarray, prefix: str = "") -> dict:
    err = np.asarray(err, float)
    err = err[np.isfinite(err)]
    if len(err) == 0:
        return {}
    out = {
        "n": int(len(err)),
        "mean": float(err.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "median": float(np.median(err)),
        "p90": float(np.percentile(err, 90)),
        "max": float(err.max()),
        "hit1": float(np.mean(err <= 1.0)),
        "hit2": float(np.mean(err <= 2.0)),
        "hit3": float(np.mean(err <= 3.0)),
    }
    if prefix:
        out = {prefix + k: v for k, v in out.items()}
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap confidence interval of the mean."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))
