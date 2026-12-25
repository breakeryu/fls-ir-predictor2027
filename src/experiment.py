# -*- coding: utf-8 -*-
"""Shared experiment utilities: arrays, contiguous temporal splits, standardization."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Dict, Tuple

import numpy as np

from src.data import load_or_build


def build_arrays(seq: str, rebuild: bool = False) -> Dict[str, np.ndarray]:
    d = load_or_build(seq, rebuild=rebuild)
    X = np.column_stack(
        [d["var"], d["mean"], d["contrast"], d["dx_prev"], d["dy_prev"]]
    ).astype(float)
    Y = np.column_stack([d["dx_next"], d["dy_next"]]).astype(float)
    P = np.column_stack([d["x"], d["y"]]).astype(float)
    P_next = P + Y
    order = np.argsort(d["frame"], kind="stable")
    return {
        "X": X[order],
        "Y": Y[order],
        "P": P[order],
        "P_next": P_next[order],
        "frame": d["frame"][order],
        "track": d["track"][order],
    }


def temporal_split(n: int, frac=(0.6, 0.2, 0.2), gap: int = 3) -> Tuple[np.ndarray, ...]:
    """Contiguous 60%/20%/20% temporal split with a 3-frame gap between blocks."""
    n_tr = int(round(frac[0] * n))
    n_va = int(round(frac[1] * n))
    tr = np.arange(0, max(n_tr - gap, 1))
    va = np.arange(n_tr + gap, min(n_tr + n_va - gap, n))
    te = np.arange(n_tr + n_va + gap, n)
    if len(va) < 10 or len(te) < 10:
        tr = np.arange(0, n_tr)
        va = np.arange(n_tr, n_tr + n_va)
        te = np.arange(n_tr + n_va, n)
    return tr, va, te


class Scaler:
    """Standardize inputs; scale outputs without centering (preserving the zero-displacement prior)."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, zero_y: bool = True):
        self.xm = X.mean(axis=0)
        self.xs = X.std(axis=0) + 1e-9
        self.ym = np.zeros(Y.shape[1]) if zero_y else Y.mean(axis=0)
        self.ys = Y.std(axis=0) + 1e-9

    def x(self, X: np.ndarray) -> np.ndarray:
        return (X - self.xm) / self.xs

    def inv_x(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.xs + self.xm

    def y(self, Y: np.ndarray) -> np.ndarray:
        return (Y - self.ym) / self.ys

    def inv_y(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.ys + self.ym
