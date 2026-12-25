# -*- coding: utf-8 -*-
"""Baseline predictors compared in the paper:
Persistence, Constant Velocity (CV), Ridge Linear (+ causal RLS),
Kernel Ridge Regression (RBF), CV Kalman filter, and Two-Layer Tanh MLP.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.metrics import euclidean


def persistence(P_cur: np.ndarray) -> np.ndarray:
    return P_cur.copy()


def constant_velocity(P_cur: np.ndarray, V_prev: np.ndarray) -> np.ndarray:
    return P_cur + V_prev


@dataclass
class RidgeLinear:
    ridge: float = 1e-2
    w_: Optional[np.ndarray] = None
    b_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "RidgeLinear":
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        Z = np.column_stack([np.ones(len(Z)), Z])
        d = Z.shape[1]
        A = Z.T @ Z + self.ridge * np.eye(d)
        A[0, 0] -= self.ridge  # do not penalize intercept
        W = np.linalg.solve(A, Z.T @ Y)
        self.b_ = W[0]
        self.w_ = W[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        return Z @ self.w_ + self.b_


def online_linear_rls(
    Xz: np.ndarray, Yz: np.ndarray, w0: np.ndarray, lam: float, p0: float
) -> np.ndarray:
    """Causal RLS adaptation for a linear predictor [1, x_z] @ W."""
    Z = np.column_stack([np.ones(len(Xz)), Xz])
    w = np.asarray(w0, float).copy()
    P = p0 * np.eye(Z.shape[1])
    out = np.empty_like(Yz)
    for t in range(len(Z)):
        z = Z[t]
        out[t] = z @ w
        k = (P @ z) / (lam + z @ P @ z)
        w = w + np.outer(k, Yz[t] - z @ w)
        P = (P - np.outer(k, z @ P)) / lam
    return out


@dataclass
class KernelRidge:
    gamma: float = 0.2
    ridge: float = 1e-2
    max_train: int = 800
    seed: int = 0

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "KernelRidge":
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        if len(Z) > self.max_train:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(Z), self.max_train, replace=False)
            Z, Y = Z[idx], Y[idx]
        self.Z_ = Z
        self.y_mu_ = Y.mean(axis=0)
        self.y_sd_ = Y.std(axis=0) + 1e-9
        Yz = (Y - self.y_mu_) / self.y_sd_
        d2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
        K = np.exp(-self.gamma * d2)
        self.alpha_ = np.linalg.solve(K + self.ridge * np.eye(len(Z)), Yz)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        d2 = np.sum((Z[:, None, :] - self.Z_[None, :, :]) ** 2, axis=2)
        K = np.exp(-self.gamma * d2)
        return K @ self.alpha_ * self.y_sd_ + self.y_mu_


def kalman_cv_predict_track(
    pos: np.ndarray, q: float = 1e-2, r: float = 1e-2, p0: float = 10.0
) -> np.ndarray:
    """One-step-ahead CV Kalman forecasts for a single contiguous target track."""
    T = len(pos)
    out = np.full((T, 2), np.nan)
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    Q = q * np.array(
        [[0.25, 0, 0.5, 0], [0, 0.25, 0, 0.5], [0.5, 0, 1.0, 0], [0, 0.5, 0, 1.0]],
        float,
    )
    R = r * np.eye(2)
    x = np.array([pos[0, 0], pos[0, 1], 0.0, 0.0])
    P = np.diag([p0, p0, 1.0, 1.0])
    for t in range(T):
        if t > 0:
            x = F @ x
            P = F @ P @ F.T + Q
            z = pos[t]
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ (z - H @ x)
            P = (np.eye(4) - K @ H) @ P
        else:
            x[:2] = pos[0]
        out[t] = (F @ x)[:2]
    return out


def kalman_cv_predict(
    P_cur: np.ndarray, frames: np.ndarray, tracks: np.ndarray, q: float, r: float
) -> np.ndarray:
    """Run per-track CV Kalman forecasts aligned with sample rows."""
    pred = np.full_like(P_cur, np.nan, dtype=float)
    for tid in np.unique(tracks):
        m = tracks == tid
        idx = np.where(m)[0]
        order = idx[np.argsort(frames[idx])]
        pos = P_cur[order]
        fc = kalman_cv_predict_track(pos, q=q, r=r)
        pred[order] = fc
    return pred


class MLP:
    """Two-layer tanh MLP trained with Adam in pure NumPy."""

    def __init__(self, hidden: int = 32, wd: float = 1e-4, epochs: int = 1200, lr: float = 2e-3, seed: int = 0):
        self.hidden = hidden
        self.wd = wd
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def _init(self, d: int, o: int) -> dict:
        rng = np.random.default_rng(self.seed)
        return {
            "W1": rng.normal(0, np.sqrt(2.0 / d), (d, self.hidden)),
            "b1": np.zeros(self.hidden),
            "W2": rng.normal(0, np.sqrt(1.0 / self.hidden), (self.hidden, o)),
            "b2": np.zeros(o),
        }

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "MLP":
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        n, d = X.shape
        p = self._init(d, Y.shape[1])
        m = {k: np.zeros_like(v) for k, v in p.items()}
        v = {k: np.zeros_like(v) for k, v in p.items()}
        b1, b2 = 0.9, 0.999
        for it in range(1, self.epochs + 1):
            Z = np.tanh(X @ p["W1"] + p["b1"])
            out = Z @ p["W2"] + p["b2"]
            err = out - Y
            gW2 = Z.T @ err / n + self.wd * p["W2"]
            gb2 = err.mean(axis=0)
            dZ = (err @ p["W2"].T) * (1 - Z ** 2)
            gW1 = X.T @ dZ / n + self.wd * p["W1"]
            gb1 = dZ.mean(axis=0)
            grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
            for k in p:
                m[k] = b1 * m[k] + (1 - b1) * grads[k]
                v[k] = b2 * v[k] + (1 - b2) * grads[k] ** 2
                mh = m[k] / (1 - b1 ** it)
                vh = v[k] / (1 - b2 ** it)
                p[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        self.p = p
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = np.tanh(np.asarray(X, float) @ self.p["W1"] + self.p["b1"])
        return Z @ self.p["W2"] + self.p["b2"]


def tune_mlp(
    Xtr: np.ndarray, Ytr: np.ndarray, Xva: np.ndarray, Pva: np.ndarray, Pnext_va: np.ndarray, sc
) -> Tuple[float, int, float]:
    """Select MLP hidden width (16/32/64) and weight decay (1e-5/1e-4/1e-3) on validation."""
    best = None
    Xtz, Ytz = sc.x(Xtr), sc.y(Ytr)
    Xvz = sc.x(Xva)
    for hidden in (16, 32, 64):
        for wd in (1e-5, 1e-4, 1e-3):
            m = MLP(hidden=hidden, wd=wd).fit(Xtz, Ytz)
            yh = sc.inv_y(m.predict(Xvz))
            e = float(euclidean(Pnext_va, Pva + yh).mean())
            if best is None or e < best[0]:
                best = (e, hidden, wd)
    return best
