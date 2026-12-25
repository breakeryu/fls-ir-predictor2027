# -*- coding: utf-8 -*-
"""Reproduce Section 5.1 split-robustness check (5 repeated random contiguous splits).

Repeats the full validation selection and train+val refit procedure across five
random contiguous 60/20/20 splits per sequence (30 splits total):
  FLS+RLS:     0.804 +/- 0.536 px
  Persistence: 0.930 +/- 0.688 px

Outputs:
  results/tables/multisplit.csv & multisplit.md
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.baselines import RidgeLinear, online_linear_rls
from src.experiment import Scaler, build_arrays
from src.fls import OptimalFLS
from src.metrics import euclidean

FLS_GRID = {
    "radius": [0.6, 1.0, 1.5],
    "sigma_mode": ["global", "cluster"],
    "sigma_alpha": [1.6, 2.0],
    "ridge": [1.0, 10.0, 100.0, 1000.0],
}
LR_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
ONLINE_GRID = {"lam": [1.0, 0.99, 0.98, 0.95], "p0": [0.01, 0.1, 1.0]}
GATE_TOL = 0.995


def make_fls(p: dict) -> OptimalFLS:
    return OptimalFLS(
        rule_mode="cluster",
        radius=p["radius"],
        sigma_mode=p["sigma_mode"],
        sigma_alpha=p["sigma_alpha"],
        ridge=p["ridge"],
        refine=True,
    )


def split_random(n: int, rng, gap: int = 3):
    n_tr = int(round(0.6 * n))
    n_va = int(round(0.2 * n))
    n_te = n - n_tr - n_va - 2 * gap
    if n_te < 10:
        return None
    slack = n - (n_tr + n_va + n_te + 2 * gap)
    s_tr = int(rng.integers(0, slack + 1))
    tr = np.arange(s_tr, s_tr + n_tr)
    va0 = s_tr + n_tr + gap
    va = np.arange(va0, va0 + n_va)
    te0 = va0 + n_va + gap
    te = np.arange(te0, te0 + n_te)
    return tr, va, te


def run_one(seq: str, seed: int):
    a = build_arrays(seq)
    X, Y, P, Pn = a["X"], a["Y"], a["P"], a["P_next"]
    rng = np.random.default_rng(seed)
    sp = split_random(len(X), rng)
    if sp is None:
        return None
    tr, va, te = sp
    sc = Scaler(X[tr], Y[tr])
    Xtz, Ytz = sc.x(X[tr]), sc.y(Y[tr])
    Xvz = sc.x(X[va])

    best = None
    for r in FLS_GRID["radius"]:
        for sm in FLS_GRID["sigma_mode"]:
            for al in FLS_GRID["sigma_alpha"]:
                for rg in FLS_GRID["ridge"]:
                    f = make_fls({"radius": r, "sigma_mode": sm, "sigma_alpha": al, "ridge": rg}).fit(Xtz, Ytz)
                    e = float(euclidean(Pn[va], P[va] + sc.inv_y(f.predict(Xvz))).mean())
                    if best is None or e < best[0]:
                        best = (e, {"radius": r, "sigma_mode": sm, "sigma_alpha": al, "ridge": rg})
    e_fls, hp = best

    fls_v = make_fls(hp).fit(Xtz, Ytz)
    Yvz = sc.y(Y[va])
    bon = None
    for lam in ONLINE_GRID["lam"]:
        for p0 in ONLINE_GRID["p0"]:
            e = float(euclidean(Pn[va], P[va] + sc.inv_y(fls_v.online_rls(Xvz, Yvz, lam=lam, p0=p0))).mean())
            if bon is None or e < bon[0]:
                bon = (e, lam, p0)
    use_on = bon[0] < e_fls * GATE_TOL

    blr = None
    for rg in LR_GRID:
        m = RidgeLinear(ridge=rg).fit(Xtz, Ytz)
        e = float(euclidean(Pn[va], P[va] + sc.inv_y(m.predict(Xvz))).mean())
        if blr is None or e < blr[0]:
            blr = (e, rg, m)
    lr = blr[2]
    w0 = np.vstack([lr.b_, lr.w_])
    blron = None
    for lam in ONLINE_GRID["lam"]:
        for p0 in ONLINE_GRID["p0"]:
            e = float(euclidean(Pn[va], P[va] + sc.inv_y(online_linear_rls(Xvz, Yvz, w0, lam, p0))).mean())
            if blron is None or e < blron[0]:
                blron = (e, lam, p0)
    use_lron = blron[0] < blr[0] * GATE_TOL

    fit = np.concatenate([tr, va])
    sc2 = Scaler(X[fit], Y[fit])
    Xf, Yf = sc2.x(X[fit]), sc2.y(Y[fit])
    Xte, Yte = sc2.x(X[te]), sc2.y(Y[te])
    fls = make_fls(hp).fit(Xf, Yf)
    y_fls = sc2.inv_y(fls.predict(Xte))
    y_on = sc2.inv_y(fls.online_rls(Xte, Yte, lam=bon[1], p0=bon[2])) if use_on else y_fls
    lr2 = RidgeLinear(ridge=blr[1]).fit(Xf, Yf)
    y_lr = sc2.inv_y(lr2.predict(Xte))
    w02 = np.vstack([lr2.b_, lr2.w_])
    y_lron = sc2.inv_y(online_linear_rls(Xte, Yte, w02, blron[1], blron[2])) if use_lron else y_lr

    true = Pn[te]
    return {
        "seq": seq,
        "seed": seed,
        "use_online": int(use_on),
        "use_lron": int(use_lron),
        "radius": hp["radius"],
        "ridge": hp["ridge"],
        "persistence": float(euclidean(true, P[te]).mean()),
        "linear": float(euclidean(true, P[te] + y_lr).mean()),
        "linear_rls": float(euclidean(true, P[te] + y_lron).mean()),
        "fls": float(euclidean(true, P[te] + y_fls).mean()),
        "fls_rls": float(euclidean(true, P[te] + y_on).mean()),
    }


def main() -> None:
    rows = []
    for s in C.SEQUENCES:
        for seed in range(5):
            r = run_one(s, seed)
            if r:
                rows.append(r)
                print(
                    f"{s} seed={seed} pers={r['persistence']:.3f} "
                    f"fls_rls={r['fls_rls']:.3f} lin_rls={r['linear_rls']:.3f}",
                    flush=True,
                )

    keys = [
        "seq", "seed", "use_online", "use_lron", "radius", "ridge",
        "persistence", "linear", "linear_rls", "fls", "fls_rls",
    ]
    with open(C.TABLE_DIR / "multisplit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k]) for k in keys})

    lines = [
        "# Section 5.1: Five repeated random contiguous splits (6 sequences x 5 splits)\n",
        "| Method | Mean (px) | Std (px) | Median (px) |",
        "|---|---:|---:|---:|",
    ]
    for m in ["persistence", "linear", "linear_rls", "fls", "fls_rls"]:
        v = np.array([r[m] for r in rows])
        lines.append(f"| {m} | {v.mean():.4f} | {v.std():.4f} | {np.median(v):.4f} |")

    (C.TABLE_DIR / "multisplit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
