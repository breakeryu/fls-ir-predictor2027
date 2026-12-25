# -*- coding: utf-8 -*-
"""Reproduce Section 5.1 independent benchmark evaluation on NUDT-MIRSDT.

Evaluates 113 usable sequences (>= 50 valid frames out of 120 sequences) under
the same 60/20/20 contiguous split and validation-gated RLS protocol:
  Persistence: 0.698 px
  FLS+RLS:     0.556 px (-20.4%)
  Linear+RLS:  0.513 px

Outputs:
  results/tables/nudt_metrics.csv & nudt_summary.md
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.baselines import RidgeLinear, online_linear_rls
from src.experiment import Scaler, temporal_split
from src.fls import OptimalFLS
from src.metrics import euclidean
from src.nudt import arrays, sequence_ids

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


def pos_err(Pn, P, Yh):
    return euclidean(Pn, P + Yh)


def run_seq(seq: str, rebuild: bool = False) -> dict:
    a = arrays(seq, rebuild=rebuild)
    X, Y, P, Pn = a["X"], a["Y"], a["P"], a["P_next"]
    tr, va, te = temporal_split(len(X), gap=3)
    sc = Scaler(X[tr], Y[tr])
    Xtz, Ytz = sc.x(X[tr]), sc.y(Y[tr])
    Xvz = sc.x(X[va])

    best = None
    for r in FLS_GRID["radius"]:
        for sm in FLS_GRID["sigma_mode"]:
            for al in FLS_GRID["sigma_alpha"]:
                for rg in FLS_GRID["ridge"]:
                    f = make_fls({"radius": r, "sigma_mode": sm, "sigma_alpha": al, "ridge": rg}).fit(Xtz, Ytz)
                    e = float(pos_err(Pn[va], P[va], sc.inv_y(f.predict(Xvz))).mean())
                    if best is None or e < best[0]:
                        best = (e, {"radius": r, "sigma_mode": sm, "sigma_alpha": al, "ridge": rg})
    e_fls_val, hp = best

    fls_val = make_fls(hp).fit(Xtz, Ytz)
    Yvz = sc.y(Y[va])
    best_on = None
    for lam in ONLINE_GRID["lam"]:
        for p0 in ONLINE_GRID["p0"]:
            e = float(pos_err(Pn[va], P[va], sc.inv_y(fls_val.online_rls(Xvz, Yvz, lam=lam, p0=p0))).mean())
            if best_on is None or e < best_on[0]:
                best_on = (e, lam, p0)
    use_online = best_on[0] < e_fls_val * GATE_TOL

    best_lr = None
    for rg in LR_GRID:
        m = RidgeLinear(ridge=rg).fit(Xtz, Ytz)
        e = float(pos_err(Pn[va], P[va], sc.inv_y(m.predict(Xvz))).mean())
        if best_lr is None or e < best_lr[0]:
            best_lr = (e, rg, m)
    lr_val = best_lr[2]
    w0 = np.vstack([lr_val.b_, lr_val.w_])
    best_lron = None
    for lam in ONLINE_GRID["lam"]:
        for p0 in ONLINE_GRID["p0"]:
            e = float(pos_err(Pn[va], P[va], sc.inv_y(online_linear_rls(Xvz, Yvz, w0, lam, p0))).mean())
            if best_lron is None or e < best_lron[0]:
                best_lron = (e, lam, p0)
    use_lron = best_lron[0] < best_lr[0] * GATE_TOL

    fit = np.concatenate([tr, va])
    sc2 = Scaler(X[fit], Y[fit])
    Xf, Yf = sc2.x(X[fit]), sc2.y(Y[fit])
    Xte, Yte = sc2.x(X[te]), sc2.y(Y[te])
    fls = make_fls(hp).fit(Xf, Yf)
    y_fls = sc2.inv_y(fls.predict(Xte))
    y_on = sc2.inv_y(fls.online_rls(Xte, Yte, lam=best_on[1], p0=best_on[2])) if use_online else y_fls

    lr = RidgeLinear(ridge=best_lr[1]).fit(Xf, Yf)
    y_lr = sc2.inv_y(lr.predict(Xte))
    if use_lron:
        w02 = np.vstack([lr.b_, lr.w_])
        y_lron = sc2.inv_y(online_linear_rls(Xte, Yte, w02, best_lron[1], best_lron[2]))
    else:
        y_lron = y_lr

    preds = {
        "persistence": P[te],
        "cv": P[te] + X[te][:, 3:5],
        "mean_delta": P[te] + Y[fit].mean(axis=0),
        "linear": P[te] + y_lr,
        "linear_rls": P[te] + y_lron,
        "fls": P[te] + y_fls,
        "fls_rls": P[te] + y_on,
    }
    true = Pn[te]
    row = {
        "seq": seq, "n": len(te), "rules": fls.n_rules(),
        "use_online": int(use_online), "use_lron": int(use_lron),
        "ridge": hp["ridge"], "radius": hp["radius"],
    }
    for k, pp in preds.items():
        ok = np.isfinite(pp).all(axis=1)
        row[k] = float(euclidean(true[ok], pp[ok]).mean())
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate on NUDT-MIRSDT (113 usable sequences).")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild cache from raw PNG frames.")
    args = ap.parse_args()

    rows = []
    for s in sequence_ids(rebuild=args.rebuild):
        a = arrays(s, rebuild=args.rebuild)
        if len(a["X"]) < 50:
            print(f"{s}: skipped (n={len(a['X'])} < 50)")
            continue
        r = run_seq(s, rebuild=False)
        rows.append(r)

    keys = [
        "seq", "n", "rules", "use_online", "use_lron", "ridge", "radius",
        "persistence", "cv", "mean_delta", "linear", "linear_rls", "fls", "fls_rls",
    ]
    with open(C.TABLE_DIR / "nudt_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k]) for k in keys})

    models = ["persistence", "cv", "mean_delta", "linear", "linear_rls", "fls", "fls_rls"]
    lines = [
        f"# Section 5.1: NUDT-MIRSDT benchmark ({len(rows)} usable sequences)\n",
        "| Method | Macro mean (px) | Median (px) | P90 (px) |",
        "|---|---:|---:|---:|",
    ]
    for m in models:
        v = np.array([r[m] for r in rows])
        lines.append(f"| {m} | {v.mean():.3f} | {np.median(v):.3f} | {np.percentile(v, 90):.3f} |")

    (C.TABLE_DIR / "nudt_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
