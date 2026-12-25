# -*- coding: utf-8 -*-
"""Reproduce Section 5.4 online RLS sensitivity analysis.

Sweeps forgetting factor lambda_f in [0.9, 1.0] and initial covariance scale
p_0 in [0.001, 10.0] on each of the six main sequences.

Outputs:
  results/tables/online_grid.csv & online_summary.md
  results/tables/curve_<seq>.npz
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.experiment import Scaler, build_arrays, temporal_split
from src.fls import OptimalFLS
from src.metrics import euclidean

LAMS = [1.0, 0.995, 0.99, 0.98, 0.95, 0.9]
P0S = [0.001, 0.01, 0.1, 1.0, 10.0]


def load_params(seq: str) -> dict:
    p = C.MODEL_DIR / f"fls_{seq}.npz"
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found. Run scripts/02_main_comparison.py first.")
    z = np.load(p, allow_pickle=False)
    return json.loads(str(z["params"].item()))


def main() -> None:
    rows, curves = [], []
    for seq in C.SEQUENCES:
        a = build_arrays(seq)
        X, Y, P, Pn = a["X"], a["Y"], a["P"], a["P_next"]
        tr, va, te = temporal_split(len(X), gap=3)
        hp = load_params(seq)
        fit = np.r_[tr, va]
        sc = Scaler(X[fit], Y[fit])
        f = OptimalFLS(
            radius=hp["radius"],
            sigma_mode=hp["sigma_mode"],
            sigma_alpha=hp["sigma_alpha"],
            ridge=hp["ridge"],
            refine=True,
        ).fit(sc.x(X[fit]), sc.y(Y[fit]))
        Xte, Yte = sc.x(X[te]), sc.y(Y[te])
        y_off = sc.inv_y(f.predict(Xte))
        e_off = euclidean(Pn[te], P[te] + y_off)
        e_pers = euclidean(Pn[te], P[te])

        best = None
        for lam in LAMS:
            for p0 in P0S:
                yh = sc.inv_y(f.online_rls(Xte, Yte, lam=lam, p0=p0))
                e = euclidean(Pn[te], P[te] + yh)
                rows.append({"seq": seq, "lam": lam, "p0": p0, "test_mean": round(float(e.mean()), 5)})
                if best is None or e.mean() < best[0]:
                    best = (float(e.mean()), lam, p0)

        yh_best = sc.inv_y(f.online_rls(Xte, Yte, lam=best[1], p0=best[2]))
        e_best = euclidean(Pn[te], P[te] + yh_best)
        if hp.get("use_online", False):
            yh = sc.inv_y(f.online_rls(Xte, Yte, lam=hp.get("lam", 1.0), p0=hp.get("p0", 0.01)))
            e_on = euclidean(Pn[te], P[te] + yh)
        else:
            e_on = e_off

        curves.append({
            "seq": seq, "frame": a["frame"][te],
            "err_offline": e_off, "err_persistence": e_pers,
            "err_online": e_on, "err_online_best": e_best,
        })
        np.savez_compressed(
            C.TABLE_DIR / f"curve_{seq}.npz",
            frame=a["frame"][te], err_offline=e_off,
            err_online=e_on, err_persistence=e_pers, err_online_best=e_best,
        )
        print(f"{seq}: off={e_off.mean():.4f} on_best={best[0]:.4f} (lam={best[1]}, p0={best[2]})", flush=True)

    with open(C.TABLE_DIR / "online_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Section 5.4: Online RLS sensitivity (test mean error, px)\n",
        "| seq | offline | best online | lambda_f | p_0 | gain | persistence |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seq in C.SEQUENCES:
        rs = [r for r in rows if r["seq"] == seq]
        b = min(rs, key=lambda r: r["test_mean"])
        off = next(c for c in curves if c["seq"] == seq)
        eo = float(off["err_offline"].mean())
        ep = float(off["err_persistence"].mean())
        lines.append(
            f"| {seq} | {eo:.4f} | **{b['test_mean']:.4f}** | {b['lam']} | {b['p0']} | "
            f"{100 * (eo - b['test_mean']) / eo:.1f}% | {ep:.4f} |"
        )
    (C.TABLE_DIR / "online_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
