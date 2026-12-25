# -*- coding: utf-8 -*-
"""Reproduce Section 3.4: Ridge regularization shrinkage path.

Fixes the validation-selected antecedent on each of the six main sequences and
sweeps lambda across (0.01, 0.1, 1, 10, 100, 1000, 1e4, 1e5), showing continuous
shrinkage from overfitting (0.971 px at lambda=0.01) through the optimum
(0.860 px at lambda=1) to the exact persistence limit (0.923 px beyond lambda=100).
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

LAMS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5)


def load_params() -> dict:
    hp_path = C.TABLE_DIR / "main_hparams.csv"
    if not hp_path.is_file():
        raise FileNotFoundError(f"{hp_path} not found. Run scripts/02_main_comparison.py first.")
    out = {}
    with open(hp_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] == "fls":
                out[row["seq"]] = json.loads(row["params"])
    return out


def main() -> None:
    hp = load_params()
    err = {l: [] for l in LAMS}
    pers = []
    rows = []

    for seq in C.SEQUENCES:
        a = build_arrays(seq)
        X, Y, P, Pn = a["X"], a["Y"], a["P"], a["P_next"]
        tr, va, te = temporal_split(len(X), gap=3)
        fit = np.r_[tr, va]
        sc = Scaler(X[fit], Y[fit])
        p = hp[seq]
        r_dict = {"seq": seq}
        for lam in LAMS:
            f = OptimalFLS(
                rule_mode="cluster",
                radius=p["radius"],
                sigma_mode=p["sigma_mode"],
                sigma_alpha=p["sigma_alpha"],
                ridge=lam,
                refine=True,
            ).fit(sc.x(X[fit]), sc.y(Y[fit]))
            yh = sc.inv_y(f.predict(sc.x(X[te])))
            e = float(euclidean(Pn[te], P[te] + yh).mean())
            err[lam].append(e)
            r_dict[f"lam_{lam:g}"] = round(e, 4)
        ep = float(euclidean(Pn[te], P[te]).mean())
        pers.append(ep)
        r_dict["persistence"] = round(ep, 4)
        rows.append(r_dict)

    macro_row = {"seq": "macro"}
    for lam in LAMS:
        macro_row[f"lam_{lam:g}"] = round(float(np.mean(err[lam])), 4)
    macro_row["persistence"] = round(float(np.mean(pers)), 4)
    rows.append(macro_row)

    csv_path = C.TABLE_DIR / "lambda_path.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = [f"lam_{l:g}" for l in LAMS] + ["persistence"]
    lines = [
        "# Section 3.4: Ridge regularization shrinkage path (mean error, px)\n",
        "| seq | " + " | ".join(f"λ={l:g}" for l in LAMS) + " | Persistence |",
        "|---|" + "---:|" * (len(LAMS) + 1),
    ]
    for r in rows:
        tag = "**macro**" if r["seq"] == "macro" else r["seq"]
        vals = " | ".join(f"{r[c]:.3f}" for c in cols)
        lines.append(f"| {tag} | {vals} |")

    md_path = C.TABLE_DIR / "lambda_path.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
