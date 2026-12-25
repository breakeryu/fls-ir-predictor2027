# -*- coding: utf-8 -*-
"""Reproduce Section 5.5: Leave-one-sequence-out cross-sequence transfer.

Trains the FLS on five source sequences (hyperparameters & standardization
fitted on source sequences only) and evaluates on the held-out target test block.

Outputs:
  results/tables/cross_sequence.csv & cross_sequence.md
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.experiment import Scaler, build_arrays, temporal_split
from src.fls import OptimalFLS
from src.metrics import euclidean

GRID = [
    (r, sm, a, g)
    for r in (0.6, 1.0, 1.5)
    for sm in ("global", "cluster")
    for a in (1.6, 3.0)
    for g in (1.0, 10.0, 100.0, 1000.0)
]


def read_inseq(seq: str) -> float:
    p = C.TABLE_DIR / "main_metrics.csv"
    if not p.is_file():
        return float("nan")
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["seq"] == seq and r["model"] == "fls_online":
                return float(r["mean"])
    return float("nan")


def main() -> None:
    data = {s: build_arrays(s) for s in C.SEQUENCES}
    rows = []
    for held in C.SEQUENCES:
        srcs = [s for s in C.SEQUENCES if s != held]
        tr_list, va_list = [], []
        for s in srcs:
            tr, va, _ = temporal_split(len(data[s]["X"]), gap=3)
            tr_list.append(tr)
            va_list.append(va)

        Xtr = np.vstack([data[s]["X"][tr] for s, tr in zip(srcs, tr_list)])
        Ytr = np.vstack([data[s]["Y"][tr] for s, tr in zip(srcs, tr_list)])
        Xva = np.vstack([data[s]["X"][va] for s, va in zip(srcs, va_list)])
        Yva = np.vstack([data[s]["Y"][va] for s, va in zip(srcs, va_list)])
        Pva = np.vstack([data[s]["P"][va] for s, va in zip(srcs, va_list)])

        sc = Scaler(Xtr, Ytr)
        best = None
        for r, sm, a, g in GRID:
            f = OptimalFLS(radius=r, sigma_mode=sm, sigma_alpha=a, ridge=g, refine=True).fit(
                sc.x(Xtr), sc.y(Ytr)
            )
            yh = sc.inv_y(f.predict(sc.x(Xva)))
            e = float(euclidean(Pva + Yva, Pva + yh).mean())
            if best is None or e < best[0]:
                best = (e, r, sm, a, g, f.n_rules())

        Xf = np.vstack([Xtr, Xva])
        Yf = np.vstack([Ytr, Yva])
        sc2 = Scaler(Xf, Yf)
        f = OptimalFLS(
            radius=best[1], sigma_mode=best[2], sigma_alpha=best[3], ridge=best[4], refine=True
        ).fit(sc2.x(Xf), sc2.y(Yf))

        h = data[held]
        _, _, te = temporal_split(len(h["X"]), gap=3)
        yh = sc2.inv_y(f.predict(sc2.x(h["X"][te])))
        e = float(euclidean(h["P_next"][te], h["P"][te] + yh).mean())
        ep = float(euclidean(h["P_next"][te], h["P"][te]).mean())
        e_in = read_inseq(held)
        rows.append({
            "held_out": held,
            "rules": f.n_rules(),
            "val_pooled": round(best[0], 5),
            "test_transfer": round(e, 5),
            "test_inseq": round(e_in, 5),
            "persistence": round(ep, 5),
            "params": f"r={best[1]},sigma={best[2]},a={best[3]},ridge={best[4]}",
        })
        print(f"{held}: transfer={e:.4f} in-seq={e_in:.4f} persist={ep:.4f}", flush=True)

    with open(C.TABLE_DIR / "cross_sequence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Section 5.5: Leave-one-sequence-out transfer (test mean error, px)\n",
        "| held-out | transfer FLS | in-sequence FLS+RLS | persistence | rules |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['held_out']} | {r['test_transfer']:.3f} | "
            f"{r['test_inseq']:.3f} | {r['persistence']:.3f} | {r['rules']} |"
        )
    m_t = float(np.mean([r["test_transfer"] for r in rows]))
    m_i = float(np.mean([r["test_inseq"] for r in rows]))
    m_p = float(np.mean([r["persistence"] for r in rows]))
    lines.append(f"| **macro** | **{m_t:.3f}** | **{m_i:.3f}** | **{m_p:.3f}** | |")
    (C.TABLE_DIR / "cross_sequence.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
