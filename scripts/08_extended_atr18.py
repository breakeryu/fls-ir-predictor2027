# -*- coding: utf-8 -*-
"""Reproduce Section 5.1 extended evaluation on all 18 usable ATR-MIRSDT sequences.

Runs the identical 60/20/20 split and validation-gated protocol across all
18 usable sequences (13,479 total samples), yielding macro errors of
0.981 px (Persistence), 1.029 px (Linear), and 0.852 px (FLS+RLS, -13.1%).

Outputs:
  results/tables/extended_atr18.csv & extended_atr18.md
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.experiment import build_arrays

spec = importlib.util.spec_from_file_location("main02", ROOT / "scripts" / "02_main_comparison.py")
m02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m02)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate on all 18 usable ATR-MIRSDT sequences.")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild feature caches from raw BMP frames.")
    args = ap.parse_args()

    rows = []
    total_samples = 0
    for seq in C.EXTENDED_SEQUENCES:
        a = build_arrays(seq, rebuild=args.rebuild)
        total_samples += len(a["X"])
        rr, _ = m02.fit_predict(seq, a, include_mlp_linrls=False, save_artifacts=False)
        rows.extend(rr)

    out_csv = C.TABLE_DIR / "extended_atr18.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    models = ["persistence", "cv", "mean_delta", "linear", "krr", "kalman", "fls", "fls_online"]
    lines = [
        f"# Section 5.1: Extended ATR-MIRSDT benchmark ({len(C.EXTENDED_SEQUENCES)} sequences, {total_samples} samples)\n",
        "| Method | Macro mean error (px) |",
        "|---|---:|",
    ]
    for name in models:
        vals = [next(r["mean"] for r in rows if r["seq"] == s and r["model"] == name) for s in C.EXTENDED_SEQUENCES]
        lines.append(f"| {name} | {float(np.mean(vals)):.3f} |")

    out_md = C.TABLE_DIR / "extended_atr18.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
