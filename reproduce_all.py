# -*- coding: utf-8 -*-
"""One-click reproduction runner for all tables, experiments, and figures in the
ICISPC 2027 paper:
  "A Displacement-Output Fuzzy Logic Predictor for Infrared Small-Target Position"

Usage:
  python reproduce_all.py           # Run full suite (6-seq core + 18-seq ATR + 5x splits + 113-seq NUDT + figures)
  python reproduce_all.py --fast    # Run 6-sequence core tables (Tables 1-4) and Figures 1-2 only
  python reproduce_all.py --rebuild # Re-extract 5-D features from raw dataset images before running
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CORE_SCRIPTS = [
    ("Table 1: Dataset summary (6 sequences)", "scripts/01_dataset_stats.py", True),
    ("Table 2: Main comparison (10 methods x 6 sequences)", "scripts/02_main_comparison.py", True),
    ("Section 3.4: Ridge regularization shrinkage path", "scripts/03_lambda_path.py", False),
    ("Table 3 & Section 5.4: Input, consequent/antecedent & rule-count ablations", "scripts/04_ablations.py", False),
    ("Section 5.4: Online RLS sensitivity & per-frame curves", "scripts/05_online_sensitivity.py", False),
    ("Table 4 & Section 5.4: Low-data, noise robustness & CPU complexity", "scripts/06_robustness_and_cost.py", False),
    ("Section 5.5: Leave-one-sequence-out cross-sequence transfer", "scripts/07_cross_sequence.py", False),
]

EXTENDED_SCRIPTS = [
    ("Section 5.1: Extended ATR-MIRSDT benchmark (18 usable sequences)", "scripts/08_extended_atr18.py", True),
    ("Section 5.1: Split stability (5 random contiguous splits x 6 sequences)", "scripts/09_multisplit.py", False),
    ("Section 5.1: Independent NUDT-MIRSDT benchmark (113 usable sequences)", "scripts/10_nudt_benchmark.py", True),
]

FIGURE_SCRIPTS = [
    ("Figures 1 & 2: Architecture diagram and temporal error curves", "scripts/11_make_figures.py", False),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce all ICISPC 2027 paper results.")
    ap.add_argument("--fast", action="store_true", help="Run only the 6-sequence core tables (1-4) and figures.")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild derived feature caches from raw dataset images.")
    args = ap.parse_args()

    plan = list(CORE_SCRIPTS)
    if not args.fast:
        plan.extend(EXTENDED_SCRIPTS)
    plan.extend(FIGURE_SCRIPTS)

    t_all = time.time()
    for idx, (title, rel_script, accepts_rebuild) in enumerate(plan, 1):
        print(f"\n{'=' * 76}")
        print(f"[{idx}/{len(plan)}] {title}")
        print(f"{'=' * 76}", flush=True)
        cmd = [sys.executable, str(ROOT / rel_script)]
        if args.rebuild and accepts_rebuild:
            cmd.append("--rebuild")
        t0 = time.time()
        res = subprocess.run(cmd, cwd=str(ROOT))
        if res.returncode != 0:
            sys.exit(f"Step failed ({rel_script}) with exit code {res.returncode}")
        print(f"--- Finished {rel_script} in {time.time() - t0:.1f}s ---", flush=True)

    print(f"\nAll {len(plan)} reproduction stages completed in {time.time() - t_all:.1f}s.")
    print(f"Tables:  {ROOT / 'results' / 'tables'}")
    print(f"Figures: {ROOT / 'results' / 'figures'}")


if __name__ == "__main__":
    main()
