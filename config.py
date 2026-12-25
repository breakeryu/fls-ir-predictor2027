# -*- coding: utf-8 -*-
"""Global configuration for the ICISPC 2027 displacement-output FLS experiments."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Raw dataset roots (optional if running from the bundled derived 5-D feature caches;
# required only when rebuilding caches from raw frames via --rebuild).
BASE = Path(
    os.environ.get(
        "ATR_MIRSDT_ROOT",
        os.environ.get("ART_MIRSDT_ROOT", str(ROOT / "data" / "ATR-MIRSDT")),
    )
)
ATR_ROOT = BASE
LABEL_DIR = BASE / "data_label"

NUDT_ROOT = Path(
    os.environ.get("NUDT_ROOT", str(ROOT / "data" / "NUDT-MIRSDT"))
)

# Six representative sequences used in the main study (Table 1 - Table 4).
SEQUENCES = ["data1", "data4", "data7", "data14", "data19", "data22"]

# All 18 usable sequences of ATR-MIRSDT evaluated in Section 5.1.
EXTENDED_SEQUENCES = [
    "data1", "data4", "data5", "data6", "data7", "data8",
    "data9", "data10", "data11", "data13", "data14", "data15",
    "data17", "data18", "data19", "data20", "data21", "data22",
]

# Track filter: keep tracks with at least 50 annotated frames.
MIN_TRACK_LEN = 50

# Local-appearance window radii: 3x3 target core (r=1) and 7x7 outer window (r=3).
R_TARGET = 1
R_BG = 3

CACHE_DIR = ROOT / "data_cache"
NUDT_CACHE_DIR = ROOT / "data_cache_nudt"
RESULT_DIR = ROOT / "results"
TABLE_DIR = RESULT_DIR / "tables"
FIG_DIR = RESULT_DIR / "figures"
MODEL_DIR = RESULT_DIR / "models"

for _d in (CACHE_DIR, NUDT_CACHE_DIR, RESULT_DIR, TABLE_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 20261030
