# -*- coding: utf-8 -*-
"""NUDT-MIRSDT loader: images + centroid masks -> (x -> dx) samples.

The dataset contains 120 sequences of 100 frames each. Each frame provides an
image, a binary target mask, and a one-pixel centroid mask (`masks_centroid`).
We extract the centroid coordinate and compute the same 3x3 / 7x7 local
descriptors as in the ATR-MIRSDT experiments.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

import config as C
from src.data import _pad_image, local_features_from_padded


def sequence_ids(rebuild: bool = False) -> List[str]:
    """List NUDT-MIRSDT sequence IDs from raw dataset or bundled feature cache."""
    if C.NUDT_ROOT.is_dir():
        ids = [
            p.name for p in C.NUDT_ROOT.iterdir()
            if p.is_dir() and p.name.startswith("Sequence")
        ]
        if ids:
            return sorted(ids, key=lambda s: int(s.replace("Sequence", "")))
    if not rebuild and C.NUDT_CACHE_DIR.is_dir():
        ids = [p.stem for p in C.NUDT_CACHE_DIR.glob("Sequence*.npz")]
        if ids:
            return sorted(ids, key=lambda s: int(s.replace("Sequence", "")))
    raise FileNotFoundError(
        f"NUDT-MIRSDT dataset not found at {C.NUDT_ROOT} and no cache found in {C.NUDT_CACHE_DIR}.\n"
        f"Download NUDT-MIRSDT from https://github.com/TinaLRJ/Multi-frame-infrared-small-target-detection-DTUM "
        f"and set NUDT_ROOT (see README.md)."
    )


def frame_paths(seq: str, fi: int) -> Tuple[Path, Path]:
    return (
        C.NUDT_ROOT / seq / "images" / f"{fi:05d}.png",
        C.NUDT_ROOT / seq / "masks_centroid" / f"{fi:05d}.png",
    )


def build_sequence(seq: str, verbose: bool = False) -> Dict[str, np.ndarray]:
    if not (C.NUDT_ROOT / seq).is_dir():
        raise FileNotFoundError(
            f"Raw NUDT-MIRSDT sequence directory not found: {C.NUDT_ROOT / seq}"
        )
    rows = {k: [] for k in (
        "frame", "track", "x", "y", "dx_prev", "dy_prev", "dx_next", "dy_next",
        "var", "mean", "contrast",
    )}
    pos: Dict[int, Tuple[float, float]] = {}
    feat: Dict[int, Tuple[float, float, float]] = {}
    for fi in range(1, 101):
        ip, cp = frame_paths(seq, fi)
        if not ip.is_file() or not cp.is_file():
            continue
        img = np.asarray(Image.open(ip).convert("L"), dtype=np.float32)
        cm = np.asarray(Image.open(cp).convert("L"))
        ys, xs = np.nonzero(cm > 0)
        if len(xs) == 0:
            continue
        x, y = float(xs.mean()), float(ys.mean())
        padded = _pad_image(img, C.R_BG)
        mt, vt, ct = local_features_from_padded(padded, x, y)
        pos[fi] = (x, y)
        feat[fi] = (mt, vt, ct)
        if verbose and fi % 20 == 0:
            print(f"  [{seq}] {fi}/100", flush=True)

    for t in sorted(pos):
        if (t - 1) not in pos or (t + 1) not in pos:
            continue
        x0, y0 = pos[t - 1]
        x1, y1 = pos[t]
        x2, y2 = pos[t + 1]
        mt, vt, ct = feat[t]
        rows["frame"].append(t)
        rows["track"].append(0)
        rows["x"].append(x1)
        rows["y"].append(y1)
        rows["dx_prev"].append(x1 - x0)
        rows["dy_prev"].append(y1 - y0)
        rows["dx_next"].append(x2 - x1)
        rows["dy_next"].append(y2 - y1)
        rows["var"].append(vt)
        rows["mean"].append(mt)
        rows["contrast"].append(ct)
    return {k: np.asarray(v) for k, v in rows.items()}


def cache_path(seq: str) -> Path:
    return C.NUDT_CACHE_DIR / f"{seq}.npz"


def load_or_build(seq: str, rebuild: bool = False) -> Dict[str, np.ndarray]:
    p = cache_path(seq)
    if p.is_file() and not rebuild:
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    d = build_sequence(seq)
    C.NUDT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **d)
    return d


def arrays(seq: str, rebuild: bool = False) -> Dict[str, np.ndarray]:
    d = load_or_build(seq, rebuild=rebuild)
    X = np.column_stack(
        [d["var"], d["mean"], d["contrast"], d["dx_prev"], d["dy_prev"]]
    ).astype(float)
    Y = np.column_stack([d["dx_next"], d["dy_next"]]).astype(float)
    P = np.column_stack([d["x"], d["y"]]).astype(float)
    return {
        "X": X, "Y": Y, "P": P, "P_next": P + Y,
        "frame": d["frame"], "track": d["track"],
    }
