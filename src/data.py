# -*- coding: utf-8 -*-
"""ATR-MIRSDT dataset loader: parse GT labels, extract 5-D local descriptors, cache sequences."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

import config as C


def parse_label(path: Path) -> Tuple[str, int, int, Dict[int, List[Tuple[int, float, float]]]]:
    """Parse an ATR-MIRSDT label file.

    Returns (sequence_name_in_header, declared_frames, declared_tracks, frames).
    frames[i] = [(object_id, x, y), ...]
    Tolerates trailing blank frame lines (e.g. frame:399 in data1.txt) and ragged whitespace.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    head = lines[0].split()
    seq_name, frame_num, n_traj = head[1], int(head[2]), int(head[3])
    frames: Dict[int, List[Tuple[int, float, float]]] = {}
    for ln in lines[1:]:
        tok = ln.split()
        if not tok or not tok[0].startswith("frame:"):
            continue
        fi = int(tok[0].split(":")[1])
        n = int(tok[1]) if len(tok) > 1 else 0
        objs: List[Tuple[int, float, float]] = []
        for k in range(n):
            oid = int(tok[2 + 3 * k].split(":")[1])
            x = float(tok[3 + 3 * k])
            y = float(tok[4 + 3 * k])
            objs.append((oid, x, y))
        frames[fi] = objs
    return seq_name, frame_num, n_traj, frames


def _pad_image(img: np.ndarray, pad: int) -> np.ndarray:
    return np.pad(img, pad, mode="reflect")


def local_features_from_padded(
    padded: np.ndarray, x: float, y: float, r_target: int = C.R_TARGET, r_bg: int = C.R_BG
) -> Tuple[float, float, float]:
    """Local mean/variance of the 3x3 target core and relative contrast against the 7x7 ring.

    Returns (mean_target, var_target, contrast) with
        contrast = (mean_target - mean_background) / (mean_background + 1).
    """
    xi = int(round(x)) + r_bg
    yi = int(round(y)) + r_bg
    win = padded[yi - r_bg : yi + r_bg + 1, xi - r_bg : xi + r_bg + 1]
    c = r_bg
    core = win[c - r_target : c + r_target + 1, c - r_target : c + r_target + 1]
    mask = np.ones(win.shape, dtype=bool)
    mask[c - r_target : c + r_target + 1, c - r_target : c + r_target + 1] = False
    bg = win[mask]
    mt = float(core.mean())
    vt = float(core.var())
    mb = float(bg.mean())
    contrast = float((mt - mb) / (mb + 1.0))
    return mt, vt, contrast


def build_sequence(seq: str, verbose: bool = True) -> Dict[str, np.ndarray]:
    """Build one sample per (track, t) where t-1, t, t+1 all have GT.

    x_t = [var_t, mean_t, contrast_t, dx_t, dy_t]   (dx_t = x_t - x_{t-1})
    y_t = [dx_{t+1}, dy_{t+1}]                      (next displacement)
    """
    label_path = C.LABEL_DIR / f"{seq}.txt"
    if not label_path.is_file():
        raise FileNotFoundError(
            f"Raw ATR-MIRSDT label file not found: {label_path}\n"
            f"Set ATR_MIRSDT_ROOT to the raw dataset directory (see README.md), "
            f"or run without --rebuild to use the derived feature cache in {C.CACHE_DIR}."
        )
    _, _, _, frames = parse_label(label_path)

    img_dir = C.BASE / seq
    img_files = {int(p.stem): p for p in img_dir.glob("*.bmp")} if img_dir.is_dir() else {}
    if not img_files:
        raise FileNotFoundError(f"No .bmp images found for {seq} under {img_dir}")

    feat: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
    todo = sorted(f for f in frames if f in img_files)
    for n, fi in enumerate(todo):
        img = np.asarray(Image.open(img_files[fi]).convert("L"), dtype=np.float32)
        padded = _pad_image(img, C.R_BG)
        for oid, x, y in frames[fi]:
            feat[(fi, oid)] = local_features_from_padded(padded, x, y)
        if verbose and (n + 1) % 300 == 0:
            print(f"  [{seq}] features {n + 1}/{len(todo)} frames", flush=True)

    tracks: Dict[int, List[Tuple[int, float, float]]] = {}
    for fi in sorted(frames):
        for oid, x, y in frames[fi]:
            tracks.setdefault(oid, []).append((fi, x, y))

    rows = {k: [] for k in (
        "frame", "track", "x", "y", "dx_prev", "dy_prev", "dx_next", "dy_next",
        "var", "mean", "contrast",
    )}
    n_tracks_kept = 0
    for oid in sorted(tracks):
        tr = tracks[oid]
        if len(tr) < C.MIN_TRACK_LEN:
            continue
        n_tracks_kept += 1
        pos = {fi: (x, y) for fi, x, y in tr}
        for t in sorted(pos):
            if (t - 1) not in pos or (t + 1) not in pos:
                continue
            if (t, oid) not in feat:
                continue
            x0, y0 = pos[t - 1]
            x1, y1 = pos[t]
            x2, y2 = pos[t + 1]
            mt, vt, ct = feat[(t, oid)]
            rows["frame"].append(t)
            rows["track"].append(oid)
            rows["x"].append(x1)
            rows["y"].append(y1)
            rows["dx_prev"].append(x1 - x0)
            rows["dy_prev"].append(y1 - y0)
            rows["dx_next"].append(x2 - x1)
            rows["dy_next"].append(y2 - y1)
            rows["var"].append(vt)
            rows["mean"].append(mt)
            rows["contrast"].append(ct)

    out = {k: np.asarray(v) for k, v in rows.items()}
    if verbose:
        print(f"  [{seq}] tracks kept={n_tracks_kept} samples={len(out['frame'])}", flush=True)
    return out


def cache_path(seq: str) -> Path:
    return C.CACHE_DIR / f"{seq}.npz"


def load_or_build(seq: str, rebuild: bool = False) -> Dict[str, np.ndarray]:
    p = cache_path(seq)
    if p.is_file() and not rebuild:
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    d = build_sequence(seq)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **d)
    return d


def load_all(rebuild: bool = False) -> Dict[str, Dict[str, np.ndarray]]:
    return {s: load_or_build(s, rebuild=rebuild) for s in C.SEQUENCES}
