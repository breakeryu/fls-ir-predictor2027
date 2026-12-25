# -*- coding: utf-8 -*-
"""Reproduce Table 1: Summary of the six ATR-MIRSDT sequences in the main study.

If raw ATR-MIRSDT label files exist under ATR_MIRSDT_ROOT/data_label, statistics
are parsed directly from the raw annotations; otherwise they are computed from
the bundled derived feature caches in data_cache/.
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
from src.data import load_or_build, parse_label

# Scene & motion descriptions reported in Table 1, plus sequence header frame counts
# (used when raw label headers are absent; note data19 spans 1599 video frames while
# its primary >=50-frame target track spans 1374 frames).
SEQ_INFO = {
    "data1":  (399,  "sky, clouds",            "near-static"),
    "data4":  (399,  "sky, weak target",       "low-contrast, two targets"),
    "data7":  (399,  "ground road",            "fast crossing"),
    "data14": (1426, "urban buildings",        "slow with jitter"),
    "data19": (1599, "sea-sky, dark cloud",    "long-term drift"),
    "data22": (500,  "woodland",               "cluttered background"),
}


def stats_from_raw(seq: str):
    label_path = C.LABEL_DIR / f"{seq}.txt"
    _, frame_num, _, frames = parse_label(label_path)
    tracks = {}
    for fi in sorted(frames):
        for oid, x, y in frames[fi]:
            tracks.setdefault(oid, []).append((fi, x, y))
    kept = {oid: np.asarray(tr, float) for oid, tr in sorted(tracks.items()) if len(tr) >= C.MIN_TRACK_LEN}
    first_tr = next(iter(kept.values()))
    steps_first = np.hypot(np.diff(first_tr[:, 1]), np.diff(first_tr[:, 2]))
    max_all = max(
        float(np.hypot(np.diff(tr[:, 1]), np.diff(tr[:, 2])).max())
        for tr in kept.values()
    )
    return frame_num, len(kept), float(steps_first.mean()), max_all


def stats_from_cache(seq: str, rebuild: bool = False):
    d = load_or_build(seq, rebuild=rebuild)
    hdr_frames, _, _ = SEQ_INFO[seq]
    tids = sorted(np.unique(d["track"]).tolist())
    m0 = d["track"] == tids[0]
    first_prev = np.hypot(d["dx_prev"][m0][:1], d["dy_prev"][m0][:1])
    next_steps = np.hypot(d["dx_next"][m0], d["dy_next"][m0])
    steps_first = np.r_[first_prev, next_steps]
    all_steps = np.r_[
        np.hypot(d["dx_prev"], d["dy_prev"]),
        np.hypot(d["dx_next"], d["dy_next"]),
    ]
    return hdr_frames, len(tids), float(steps_first.mean()), float(all_steps.max())


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce Table 1 (ATR-MIRSDT 6-sequence summary).")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild cache from raw ATR-MIRSDT frames.")
    args = ap.parse_args()

    rows = []
    for seq in C.SEQUENCES:
        _, scene, motion = SEQ_INFO[seq]
        label_file = C.LABEL_DIR / f"{seq}.txt"
        if label_file.is_file():
            frames, n_targets, mean_step, max_step = stats_from_raw(seq)
        else:
            frames, n_targets, mean_step, max_step = stats_from_cache(seq, rebuild=args.rebuild)
        rows.append({
            "sequence": seq,
            "frames": frames,
            "targets": n_targets,
            "mean_step_px": round(mean_step, 2),
            "max_step_px": round(max_step, 1),
            "scene": scene,
            "motion": motion,
        })

    csv_path = C.TABLE_DIR / "table1_sequences.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Table 1: Selected sequences of ATR-MIRSDT (six-sequence main study)\n",
        "| Sequence | Frames | Targets | Mean/max step (px) | Scene | Motion |",
        "|---|---:|---:|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['sequence']} | {r['frames']} | {r['targets']} | "
            f"{r['mean_step_px']:.2f} / {r['max_step_px']:.1f} | {r['scene']} | {r['motion']} |"
        )
    md_path = C.TABLE_DIR / "table1_sequences.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
