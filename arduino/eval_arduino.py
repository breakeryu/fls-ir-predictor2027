# -*- coding: utf-8 -*-
"""Stream test-block descriptors to a flashed Arduino UNO (ATmega328P @ 16 MHz)
over serial and verify per-frame inference latency and numerical agreement.

Requires pyserial (`pip install pyserial`) and an Arduino UNO flashed with
`arduino/fls_predictor/fls_predictor.ino`.

Usage:
  python arduino/eval_arduino.py --port COM3 --model data19
  python arduino/eval_arduino.py --port COM3 --model data7
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.experiment import build_arrays, temporal_split

try:
    import serial
except ImportError:
    sys.exit("pyserial is required for hardware evaluation: pip install pyserial")


def np_predict(X: np.ndarray, z) -> np.ndarray:
    f = np.float32
    xz = (X.astype(f) - z["xm"].astype(f)) / z["xs"].astype(f)
    d = (xz[:, None, :] - z["centers"].astype(f)[None]) / z["sigma"].astype(f)[None]
    lg = (-0.5 * (d ** 2).sum(2)).astype(f)
    e = np.exp(lg - lg.max(1, keepdims=True)).astype(f)
    phi = (e / e.sum(1, keepdims=True)).astype(f)
    y = (phi @ z["W"].astype(f)).astype(f)
    return y * z["ys"].astype(f) + z["ym"].astype(f)


def open_board(port: str, baud: int, model: str, wait_s: float = 0.0):
    deadline = time.time() + max(wait_s, 1.0)
    while True:
        try:
            ser = serial.Serial(port, baud, timeout=2.0)
            time.sleep(1.5)
            line = ""
            t_end = time.time() + 3.0
            while time.time() < t_end:
                line = ser.readline().decode(errors="replace").strip()
                if line.startswith("READY"):
                    break
            if line == f"READY {model}":
                ser.timeout = 5.0
                ser.reset_input_buffer()
                return ser
            ser.close()
            if time.time() > deadline:
                sys.exit(f"Board reported {line!r}; expected 'READY {model}'")
        except serial.SerialException:
            if time.time() > deadline:
                sys.exit("Serial port busy (close Arduino IDE Serial Monitor).")
        time.sleep(3.0)


def run_seq(ser, seq: str, model_name: str, z_board, n_max=None) -> dict:
    a = build_arrays(seq)
    _, _, te = temporal_split(len(a["X"]), gap=3)
    X = a["X"][te]
    if n_max:
        X = X[:n_max]

    preds, us, walls = [], [], []
    for row in X:
        t0 = time.perf_counter()
        ser.write(("%.6f %.6f %.6f %.6f %.6f\n" % tuple(row)).encode())
        line = ser.readline().decode(errors="replace").strip()
        walls.append(time.perf_counter() - t0)
        if line == "ERR" or not line:
            sys.exit(f"{seq}: invalid serial reply {line!r}")
        p0, p1, t_us = line.split()
        preds.append((float(p0), float(p1)))
        us.append(float(t_us))

    preds_arr = np.array(preds)
    us_arr = np.array(us)
    res = dict(
        seq=seq,
        n=len(X),
        inf_ms=us_arr.mean() / 1000.0,
        p95_ms=float(np.percentile(us_arr, 95)) / 1000.0,
        max_ms=us_arr.max() / 1000.0,
        e2e_ms=float(np.mean(walls)) * 1000.0,
    )
    if seq == model_name:
        ref = np_predict(X, z_board)
        res["max_diff"] = float(np.linalg.norm(preds_arr - ref, axis=1).max())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark FLS predictor on Arduino UNO.")
    ap.add_argument("--port", required=True, help="Serial port (e.g. COM3 or /dev/ttyACM0).")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--model", default="data19", help="Flashed model name (e.g. data19 or data7).")
    ap.add_argument("--n", type=int, default=0, help="Optional cap on frames per sequence.")
    ap.add_argument("--wait", type=float, default=0.0)
    args = ap.parse_args()

    model_path = C.MODEL_DIR / f"fls_{args.model}.npz"
    if not model_path.is_file():
        sys.exit(f"Model file not found: {model_path}. Run scripts/02_main_comparison.py first.")
    z_board = np.load(model_path, allow_pickle=True)
    ser = open_board(args.port, args.baud, args.model, args.wait)

    rows = []
    print(f"{'seq':7s} {'n':>5s} {'inf ms':>8s} {'p95':>8s} {'max':>8s} {'e2e ms':>8s} {'fps':>6s}  note")
    for seq in C.SEQUENCES:
        r = run_seq(ser, seq, args.model, z_board, args.n or None)
        rows.append(r)
        note = f"max|board-numpy|={r['max_diff']:.1e} px" if "max_diff" in r else ""
        print(
            f"{r['seq']:7s} {r['n']:5d} {r['inf_ms']:8.2f} {r['p95_ms']:8.2f} "
            f"{r['max_ms']:8.2f} {r['e2e_ms']:8.2f} {1000 / r['e2e_ms']:6.0f}  {note}"
        )
    ser.close()

    inf = [r["inf_ms"] for r in rows]
    tot = sum(r["n"] for r in rows)
    print(f"\n{len(rows)} sequences, {tot} frames")
    print(f"inference: mean {statistics.mean(inf):.2f} ms, median {statistics.median(inf):.2f} ms, max {max(inf):.2f} ms")
    print(f"30 fps budget = 33.3 ms -> {statistics.mean(inf) / 33.3 * 100:.0f}% used")


if __name__ == "__main__":
    main()
