# -*- coding: utf-8 -*-
"""Reproduce Table 4 (low-data regime & input noise robustness) and Section 5.4
CPU runtime / parameter-count complexity table.

Outputs:
  results/tables/table4_robustness.csv & table4_robustness.md
  results/tables/complexity.csv & complexity.md
  results/tables/lowdata.csv & noise.csv
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.baselines import KernelRidge, MLP, RidgeLinear, kalman_cv_predict, tune_mlp
from src.experiment import Scaler, build_arrays, temporal_split
from src.fls import OptimalFLS
from src.metrics import euclidean

FRACTIONS = [1.0, 0.5, 0.25, 0.1]
NOISE_LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20]
NOISE_SEEDS = [0, 1, 2, 3, 4]


def load_hparams() -> dict:
    p = C.TABLE_DIR / "main_hparams.csv"
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found. Run scripts/02_main_comparison.py first.")
    hp = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hp.setdefault(r["seq"], {})[r["model"]] = json.loads(r["params"])
    return hp


def make_fls(p: dict) -> OptimalFLS:
    return OptimalFLS(
        rule_mode="cluster",
        radius=p["radius"],
        sigma_mode=p["sigma_mode"],
        sigma_alpha=p["sigma_alpha"],
        ridge=p["ridge"],
        refine=True,
    )


def study_complexity(hp: dict) -> None:
    rows = []
    for seq in C.SEQUENCES:
        arrays = build_arrays(seq)
        X, Y = arrays["X"], arrays["Y"]
        tr, va, te = temporal_split(len(X), gap=3)
        fit_idx = np.concatenate([tr, va])
        sc = Scaler(X[fit_idx], Y[fit_idx])
        fls = make_fls(hp[seq]["fls"]).fit(sc.x(X[fit_idx]), sc.y(Y[fit_idx]))
        Xz = sc.x(X[te])

        reps = 50
        t0 = time.perf_counter()
        for _ in range(reps):
            fls.predict(Xz)
        t_batch = (time.perf_counter() - t0) / (reps * len(Xz)) * 1e3

        on = hp[seq]["fls_online"]
        use_online = hp[seq]["fls"]["use_online"]
        t0 = time.perf_counter()
        if use_online:
            fls.online_rls(Xz, sc.y(Y[te]), lam=on["lam"], p0=on["p0"])
        else:
            for t in range(len(Xz)):
                fls.predict(Xz[t : t + 1])
        t_online = (time.perf_counter() - t0) / len(Xz) * 1e3

        n_rules = fls.n_rules()
        n_params = n_rules * 5 * 2 + n_rules * 2
        rows.append({
            "seq": seq, "rules": n_rules, "params": n_params,
            "ms_batch_per_frame": round(t_batch, 4),
            "ms_online_per_frame": round(t_online, 4),
            "online": bool(use_online),
        })

    with open(C.TABLE_DIR / "complexity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Section 5.4: Inference cost and parameter count (CPU, NumPy)\n",
        "| seq | rules | params | batch ms/frame | causal/online ms/frame | gate open |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seq']} | {r['rules']} | {r['params']} | "
            f"{r['ms_batch_per_frame']:.4f} | {r['ms_online_per_frame']:.4f} | {r['online']} |"
        )
    (C.TABLE_DIR / "complexity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def study_lowdata_and_noise(hp: dict) -> None:
    low_rows = []
    for seq in C.SEQUENCES:
        arrays = build_arrays(seq)
        X, Y, P, P_next = arrays["X"], arrays["Y"], arrays["P"], arrays["P_next"]
        frames, tracks = arrays["frame"], arrays["track"]
        tr, va, te = temporal_split(len(X), gap=3)
        fit_idx = np.concatenate([tr, va])
        sc_full = Scaler(X[tr], Y[tr])
        mh = tune_mlp(X[tr], Y[tr], X[va], P[va], P_next[va], sc_full)
        use_online = bool(hp[seq]["fls"]["use_online"])

        for frac in FRACTIONS:
            n_tr = max(int(round(frac * len(fit_idx))), 20)
            idx = fit_idx[:n_tr]
            sc = Scaler(X[idx], Y[idx])
            Xf, Yf = sc.x(X[idx]), sc.y(Y[idx])
            Xte_z = sc.x(X[te])

            fls = make_fls(hp[seq]["fls"]).fit(Xf, Yf)
            y_off = sc.inv_y(fls.predict(Xte_z))
            if use_online:
                on = hp[seq]["fls_online"]
                y_on = sc.inv_y(fls.online_rls(Xte_z, sc.y(Y[te]), lam=on["lam"], p0=on["p0"]))
            else:
                y_on = y_off

            lr = RidgeLinear(ridge=hp[seq]["linear"]["ridge"]).fit(X[idx], Y[idx])
            krr = KernelRidge(
                gamma=hp[seq]["krr"]["gamma"], ridge=hp[seq]["krr"]["ridge"], max_train=800
            ).fit(X[idx], Y[idx])
            kf = kalman_cv_predict(P, frames, tracks, q=hp[seq]["kalman"]["q"], r=hp[seq]["kalman"]["r"])[te]
            mlp_m = MLP(hidden=mh[1], wd=mh[2]).fit(Xf, Yf)
            y_mlp = sc.inv_y(mlp_m.predict(Xte_z))

            preds = {
                "Persistence": P[te],
                "CV": P[te] + X[te][:, 3:5],
                "Linear": P[te] + lr.predict(X[te]),
                "KRR": P[te] + krr.predict(X[te]),
                "Kalman": kf,
                "MLP": P[te] + y_mlp,
                "FLS": P[te] + y_off,
                "FLS+RLS": P[te] + y_on,
            }
            true = P_next[te]
            for name, pp in preds.items():
                ok = np.isfinite(pp).all(axis=1)
                low_rows.append({
                    "seq": seq, "frac": frac, "model": name,
                    "mean": float(euclidean(true[ok], pp[ok]).mean()),
                })

    low_agg = {}
    for r in low_rows:
        low_agg.setdefault((r["model"], r["frac"]), []).append(r["mean"])
    with open(C.TABLE_DIR / "lowdata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "frac", "macro_mean"])
        w.writeheader()
        for (m, fr), vals in sorted(low_agg.items()):
            w.writerow({"model": m, "frac": fr, "macro_mean": round(float(np.mean(vals)), 6)})

    # Input-noise robustness
    noise_rows = []
    for seq in C.SEQUENCES:
        arrays = build_arrays(seq)
        X, Y, P, P_next = arrays["X"], arrays["Y"], arrays["P"], arrays["P_next"]
        tr, va, te = temporal_split(len(X), gap=3)
        fit_idx = np.concatenate([tr, va])
        sc = Scaler(X[fit_idx], Y[fit_idx])
        Xte_z = sc.x(X[te])
        fls = make_fls(hp[seq]["fls"]).fit(sc.x(X[fit_idx]), sc.y(Y[fit_idx]))
        lr = RidgeLinear(ridge=hp[seq]["linear"]["ridge"]).fit(X[fit_idx], Y[fit_idx])
        krr = KernelRidge(
            gamma=hp[seq]["krr"]["gamma"], ridge=hp[seq]["krr"]["ridge"], max_train=800
        ).fit(X[fit_idx], Y[fit_idx])
        on = hp[seq]["fls_online"]
        use_online = bool(hp[seq]["fls"]["use_online"])
        true = P_next[te]
        scale = Xte_z.std(axis=0) + 1e-9

        for sigma in NOISE_LEVELS:
            for seed in NOISE_SEEDS:
                rng = np.random.default_rng(seed)
                Xn = Xte_z + rng.normal(0, sigma, Xte_z.shape) * scale
                preds = {
                    "Linear": P[te] + lr.predict(sc.inv_x(Xn)),
                    "KRR": P[te] + krr.predict(sc.inv_x(Xn)),
                    "FLS": P[te] + sc.inv_y(fls.predict(Xn)),
                    "FLS+RLS": P[te] + sc.inv_y(
                        fls.online_rls(Xn, sc.y(Y[te]), lam=on["lam"], p0=on["p0"])
                        if use_online else fls.predict(Xn)
                    ),
                }
                for name, pp in preds.items():
                    ok = np.isfinite(pp).all(axis=1)
                    noise_rows.append({
                        "seq": seq, "sigma": sigma, "seed": seed, "model": name,
                        "mean": float(euclidean(true[ok], pp[ok]).mean()),
                    })

    noise_agg = {}
    for r in noise_rows:
        noise_agg.setdefault((r["model"], r["sigma"]), []).append(r["mean"])
    with open(C.TABLE_DIR / "noise.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "sigma", "macro_mean"])
        w.writeheader()
        for (m, s), vals in sorted(noise_agg.items()):
            w.writerow({"model": m, "sigma": s, "macro_mean": round(float(np.mean(vals)), 6)})

    # Unified Table 4 matching the paper
    cols = ["Persistence", "Linear", "MLP", "FLS", "FLS+RLS"]
    t4_csv = []
    md_lines = [
        "# Table 4: Robustness of the macro error (px)\n",
        "| Fit block | Persistence | Linear | MLP | FLS | FLS+RLS |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for frac in (1.0, 0.5, 0.25, 0.1):
        label = f"{int(round(frac * 100))}%"
        vals = [float(np.mean(low_agg[(c, frac)])) for c in cols]
        t4_csv.append({"fit_block": label, **{c: round(v, 3) for c, v in zip(cols, vals)}})
        md_lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")

    pers_100 = float(np.mean(low_agg[("Persistence", 1.0)]))
    lin_n = float(np.mean(noise_agg[("Linear", 0.20)]))
    fls_n = float(np.mean(noise_agg[("FLS", 0.20)]))
    flsrls_n = float(np.mean(noise_agg[("FLS+RLS", 0.20)]))
    t4_csv.append({
        "fit_block": "100% + noise (sigma=0.2)",
        "Persistence": round(pers_100, 3),
        "Linear": round(lin_n, 3),
        "MLP": "-",
        "FLS": round(fls_n, 3),
        "FLS+RLS": round(flsrls_n, 3),
    })
    md_lines.append(
        f"| 100% + noise | {pers_100:.3f} | {lin_n:.3f} | -- | {fls_n:.3f} | {flsrls_n:.3f} |"
    )

    with open(C.TABLE_DIR / "table4_robustness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fit_block", *cols])
        w.writeheader()
        w.writerows(t4_csv)
    (C.TABLE_DIR / "table4_robustness.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


def main() -> None:
    hp = load_hparams()
    study_complexity(hp)
    study_lowdata_and_noise(hp)


if __name__ == "__main__":
    main()
