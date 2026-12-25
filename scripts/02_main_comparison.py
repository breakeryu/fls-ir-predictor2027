# -*- coding: utf-8 -*-
"""Reproduce Table 2: Main comparison on the six ATR-MIRSDT sequences.

Evaluates all 10 predictors reported in Table 2 under the identical protocol:
  - Contiguous 60% / 20% / 20% temporal split with a 3-frame gap;
  - Hyperparameters selected on validation only;
  - Refit on train + validation and evaluated once on test.

Methods:
  Persistence, CV, Mean disp., Linear, Linear+RLS, KRR, Kalman, MLP, FLS, FLS+RLS.

Outputs:
  results/tables/table2_main.csv & table2_main.md
  results/tables/main_metrics.csv & main_hparams.csv
  results/tables/pred_<seq>.npz
  results/models/fls_<seq>.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.baselines import (
    KernelRidge,
    MLP,
    RidgeLinear,
    constant_velocity,
    kalman_cv_predict,
    online_linear_rls,
    tune_mlp,
)
from src.experiment import Scaler, build_arrays, temporal_split
from src.fls import OptimalFLS
from src.metrics import euclidean, summarize

FLS_GRID = {
    "radius": [0.3, 0.6, 1.0, 1.5],
    "sigma_mode": ["global", "cluster"],
    "sigma_alpha": [1.0, 1.6, 2.0, 3.0],
    "ridge": [0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
}
LR_GRID = {"ridge": [1e-3, 1e-2, 1e-1, 1.0, 10.0]}
KRR_GRID = {"gamma": [0.05, 0.1, 0.2, 0.4], "ridge": [1e-3, 1e-2, 1e-1]}
KF_GRID = {"q": [1e-4, 1e-3, 1e-2, 1e-1], "r": [1e-2, 1e-1, 1.0]}
ONLINE_GRID = {"lam": [1.0, 0.99, 0.98, 0.95], "p0": [0.01, 0.1, 1.0]}
GATE_TOL = 0.995  # online branch must reduce validation error by > 0.5%

TABLE2_METHODS = [
    ("persistence", "Persistence"),
    ("cv", "CV"),
    ("mean_delta", "Mean disp."),
    ("linear", "Linear"),
    ("linear_rls", "Linear+RLS"),
    ("krr", "KRR"),
    ("kalman", "Kalman"),
    ("mlp", "MLP"),
    ("fls", "FLS"),
    ("fls_online", "FLS+RLS"),
]


def pos_error(P_next: np.ndarray, P_cur: np.ndarray, Y_hat: np.ndarray) -> np.ndarray:
    return euclidean(P_next, P_cur + Y_hat)


def make_fls(p: dict) -> OptimalFLS:
    return OptimalFLS(
        rule_mode="cluster",
        radius=p["radius"],
        sigma_mode=p["sigma_mode"],
        sigma_alpha=p["sigma_alpha"],
        ridge=p["ridge"],
        refine=True,
    )


def tune_fls(Xtr, Ytr, Xva, Pva, Pnext_va, sc):
    best = None
    Xtz, Ytz = sc.x(Xtr), sc.y(Ytr)
    Xvz = sc.x(Xva)
    for radius in FLS_GRID["radius"]:
        for sm in FLS_GRID["sigma_mode"]:
            for alpha in FLS_GRID["sigma_alpha"]:
                for ridge in FLS_GRID["ridge"]:
                    f = make_fls(
                        {"radius": radius, "sigma_mode": sm, "sigma_alpha": alpha, "ridge": ridge}
                    ).fit(Xtz, Ytz)
                    yh = sc.inv_y(f.predict(Xvz))
                    e = pos_error(Pnext_va, Pva, yh).mean()
                    if best is None or e < best["val"]:
                        best = {
                            "val": float(e),
                            "params": {
                                "radius": radius,
                                "sigma_mode": sm,
                                "sigma_alpha": alpha,
                                "ridge": ridge,
                                "rules_train": f.n_rules(),
                            },
                        }
    return best


def tune_online(fls, sc, Xva, Yva, Pva, Pnext_va):
    best = None
    Xvz, Yvz = sc.x(Xva), sc.y(Yva)
    for lam in ONLINE_GRID["lam"]:
        for p0 in ONLINE_GRID["p0"]:
            yh = sc.inv_y(fls.online_rls(Xvz, Yvz, lam=lam, p0=p0))
            e = pos_error(Pnext_va, Pva, yh).mean()
            if best is None or e < best["val"]:
                best = {"val": float(e), "params": {"lam": lam, "p0": p0}}
    return best


def tune_lr(Xtr, Ytr, Xva, Pva, Pnext_va):
    best = None
    for ridge in LR_GRID["ridge"]:
        m = RidgeLinear(ridge=ridge).fit(Xtr, Ytr)
        e = pos_error(Pnext_va, Pva, m.predict(Xva)).mean()
        if best is None or e < best["val"]:
            best = {"val": float(e), "params": {"ridge": ridge}}
    return best


def fit_predict_linear_rls(X, Y, P, Pn, tr, va, te):
    """Linear ridge + gated causal RLS using the standardized Scaler protocol."""
    sc = Scaler(X[tr], Y[tr])
    Xtr, Ytr = sc.x(X[tr]), sc.y(Y[tr])
    best = None
    for ridge in LR_GRID["ridge"]:
        lr = RidgeLinear(ridge=ridge).fit(Xtr, Ytr)
        e = euclidean(Pn[va], P[va] + sc.inv_y(lr.predict(sc.x(X[va])))).mean()
        if best is None or e < best[0]:
            best = (float(e), ridge, lr)
    e_off, ridge, lr = best

    Xv, Yv = sc.x(X[va]), sc.y(Y[va])
    best_on = None
    w0 = np.vstack([lr.b_, lr.w_])
    for lam in ONLINE_GRID["lam"]:
        for p0 in ONLINE_GRID["p0"]:
            yh = sc.inv_y(online_linear_rls(Xv, Yv, w0, lam, p0))
            e = euclidean(Pn[va], P[va] + yh).mean()
            if best_on is None or e < best_on[0]:
                best_on = (float(e), lam, p0)
    use = best_on[0] < e_off * GATE_TOL

    fit = np.concatenate([tr, va])
    sc2 = Scaler(X[fit], Y[fit])
    lr2 = RidgeLinear(ridge=ridge).fit(sc2.x(X[fit]), sc2.y(Y[fit]))
    y_off = lr2.predict(sc2.x(X[te]))
    if use:
        w02 = np.vstack([lr2.b_, lr2.w_])
        y_on = online_linear_rls(sc2.x(X[te]), sc2.y(Y[te]), w02, best_on[1], best_on[2])
        yh = sc2.inv_y(y_on)
    else:
        yh = y_off
    hp_info = {
        "val": best_on[0] if use else e_off,
        "params": {"ridge": ridge, "lam": best_on[1], "p0": best_on[2], "use_online": bool(use)},
    }
    return P[te] + yh, hp_info


def tune_krr(Xtr, Ytr, Xva, Pva, Pnext_va):
    best = None
    for gamma in KRR_GRID["gamma"]:
        for ridge in KRR_GRID["ridge"]:
            m = KernelRidge(gamma=gamma, ridge=ridge, max_train=800).fit(Xtr, Ytr)
            e = pos_error(Pnext_va, Pva, m.predict(Xva)).mean()
            if best is None or e < best["val"]:
                best = {"val": float(e), "params": {"gamma": gamma, "ridge": ridge}}
    return best


def tune_kf(Pcur, frames, tracks, Pnext, va):
    best = None
    for q in KF_GRID["q"]:
        for r in KF_GRID["r"]:
            pred = kalman_cv_predict(Pcur, frames, tracks, q=q, r=r)
            m = va & np.isfinite(pred).all(axis=1)
            e = euclidean(Pnext[m], pred[m]).mean()
            if best is None or e < best["val"]:
                best = {"val": float(e), "params": {"q": q, "r": r}}
    return best


def fit_predict(seq: str, arrays: dict, include_mlp_linrls: bool = True, save_artifacts: bool = True):
    X, Y, P, P_next = arrays["X"], arrays["Y"], arrays["P"], arrays["P_next"]
    frames, tracks = arrays["frame"], arrays["track"]
    n = len(X)
    tr, va, te = temporal_split(n, gap=3)
    sc_tune = Scaler(X[tr], Y[tr])

    print(f"\n=== {seq}: n={n} train={len(tr)} val={len(va)} test={len(te)}", flush=True)
    t0 = time.time()
    best_fls = tune_fls(X[tr], Y[tr], X[va], P[va], P_next[va], sc_tune)
    print(f"  FLS  val={best_fls['val']:.4f} {best_fls['params']} ({time.time() - t0:.1f}s)", flush=True)

    fls_val = make_fls(best_fls["params"]).fit(sc_tune.x(X[tr]), sc_tune.y(Y[tr]))
    best_on = tune_online(fls_val, sc_tune, X[va], Y[va], P[va], P_next[va])
    use_online = best_on["val"] < best_fls["val"] * GATE_TOL
    print(f"  FLS+ val={best_on['val']:.4f} {best_on['params']} use_online={use_online}", flush=True)

    best_lr = tune_lr(X[tr], Y[tr], X[va], P[va], P_next[va])
    best_krr = tune_krr(X[tr], Y[tr], X[va], P[va], P_next[va])
    best_kf = tune_kf(P, frames, tracks, P_next, np.isin(np.arange(n), va))

    fit_idx = np.concatenate([tr, va])
    sc = Scaler(X[fit_idx], Y[fit_idx])
    Xf, Yf = X[fit_idx], Y[fit_idx]
    Xz, Yz = sc.x(Xf), sc.y(Yf)
    Xte_z = sc.x(X[te])

    fls = make_fls(best_fls["params"]).fit(Xz, Yz)
    fls_params = dict(best_fls["params"])
    fls_params.update(best_on["params"])
    fls_params["rules"] = fls.n_rules()
    fls_params["use_online"] = bool(use_online)
    if save_artifacts:
        np.savez_compressed(
            C.MODEL_DIR / f"fls_{seq}.npz",
            centers=fls.centers_, sigma=fls.sigma_, W=fls.W_,
            xm=sc.xm, xs=sc.xs, ym=sc.ym, ys=sc.ys,
            params=json.dumps(fls_params),
        )

    Y_fls = sc.inv_y(fls.predict(Xte_z))
    if use_online:
        Y_fls_on = sc.inv_y(
            fls.online_rls(Xte_z, sc.y(Y[te]), lam=best_on["params"]["lam"], p0=best_on["params"]["p0"])
        )
    else:
        Y_fls_on = Y_fls

    lr = RidgeLinear(ridge=best_lr["params"]["ridge"]).fit(Xf, Yf)
    Y_lr = lr.predict(X[te])
    krr = KernelRidge(
        gamma=best_krr["params"]["gamma"], ridge=best_krr["params"]["ridge"], max_train=800
    ).fit(Xf, Yf)
    Y_krr = krr.predict(X[te])
    P_kf = kalman_cv_predict(
        P, frames, tracks, q=best_kf["params"]["q"], r=best_kf["params"]["r"]
    )[te]

    preds = {
        "persistence": P[te],
        "cv": constant_velocity(P[te], X[te][:, 3:5]),
        "mean_delta": P[te] + Y[fit_idx].mean(axis=0),
        "linear": P[te] + Y_lr,
        "krr": P[te] + Y_krr,
        "kalman": P_kf,
        "fls": P[te] + Y_fls,
        "fls_online": P[te] + Y_fls_on,
    }

    hp = [
        ("fls", best_fls, {"rules": fls.n_rules(), "use_online": use_online}),
        ("fls_online", best_on, {"rules": fls.n_rules(), "use_online": use_online}),
        ("linear", best_lr, {}),
        ("krr", best_krr, {}),
        ("kalman", best_kf, {}),
    ]

    if include_mlp_linrls:
        P_lin_rls, best_lin_rls = fit_predict_linear_rls(X, Y, P, P_next, tr, va, te)
        preds["linear_rls"] = P_lin_rls
        hp.append(("linear_rls", best_lin_rls, {}))

        val_mlp, hidden, wd = tune_mlp(X[tr], Y[tr], X[va], P[va], P_next[va], sc_tune)
        mlp_model = MLP(hidden=hidden, wd=wd).fit(Xz, Yz)
        P_mlp = P[te] + sc.inv_y(mlp_model.predict(Xte_z))
        preds["mlp"] = P_mlp
        hp.append(("mlp", {"val": val_mlp, "params": {"hidden": hidden, "wd": wd}}, {}))

    true = P_next[te]
    rows = []
    pred_out = {"frame": frames[te], "track": tracks[te], "P_cur": P[te], "P_next": true}
    for key, _ in TABLE2_METHODS:
        if key not in preds:
            continue
        pp = preds[key]
        ok = np.isfinite(pp).all(axis=1)
        e = euclidean(true[ok], pp[ok])
        s = summarize(e)
        s.update({"seq": seq, "model": key})
        rows.append(s)
        pred_out[key] = pp
        print(f"  test {key:12s} mean={s['mean']:.4f} rmse={s['rmse']:.4f}", flush=True)

    if save_artifacts:
        np.savez_compressed(C.TABLE_DIR / f"pred_{seq}.npz", **pred_out)
    return rows, hp


def write_table2(all_rows: list, seqs: list) -> None:
    table_rows = []
    md_lines = [
        "# Table 2: Main comparison — mean localization error (px)\n",
        "| Method | " + " | ".join(seqs) + " | Macro |",
        "|---|" + "---:|" * (len(seqs) + 1),
    ]
    for key, label in TABLE2_METHODS:
        sub = {r["seq"]: r["mean"] for r in all_rows if r["model"] == key}
        if not sub:
            continue
        vals = [sub[s] for s in seqs]
        macro = float(np.mean(vals))
        row_dict = {"method": label}
        for s, v in zip(seqs, vals):
            row_dict[s] = round(v, 3)
        row_dict["macro"] = round(macro, 3)
        table_rows.append(row_dict)
        cells = " | ".join(f"{v:.3f}" for v in vals)
        md_lines.append(f"| {label} | {cells} | **{macro:.3f}** |")

    with open(C.TABLE_DIR / "table2_main.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", *seqs, "macro"])
        w.writeheader()
        w.writerows(table_rows)
    (C.TABLE_DIR / "table2_main.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce Table 2 (main comparison on 6 ATR-MIRSDT sequences).")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild feature caches from raw BMP frames.")
    args = ap.parse_args()

    seqs = C.SEQUENCES
    all_rows, all_hp = [], []
    for seq in seqs:
        arrays = build_arrays(seq, rebuild=args.rebuild)
        rows, hp = fit_predict(seq, arrays, include_mlp_linrls=True, save_artifacts=True)
        all_rows.extend(rows)
        all_hp.extend([
            {"seq": seq, "model": m, "val_mean": round(v["val"], 6), "params": json.dumps({**v["params"], **extra})}
            for m, v, extra in hp
        ])

    cols = ["seq", "model", "n", "mean", "rmse", "median", "p90", "max", "hit1", "hit2", "hit3"]
    with open(C.TABLE_DIR / "main_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k]) for k in cols})

    with open(C.TABLE_DIR / "main_hparams.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seq", "model", "val_mean", "params"])
        w.writeheader()
        w.writerows(all_hp)

    write_table2(all_rows, seqs)


if __name__ == "__main__":
    main()
