# -*- coding: utf-8 -*-
"""Reproduce Table 3 and Section 5.4 rule-count sweep:
  1. Input ablation: Motion only (2-D), Appearance only (3-D), All five inputs (5-D);
  2. Consequent & antecedent ablation: Cluster + mean, Grid + LS (3^5 = 243 rules),
     One rule/sample (capped at 300);
  3. Clustering radius sweep r in [0.15, 2.0] (Section 5.4).

Outputs:
  results/tables/table3_ablation.csv & table3_ablation.md
  results/tables/ablation_inputs.csv, rules_ablation.csv, rules_sweep.csv
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import config as C
from src.experiment import Scaler, build_arrays, temporal_split
from src.fls import OptimalFLS
from src.metrics import euclidean

spec = importlib.util.spec_from_file_location("main02", ROOT / "scripts" / "02_main_comparison.py")
m02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m02)

SUBSETS = {
    "motion": ("Motion only (2-D)", [3, 4]),
    "appearance": ("Appearance only (3-D)", [0, 1, 2]),
    "full": ("All five inputs", [0, 1, 2, 3, 4]),
}
RADII = [0.15, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]


def load_saved_fls_params(seq: str) -> dict:
    p = C.MODEL_DIR / f"fls_{seq}.npz"
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found. Run scripts/02_main_comparison.py first.")
    z = np.load(p, allow_pickle=False)
    return json.loads(str(z["params"].item()))


def fit_eval_variant(X, Y, P, Pn, tr, va, te, hp, **over):
    fit = np.r_[tr, va]
    sc = Scaler(X[fit], Y[fit])
    kw = dict(
        rule_mode="cluster",
        radius=hp["radius"],
        sigma_mode=hp["sigma_mode"],
        sigma_alpha=hp["sigma_alpha"],
        ridge=hp["ridge"],
        refine=True,
    )
    kw.update(over)
    f = OptimalFLS(**kw).fit(sc.x(X[fit]), sc.y(Y[fit]))
    yh = sc.inv_y(f.predict(sc.x(X[te])))
    e = float(euclidean(Pn[te], P[te] + yh).mean())
    return e, f.n_rules()


def main() -> None:
    input_rows = []
    rule_abl_rows = []
    sweep_rows = []

    for seq in C.SEQUENCES:
        a = build_arrays(seq)
        X, Y, P, Pn = a["X"], a["Y"], a["P"], a["P_next"]
        tr, va, te = temporal_split(len(X), gap=3)

        # Part A: Input subset ablation (gated FLS+RLS per subset)
        for key, (label, idx) in SUBSETS.items():
            Xs = X[:, idx]
            sc = Scaler(Xs[tr], Y[tr])
            best = m02.tune_fls(Xs[tr], Y[tr], Xs[va], P[va], Pn[va], sc)
            fval = m02.make_fls(best["params"]).fit(sc.x(Xs[tr]), sc.y(Y[tr]))
            on = m02.tune_online(fval, sc, Xs[va], Y[va], P[va], Pn[va])
            use_on = on["val"] < best["val"] * m02.GATE_TOL
            fit = np.r_[tr, va]
            sc2 = Scaler(Xs[fit], Y[fit])
            f = m02.make_fls(best["params"]).fit(sc2.x(Xs[fit]), sc2.y(Y[fit]))
            Xte = sc2.x(Xs[te])
            yo = sc2.inv_y(f.predict(Xte))
            if use_on:
                yon = sc2.inv_y(
                    f.online_rls(Xte, sc2.y(Y[te]), lam=on["params"]["lam"], p0=on["params"]["p0"])
                )
            else:
                yon = yo
            eo = float(euclidean(Pn[te], P[te] + yo).mean())
            eon = float(euclidean(Pn[te], P[te] + yon).mean())
            input_rows.append({
                "seq": seq, "inputs": key, "label": label, "dim": len(idx),
                "rules": f.n_rules(), "use_online": bool(use_on),
                "test_off": round(eo, 5), "test_on": round(eon, 5),
            })
            print(f"{seq:7s} {key:10s} rules={f.n_rules():4d} off={eo:.4f} on={eon:.4f}", flush=True)

        # Part B: Consequent / Antecedent ablation & radius sweep
        hp = load_saved_fls_params(seq)
        variants = [
            ("cluster+LS", "Cluster + LS (offline)", {}),
            ("cluster+mean", "Cluster + mean", {"refine": False}),
            ("grid+LS", "Grid + LS", {"rule_mode": "grid", "n_labels": 3}),
            ("sample+LS", "One rule/sample", {"rule_mode": "sample", "max_rules": 300}),
        ]
        for key, label, over in variants:
            e, n_rules = fit_eval_variant(X, Y, P, Pn, tr, va, te, hp, **over)
            rule_abl_rows.append({
                "seq": seq, "variant": key, "label": label,
                "rules": n_rules, "test_mean": round(e, 5),
            })

        for r in RADII:
            e, n_rules = fit_eval_variant(X, Y, P, Pn, tr, va, te, hp, radius=r)
            sweep_rows.append({"seq": seq, "radius": r, "rules": n_rules, "test_mean": round(e, 5)})

    with open(C.TABLE_DIR / "ablation_inputs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(input_rows[0]))
        w.writeheader()
        w.writerows(input_rows)
    with open(C.TABLE_DIR / "rules_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rule_abl_rows[0]))
        w.writeheader()
        w.writerows(rule_abl_rows)
    with open(C.TABLE_DIR / "rules_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0]))
        w.writeheader()
        w.writerows(sweep_rows)

    # Assemble unified Table 3 matching the paper layout
    seqs = C.SEQUENCES
    t3_rows = []
    for key in ("motion", "appearance", "full"):
        label = SUBSETS[key][0]
        vals = [next(r["test_on"] for r in input_rows if r["seq"] == s and r["inputs"] == key) for s in seqs]
        t3_rows.append((label, vals))
    for key, label in (("cluster+mean", "Cluster + mean"), ("grid+LS", "Grid + LS"), ("sample+LS", "One rule/sample")):
        vals = [next(r["test_mean"] for r in rule_abl_rows if r["seq"] == s and r["variant"] == key) for s in seqs]
        t3_rows.append((label, vals))

    csv_t3 = []
    md_lines = [
        "# Table 3: Input and consequent/antecedent ablation (mean error, px)\n",
        "| Configuration | " + " | ".join(seqs) + " | Macro |",
        "|---|" + "---:|" * (len(seqs) + 1),
    ]
    for label, vals in t3_rows:
        macro = float(np.mean(vals))
        d_row = {"configuration": label, **{s: round(v, 3) for s, v in zip(seqs, vals)}, "macro": round(macro, 3)}
        csv_t3.append(d_row)
        md_lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | **{macro:.3f}** |")

    with open(C.TABLE_DIR / "table3_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["configuration", *seqs, "macro"])
        w.writeheader()
        w.writerows(csv_t3)
    (C.TABLE_DIR / "table3_ablation.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
