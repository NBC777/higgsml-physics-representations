"""Evaluación: umbral elegido en validación (máximo AMS), métricas en prueba,
variabilidad entre semillas e intervalos bootstrap pareados.

Dos fuentes de incertidumbre se reportan por separado:
  * entre semillas de entrenamiento (desviación estándar entre réplicas);
  * muestreo del conjunto de prueba (bootstrap estratificado, mismos remuestreos para
    todas las configuraciones -> comparaciones pareadas).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import out_path
from .data import class_totals, eval_weights, renormalize_weights
from .experiments import get_split, load_preds, log
from .metrics import all_metrics, ams_at, best_ams_threshold, bkg_rejection, calibration, \
    reliability_curve

BOOT_METRICS = ["auc", "auc_w", "ap", "ams", "rej_50", "brier", "ece"]


def _weights(df, sp, protocol):
    totals = class_totals(df)
    return (eval_weights(df, sp["val"], protocol, totals),
            eval_weights(df, sp["test"], protocol, totals))


def evaluate_protocol(cfg, df, protocol, models, strategies, seeds):
    sp = get_split(cfg, df, protocol)
    y_va, y_te = df["y"].values[sp["val"]], df["y"].values[sp["test"]]
    w_va, w_te = _weights(df, sp, protocol)
    b_reg, ngrid = cfg["ams"]["b_reg"], cfg["ams"]["n_threshold_grid"]

    rows, seed0 = [], {}
    for model, strat in itertools.product(models, strategies):
        preds = load_preds(cfg, protocol, model, strat, seeds[model])
        if not preds:
            continue
        for seed, pr in enumerate(preds):
            thr, ams_val, _ = best_ams_threshold(pr["p_val"], y_va, w_va, ngrid, b_reg)
            m = all_metrics(y_te, pr["p_test"].astype(float), w_te, thr, cfg)
            m.update({"model": model, "strategy": strat, "seed": seed, "ams_val": ams_val,
                      "fit_seconds": float(pr["fit_seconds"])})
            rows.append(m)
            if seed == 0:
                seed0[(model, strat)] = (pr["p_test"].astype(float), thr)
                rc = reliability_curve(pr["p_test"].astype(float), y_te,
                                       cfg["evaluation"]["calibration_bins"])
                np.save(out_path(cfg, "metrics", protocol, f"reliability__{model}__{strat}.npy"), rc)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_path(cfg, "metrics", f"per_seed_{protocol}.csv"), index=False)

    num = [c for c in per_seed.columns if c not in ("model", "strategy", "seed")]
    g = per_seed.groupby(["model", "strategy"])[num]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    summary["n_seeds"] = per_seed.groupby(["model", "strategy"]).size()
    summary.reset_index().to_csv(out_path(cfg, "metrics", f"summary_{protocol}.csv"), index=False)

    boot = bootstrap_all(cfg, y_te, w_te, seed0, protocol)
    ci = bootstrap_ci(boot)
    ci.to_csv(out_path(cfg, "metrics", f"bootstrap_ci_{protocol}.csv"), index=False)
    paired = paired_comparisons(boot, per_seed, models, strategies)
    paired.to_csv(out_path(cfg, "metrics", f"paired_{protocol}.csv"), index=False)
    log(f"evaluación '{protocol}': {len(per_seed)} ejecuciones evaluadas")
    return per_seed, summary, ci, paired


def bootstrap_all(cfg, y, w, seed0, protocol):
    """Mismos B remuestreos estratificados para todas las configuraciones."""
    B = cfg["evaluation"]["n_bootstrap"]
    b_reg = cfg["ams"]["b_reg"]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    totals = {1: w[y == 1].sum(), 0: w[y == 0].sum()}
    res = {k: {m: np.empty(B) for m in BOOT_METRICS} for k in seed0}
    for b in range(B):
        rng = np.random.default_rng([cfg["split"]["seed"], 7, b])
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yb = y[idx]
        wb = renormalize_weights(w[idx], yb, totals)
        for k, (p, thr) in seed0.items():
            pb = p[idx]
            r = res[k]
            r["auc"][b] = roc_auc_score(yb, pb)
            r["auc_w"][b] = roc_auc_score(yb, pb, sample_weight=wb)
            r["ap"][b] = average_precision_score(yb, pb)
            r["ams"][b] = ams_at(pb, yb, wb, thr, b_reg)
            r["rej_50"][b] = bkg_rejection(pb, yb, wb, [0.5])["rej_50"]
            c = calibration(pb, yb, cfg["evaluation"]["calibration_bins"])
            r["brier"][b], r["ece"][b] = c["brier"], c["ece"]
        if (b + 1) % max(1, B // 5) == 0:
            log(f"  bootstrap {protocol}: {b + 1}/{B}")
    return res


def bootstrap_ci(boot):
    rows = []
    for (model, strat), d in boot.items():
        for m, v in d.items():
            rows.append({"model": model, "strategy": strat, "metric": m,
                         "boot_mean": v.mean(), "ci_low": np.percentile(v, 2.5),
                         "ci_high": np.percentile(v, 97.5)})
    return pd.DataFrame(rows)


def paired_comparisons(boot, per_seed, models, strategies, ref_strategy="P2", ref_model="xgb"):
    """Diferencias pareadas: (a) cada estrategia vs P2 dentro de cada modelo;
    (b) cada modelo vs XGBoost con P2. p_boot = probabilidad bootstrap bilateral."""
    pairs = [((m, s), (m, ref_strategy)) for m in models for s in strategies if s != ref_strategy]
    pairs += [((m, ref_strategy), (ref_model, ref_strategy)) for m in models if m != ref_model]
    if "P3" in strategies and "P2_nophi" in strategies:   # H3: ¿sin/cos mejora sobre quitar phi?
        pairs += [((m, "P3"), (m, "P2_nophi")) for m in models]
    rows = []
    for a, b in pairs:
        if a not in boot or b not in boot:
            continue
        for met in BOOT_METRICS:
            d = boot[a][met] - boot[b][met]
            sa = per_seed[(per_seed.model == a[0]) & (per_seed.strategy == a[1])].set_index("seed")
            sb = per_seed[(per_seed.model == b[0]) & (per_seed.strategy == b[1])].set_index("seed")
            met_seed = met if met in sa.columns else None
            seed_diff = (sa[met_seed] - sb[met_seed]).dropna() if met_seed else pd.Series(dtype=float)
            rows.append({
                "A": f"{a[0]}/{a[1]}", "B": f"{b[0]}/{b[1]}", "metric": met,
                "diff_boot_mean": d.mean(),
                "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                "p_boot": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
                "seed_diff_mean": seed_diff.mean() if len(seed_diff) else np.nan,
                "seed_diff_sd": seed_diff.std(ddof=1) if len(seed_diff) > 1 else np.nan,
                "n_paired_seeds": int(len(seed_diff)),
            })
    return pd.DataFrame(rows)
