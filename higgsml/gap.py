"""¿De dónde viene la ganancia no lineal? Escalera de modelos logísticos con
representaciones físicamente motivadas, comparada con XGBoost (P2).

Escalones (cada uno añade una sola idea):
  L0  LR, P2                                   línea base lineal
  L1  + log1p de masas y momentos               colas pesadas
  L2  + |m_MMC - m_H|, |m_MMC - m_Z|            ventana de resonancia (no monotonía)
  L3  + canonización por simetría (P4_canon)    ángulos relativos
  L4  + un modelo por categoría de jets         topología
  A1  modelo aditivo (bins por cuantiles), P2   no linealidad univariada genérica
  A2  aditivo + resonancia + canon + categorías
Fracción de la brecha cerrada = (m_k - m_L0) / (m_XGB - m_L0), con IC bootstrap pareado.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import out_path
from .data import class_totals, eval_weights, renormalize_weights
from .experiments import FeatureCache, get_split, load_preds, log
from .metrics import ams_at, best_ams_threshold
from .models import ladder_estimator

LADDER = [
    ("L0", "lr", "P2", False, False),
    ("L1", "lr", "P2", True, False),
    ("L2", "lr", "P2", True, True),
    ("L3", "lr", "P4_canon", True, True),
    ("L4", "lr_percat", "P4_canon", True, True),
    ("A1", "additive", "P2", False, False),
    ("A2", "additive_percat", "P4_canon", False, True),
]


def run_gap(cfg, df, fc: FeatureCache):
    gcfg = cfg["gap"]
    sp = get_split(cfg, df, "random")
    y = df["y"].values
    totals = class_totals(df)
    w_va = eval_weights(df, sp["val"], "random", totals)
    w_te = eval_weights(df, sp["test"], "random", totals)
    rng = np.random.default_rng([cfg["split"]["seed"], 19])
    tr_sub = np.sort(rng.choice(sp["train"], min(cfg["tuning"]["n_tune_rows"], len(sp["train"])),
                                replace=False))
    preds = {}
    for name, kind, strat, lg, res in LADDER:
        path = out_path(cfg, "preds", "gap", f"{name}.npz")
        if path.exists():
            z = np.load(path)
            preds[name] = (z["p_val"], z["p_test"])
            continue
        X, _ = fc.get(strat, lg, res)
        t0 = time.time()
        best_C, best_auc = None, -1
        for C in gcfg["C_grid"]:   # C elegido en validación con una submuestra de entrenamiento
            est = ladder_estimator(kind, C, X, gcfg["n_bins"]).fit(X.iloc[tr_sub], y[tr_sub])
            a = roc_auc_score(y[sp["val"]], est.predict_proba(X.iloc[sp["val"]])[:, 1])
            if a > best_auc:
                best_C, best_auc = C, a
        est = ladder_estimator(kind, best_C, X, gcfg["n_bins"]).fit(X.iloc[sp["train"]],
                                                                     y[sp["train"]])
        pv = est.predict_proba(X.iloc[sp["val"]])[:, 1]
        pt = est.predict_proba(X.iloc[sp["test"]])[:, 1]
        np.savez(path, p_val=pv, p_test=pt, C=best_C)
        preds[name] = (pv, pt)
        log(f"gap {name} ({kind}, {strat}, log={lg}, res={res}): C={best_C}, "
            f"{time.time() - t0:.0f} s")

    ref = load_preds(cfg, "random", "xgb", "P2", 1)
    if not ref:
        raise RuntimeError("Ejecute primero 'train' para XGBoost/P2 (referencia de la brecha).")
    preds["XGB_P2"] = (ref[0]["p_val"], ref[0]["p_test"])

    y_va, y_te = y[sp["val"]], y[sp["test"]]
    thr = {k: best_ams_threshold(v[0], y_va, w_va, cfg["ams"]["n_threshold_grid"],
                                 cfg["ams"]["b_reg"])[0] for k, v in preds.items()}

    def metrics(idx, w):
        out = {}
        for k, (_, pt) in preds.items():
            p = pt[idx]
            out[k] = {"auc": roc_auc_score(y_te[idx], p),
                      "auc_w": roc_auc_score(y_te[idx], p, sample_weight=w),
                      "ams": ams_at(p, y_te[idx], w, thr[k], cfg["ams"]["b_reg"])}
        return out

    full = metrics(np.arange(len(y_te)), w_te)
    B = cfg["evaluation"]["n_bootstrap"]
    pos, neg = np.where(y_te == 1)[0], np.where(y_te == 0)[0]
    tot = {1: w_te[y_te == 1].sum(), 0: w_te[y_te == 0].sum()}
    boots = []
    for b in range(B):
        r = np.random.default_rng([cfg["split"]["seed"], 23, b])
        idx = np.concatenate([r.choice(pos, len(pos)), r.choice(neg, len(neg))])
        boots.append(metrics(idx, renormalize_weights(w_te[idx], y_te[idx], tot)))

    rows = []
    for k in [s[0] for s in LADDER] + ["XGB_P2"]:
        row = {"step": k}
        for m in ("auc", "auc_w", "ams"):
            row[m] = full[k][m]
            vals = np.array([bb[k][m] for bb in boots])
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = np.percentile(vals, [2.5, 97.5])
            gap = np.array([(bb[k][m] - bb["L0"][m]) / (bb["XGB_P2"][m] - bb["L0"][m])
                            for bb in boots])
            row[f"{m}_gap_closed"] = (full[k][m] - full["L0"][m]) / \
                                     (full["XGB_P2"][m] - full["L0"][m])
            row[f"{m}_gap_ci_low"], row[f"{m}_gap_ci_high"] = np.percentile(gap, [2.5, 97.5])
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out_path(cfg, "metrics", "gap_ladder.csv"), index=False)
    log("escalera de la brecha no lineal completada")
    return res
