"""Métricas: AMS, discriminación (con y sin pesos), métricas de física de altas
energías, punto de operación y calibración."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-12


# AMS
def ams(s: np.ndarray | float, b: np.ndarray | float, b_reg: float = 10.0):
    """Approximate Median Significance (definición del desafío HiggsML)."""
    s = np.asarray(s, dtype=float)
    b = np.asarray(b, dtype=float)
    val = 2.0 * ((s + b + b_reg) * np.log1p(s / (b + b_reg)) - s)
    return np.sqrt(np.clip(val, 0, None))


def selected_yields(score, y, w, thresholds):
    """s(t), b(t) = sumas de pesos con score > t, vectorizado sobre umbrales."""
    order = np.argsort(-score, kind="mergesort")
    sc = score[order]
    ws = np.where(y[order] == 1, w[order], 0.0)
    wb = np.where(y[order] == 0, w[order], 0.0)
    cs = np.concatenate([[0.0], np.cumsum(ws)])
    cb = np.concatenate([[0.0], np.cumsum(wb)])
    # nº de eventos con score > t  (sc está en orden decreciente)
    n_above = np.searchsorted(-sc, -np.asarray(thresholds), side="left")
    return cs[n_above], cb[n_above]


def threshold_grid(score_val: np.ndarray, n: int) -> np.ndarray:
    qs = np.linspace(0.5, 0.999, n)          # el óptimo del AMS está en la cola de alta puntuación
    return np.unique(np.quantile(score_val, qs))


def best_ams_threshold(score_val, y_val, w_val, n_grid=400, b_reg=10.0):
    """Umbral que maximiza el AMS en validación. Devuelve (umbral, AMS_val, curva)."""
    grid = threshold_grid(score_val, n_grid)
    s, b = selected_yields(score_val, y_val, w_val, grid)
    a = ams(s, b, b_reg)
    k = int(np.argmax(a))
    return float(grid[k]), float(a[k]), (grid, a)


def ams_at(score, y, w, thr, b_reg=10.0) -> float:
    sel = score > thr
    return float(ams(w[sel & (y == 1)].sum(), w[sel & (y == 0)].sum(), b_reg))


# discriminación HEP
def weighted_efficiencies(score, y, w):
    """eps_S, eps_B (ponderadas) y nº de eventos de fondo sin pesos, por umbral."""
    order = np.argsort(-score, kind="mergesort")
    ys, ws = y[order], w[order]
    cs = np.cumsum(np.where(ys == 1, ws, 0.0))
    cb = np.cumsum(np.where(ys == 0, ws, 0.0))
    nb = np.cumsum(ys == 0)
    return cs / max(cs[-1], EPS), cb / max(cb[-1], EPS), nb


def bkg_rejection(score, y, w, eps_s_targets) -> dict[str, float]:
    es, eb, _ = weighted_efficiencies(score, y, w)
    out = {}
    for t in eps_s_targets:
        k = int(np.searchsorted(es, t, side="left"))
        k = min(k, len(eb) - 1)
        out[f"rej_{int(round(100 * t))}"] = float(1.0 / eb[k]) if eb[k] > 0 else float("nan")
    return out


def max_sic(score, y, w, min_bkg_events=50) -> float:
    """max eps_S / sqrt(eps_B), exigiendo un mínimo de eventos de fondo (sin pesos)
    seleccionados para evitar la divergencia por fluctuaciones de pocos eventos."""
    es, eb, nb = weighted_efficiencies(score, y, w)
    ok = (nb >= min_bkg_events) & (eb > 0)
    if not ok.any():
        return float("nan")
    return float(np.max(es[ok] / np.sqrt(eb[ok])))


#punto de operación
def operating_point(score, y, w, thr, b_reg=10.0) -> dict[str, float]:
    pred = score > thr
    tp = int(np.sum(pred & (y == 1)));  fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    s = float(w[pred & (y == 1)].sum()); b = float(w[pred & (y == 0)].sum())
    return {
        "threshold": float(thr), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accepted_frac": (tp + fp) / len(y),
        "precision": prec, "recall": rec, "specificity": spec,
        "f1": 2 * prec * rec / max(prec + rec, EPS),
        "balanced_acc": 0.5 * (rec + spec), "accuracy": (tp + tn) / len(y),
        "s_yield": s, "b_yield": b, "purity_weighted": s / max(s + b, EPS),
        "ams": float(ams(s, b, b_reg)),
    }


#  calibración
def calibration(p, y, n_bins=15) -> dict[str, float]:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        m = idx == k
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"brier": brier, "logloss": logloss, "ece": float(ece)}


def reliability_curve(p, y, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = idx == k
        if m.sum() > 0:
            pk, yk, n = p[m].mean(), y[m].mean(), int(m.sum())
            se = np.sqrt(max(yk * (1 - yk), 1e-12) / n)
            rows.append((pk, yk, se, n))
    return np.array(rows)


#  resumen
def all_metrics(y, p, w, thr, cfg) -> dict[str, float]:
    ev = cfg["evaluation"]
    out = {
        "auc": float(roc_auc_score(y, p)),
        "auc_w": float(roc_auc_score(y, p, sample_weight=w)),
        "ap": float(average_precision_score(y, p)),
        "ap_w": float(average_precision_score(y, p, sample_weight=w)),
        "sic_max": max_sic(p, y, w, ev["sic_min_bkg_events"]),
    }
    out.update(bkg_rejection(p, y, w, ev["eps_s"]))
    out.update(operating_point(p, y, w, thr, cfg["ams"]["b_reg"]))
    out.update(calibration(p, y, ev["calibration_bins"]))
    return out
