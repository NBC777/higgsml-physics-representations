"""Curvas de aprendizagem: a estrutura física da representação ajuda quando há poucos
dados? Para cada fração do treino, várias subamostras estratificadas (Label x jets);
as mesmas subamostras são usadas para todas as estratégias (comparação pareada).
Validação e prova são sempre os conjuntos completos.

Os hiperparâmetros de cada estratégia são os escolhidos com o treino completo
(o número de árvores do XGBoost se ajusta por parada antecipada); isso deve ser
declarado: favorece ligeiramente os regimes grandes, igualmente para todas as estratégias.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .config import out_path
from .data import class_totals, eval_weights
from .experiments import FeatureCache, best_params, get_split, log
from .metrics import ams_at, best_ams_threshold
from .models import build_estimator, fit_estimator, predict_proba

# variantes de LR: (rótulo, estratégia, log, ressonância)
LR_VARIANTS = [("lr_L0", "P2", False, False), ("lr_L2", "P2", True, True),
               ("lr_L3", "P4_canon", True, True)]


def _subsample(df, train_idx, frac, rep, seed):
    if frac >= 1.0:
        return train_idx
    rng = np.random.default_rng([seed, 31, int(frac * 1e6), rep])
    strat = (df["y"].values[train_idx] * 10 + df["jet_cat"].values[train_idx])
    out = []
    for g in np.unique(strat):
        idx = train_idx[strat == g]
        n = max(2, int(round(frac * len(idx))))
        out.append(rng.choice(idx, n, replace=False))
    return np.sort(np.concatenate(out))


def run_learning_curves(cfg, df, fc: FeatureCache):
    lc = cfg["learning_curves"]
    sp = get_split(cfg, df, "random")
    y = df["y"].values
    tot = class_totals(df)
    w_va = eval_weights(df, sp["val"], "random", tot)
    w_te = eval_weights(df, sp["test"], "random", tot)
    y_va, y_te = y[sp["val"]], y[sp["test"]]
    path = out_path(cfg, "metrics", "learning_curves_runs.csv")
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    key = lambda r: (r["config"], r["frac"], r["rep"])
    done_keys = {key(r) for _, r in done.iterrows()} if len(done) else set()

    configs = []
    if "xgb" in lc["models"]:
        configs += [(f"xgb_{s}", "xgb", s, False, False) for s in lc["strategies"]]
    if "lr" in lc["models"]:
        configs += [(n, "lr", s, lg, rs) for n, s, lg, rs in LR_VARIANTS]
    C_lr = best_params(cfg, "lr", "P2")["C"] if "lr" in lc["models"] else None

    new = []
    for frac, reps in zip(lc["fractions"], lc["reps"]):
        for rep in range(reps):
            tr = _subsample(df, sp["train"], frac, rep, cfg["split"]["seed"])
            for name, model, strat, lg, rs in configs:
                if (name, frac, rep) in done_keys:
                    continue
                X, _ = fc.get(strat, lg, rs)
                params = {"C": C_lr} if model == "lr" else best_params(cfg, model, strat)
                t0 = time.time()
                est = build_estimator(model, params, X, seed=rep, cfg=cfg)
                fit_estimator(est, model, X.iloc[tr], y[tr], seed=rep)
                pv = predict_proba(est, X.iloc[sp["val"]])
                pt = predict_proba(est, X.iloc[sp["test"]])
                thr = best_ams_threshold(pv, y_va, w_va, cfg["ams"]["n_threshold_grid"],
                                         cfg["ams"]["b_reg"])[0]
                new.append({"config": name, "model": model, "strategy": strat, "frac": frac,
                            "rep": rep, "n_train": len(tr),
                            "auc": roc_auc_score(y_te, pt),
                            "auc_w": roc_auc_score(y_te, pt, sample_weight=w_te),
                            "ams": ams_at(pt, y_te, w_te, thr, cfg["ams"]["b_reg"]),
                            "seconds": time.time() - t0})
            if new:   # grava a cada réplica: permite retomar
                pd.concat([done, pd.DataFrame(new)]).to_csv(path, index=False)
            log(f"  curvas: fração {frac}, réplica {rep + 1}/{reps}")
    runs = pd.read_csv(path)
    summary = paired_vs_reference(runs)
    summary.to_csv(out_path(cfg, "metrics", "learning_curves_paired.csv"), index=False)
    log("curvas de aprendizagem completadas")
    return runs, summary


def paired_vs_reference(runs: pd.DataFrame) -> pd.DataFrame:
    """Diferença pareada (mesma subamostra) de cada configuração contra a referência
    da sua família (xgb_P2 e lr_L0), com IC t de Student sobre as réplicas."""
    rows = []
    for fam, ref in [("xgb", "xgb_P2"), ("lr", "lr_L0")]:
        r = runs[runs.model == fam]
        if ref not in set(r.config):
            continue
        for (cfg_name, frac), g in r.groupby(["config", "frac"]):
            base = r[(r.config == ref) & (r.frac == frac)].set_index("rep")
            g = g.set_index("rep")
            common = g.index.intersection(base.index)
            for met in ("auc", "auc_w", "ams"):
                d = (g.loc[common, met] - base.loc[common, met]).values
                n = len(d)
                m = d.mean() if n else np.nan
                if n > 1:
                    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                else:
                    half = np.nan
                rows.append({"family": fam, "config": cfg_name, "reference": ref, "frac": frac,
                             "n_train": int(g["n_train"].iloc[0]), "metric": met,
                             "value_mean": g.loc[common, met].mean(), "diff_mean": m,
                             "ci_low": m - half, "ci_high": m + half, "n_reps": n})
    return pd.DataFrame(rows)
