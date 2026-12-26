"""Búsqueda de hiperparámetros, entrenamiento por semillas y almacenamiento de
predicciones. Cada ejecución guarda sus salidas en disco y se reanuda si existen
(se puede interrumpir y relanzar sin repetir trabajo)."""
from __future__ import annotations

import json
import time
import zlib

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from .config import out_path
from .data import class_totals, eval_weights, official_split, random_split
from .features import make_features
from .models import build_estimator, fit_estimator, predict_proba, sample_params


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2**31)


class FeatureCache:
    """Las transformaciones de features.py no dependen de los datos: se calculan una vez."""

    def __init__(self, df):
        self.df = df
        self._c = {}

    def get(self, strategy, log_=False, resonance=False):
        key = (strategy, log_, resonance)
        if key not in self._c:
            X, groups = make_features(self.df, strategy, log=log_, resonance=resonance)
            self._c[key] = (X.astype(np.float32), groups)
        return self._c[key]


def get_split(cfg, df, protocol):
    path = out_path(cfg, "preds", protocol, "split.npz")
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in ("train", "val", "test")}
    sp = official_split(df) if protocol == "official" else \
        random_split(df, cfg["split"]["seed"], cfg["split"]["fractions"])
    np.savez(path, **sp)
    return sp


#  búsqueda
def tune(cfg, df, fc: FeatureCache, model: str, strategy: str) -> dict:
    path = out_path(cfg, "tuning", f"{model}__{strategy}.json")
    if path.exists():
        return json.loads(path.read_text())
    tcfg = cfg["tuning"]
    sp = get_split(cfg, df, "random")
    X, _ = fc.get(strategy)
    y = df["y"].values
    rng = np.random.default_rng(stable_seed(tcfg["seed"], model, strategy))
    tr = sp["train"]
    if len(tr) > tcfg["n_tune_rows"]:
        tr = np.sort(rng.choice(tr, tcfg["n_tune_rows"], replace=False))
    va = sp["val"]
    w_va = eval_weights(df, va, "random", class_totals(df))
    trials = []
    for i in range(tcfg["n_iter"]):
        params = sample_params(model, rng)
        t0 = time.time()
        est = build_estimator(model, params, X, seed=0, cfg=cfg)
        fit_estimator(est, model, X.iloc[tr], y[tr], seed=0)
        p = predict_proba(est, X.iloc[va])
        score = {"auc": roc_auc_score(y[va], p),
                 "auc_w": roc_auc_score(y[va], p, sample_weight=w_va),
                 "logloss": -log_loss(y[va], np.clip(p, 1e-7, 1 - 1e-7))}[tcfg["selection_metric"]]
        rec = {"params": params, "score": float(score), "seconds": time.time() - t0}
        if model == "xgb":
            rec["best_iteration"] = int(est.best_iteration)
        trials.append(rec)
        log(f"  tune {model}/{strategy} {i + 1}/{tcfg['n_iter']}: {score:.5f}")
    best = max(trials, key=lambda r: r["score"])
    res = {"model": model, "strategy": strategy, "selection_metric": tcfg["selection_metric"],
           "n_iter": tcfg["n_iter"], "n_tune_rows": int(len(tr)), "best": best, "trials": trials}
    path.write_text(json.dumps(res, indent=2, default=str))
    return res


def best_params(cfg, model, strategy) -> dict:
    res = json.loads(out_path(cfg, "tuning", f"{model}__{strategy}.json").read_text())
    p = dict(res["best"]["params"])
    if "hidden_layer_sizes" in p:
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
    return p


#  entrenamiento final
def pred_path(cfg, protocol, model, strategy, seed):
    return out_path(cfg, "preds", protocol, f"{model}__{strategy}__seed{seed}.npz")


def train_and_predict(cfg, df, fc, protocol, model, strategy, n_seeds):
    sp = get_split(cfg, df, protocol)
    X, _ = fc.get(strategy)
    y = df["y"].values
    params = best_params(cfg, model, strategy)
    for seed in range(n_seeds):
        path = pred_path(cfg, protocol, model, strategy, seed)
        if path.exists():
            continue
        t0 = time.time()
        est = build_estimator(model, params, X, seed=seed, cfg=cfg)
        fit_estimator(est, model, X.iloc[sp["train"]], y[sp["train"]], seed=seed)
        out = {"p_val": predict_proba(est, X.iloc[sp["val"]]).astype(np.float32),
               "p_test": predict_proba(est, X.iloc[sp["test"]]).astype(np.float32),
               "fit_seconds": time.time() - t0}
        if model == "xgb":
            out["best_iteration"] = int(est.best_iteration)
            est.get_booster().save_model(
                str(out_path(cfg, "models", protocol, f"xgb__{strategy}__seed{seed}.json")))
        np.savez(path, **out)
        log(f"  {protocol} {model}/{strategy} seed {seed}: {out['fit_seconds']:.0f} s")


def load_preds(cfg, protocol, model, strategy, n_seeds):
    res = []
    for seed in range(n_seeds):
        p = pred_path(cfg, protocol, model, strategy, seed)
        if p.exists():
            res.append(dict(np.load(p)))
    return res
