"""Interpretabilidad (TreeSHAP exacto de XGBoost, agrupado por observable físico),
estabilidad del ranking frente a una referencia nula entre réplicas, y prueba de
invariancia del clasificador bajo las simetrías de las colisiones pp."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import kendalltau, spearmanr, weightedtau
from sklearn.metrics import roc_auc_score

from .config import out_path
from .data import ETA_VARS, PHI_VARS, SENTINEL
from .experiments import get_split, log
from .features import make_features, met_phi_centrality_odd, observables, wrap_angle


def _booster(cfg, strategy, seed, protocol="random"):
    bst = xgb.Booster()
    bst.load_model(str(out_path(cfg, "models", protocol, f"xgb__{strategy}__seed{seed}.json")))
    npz = np.load(out_path(cfg, "preds", protocol, f"xgb__{strategy}__seed{seed}.npz"))
    return bst, int(npz["best_iteration"])


def grouped_shap(bst, best_it, X: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """Contribuciones SHAP (log-odds) sumadas por observable de origen. Las columnas
    sin(phi), cos(phi), Delta-phi, indicadores y one-hot se asignan a su observable;
    los observables ausentes en una estrategia reciben contribución 0."""
    contrib = bst.predict(xgb.DMatrix(X), pred_contribs=True,
                          iteration_range=(0, best_it + 1))[:, :-1]   # última col = sesgo
    out = pd.DataFrame(0.0, index=X.index, columns=observables())
    for j, col in enumerate(X.columns):
        out[groups[col]] += contrib[:, j]
    return out


def rank_agreement(a: np.ndarray, b: np.ndarray, ks=(5, 10)) -> dict:
    r = {"spearman": spearmanr(a, b).statistic, "kendall": kendalltau(a, b).statistic,
         "weighted_tau": weightedtau(a, b).statistic}
    for k in ks:
        ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
        r[f"top{k}"] = len(ta & tb) / k
    return r


def run_interpretability(cfg, df, strategies, n_seeds):
    icfg = cfg["interpretability"]
    sp = get_split(cfg, df, "random")
    rng = np.random.default_rng([cfg["split"]["seed"], 11])
    rows = rng.choice(sp["test"], min(icfg["n_shap_rows"], len(sp["test"])), replace=False)
    sub = df.iloc[np.sort(rows)]

    imp = {}  # (strategy, seed) -> vector de 30 importancias
    obs_all = observables()
    present = {}  # strategy -> máscara de los observables que la representación contiene
    for strat in strategies:
        X, groups = make_features(sub, strat)
        present[strat] = np.isin(obs_all, list(set(groups.values())))
        for seed in range(n_seeds):
            try:
                bst, it = _booster(cfg, strat, seed)
            except Exception:
                continue
            G = grouped_shap(bst, it, X, groups)
            imp[(strat, seed)] = G.abs().mean().values
            if seed == 0:
                np.savez_compressed(out_path(cfg, "interpret", f"shap_sample__{strat}.npz"),
                                    shap=G.values.astype(np.float32),
                                    values=sub[observables()].replace(SENTINEL, np.nan).values
                                    .astype(np.float32),
                                    labels=sub["y"].values, observables=np.array(observables()))
    if not imp:
        log("sin modelos XGBoost guardados: se omite interpretabilidad")
        return None
    obs = observables()
    imp_df = pd.DataFrame([{"strategy": s, "seed": k, **dict(zip(obs, v))}
                           for (s, k), v in imp.items()])
    imp_df.to_csv(out_path(cfg, "interpret", "importance_by_seed.csv"), index=False)

    # concordancia dentro (nulo) y entre estrategias
    ks = tuple(icfg["top_k"])
    recs = []
    keys = list(imp)
    for (a, b) in itertools.combinations(keys, 2):
        kind = "within" if a[0] == b[0] else "between"
        pair = a[0] if kind == "within" else "|".join(sorted([a[0], b[0]]))
        # solo los observables presentes en ambas representaciones: un observable ausente
        # (p. ej., los phi en P2_nophi) tiene importancia 0 por construcción, no por el modelo
        m = present[a[0]] & present[b[0]]
        recs.append({"kind": kind, "pair": pair, "seed_a": a[1], "seed_b": b[1],
                     "n_observables": int(m.sum()), **rank_agreement(imp[a][m], imp[b][m], ks)})
    agree = pd.DataFrame(recs)
    agree.to_csv(out_path(cfg, "interpret", "rank_agreement_pairs.csv"), index=False)

    # prueba de permutación: ¿la concordancia entre A y B es menor que dentro?
    tests = []
    strats = sorted({s for s, _ in keys})
    for A, B in itertools.combinations(strats, 2):
        m = present[A] & present[B]
        vecs = [imp[k][m] for k in keys if k[0] in (A, B)]
        lab = np.array([k[0] for k in keys if k[0] in (A, B)])
        if (lab == A).sum() < 2 or (lab == B).sum() < 2:
            continue
        R = np.array([[spearmanr(u, v).statistic for v in vecs] for u in vecs])
        def stat(l):
            same = (l[:, None] == l[None, :]) & ~np.eye(len(l), dtype=bool)
            diff = l[:, None] != l[None, :]
            return R[same].mean() - R[diff].mean()
        obs_stat = stat(lab)
        prng = np.random.default_rng([cfg["split"]["seed"], 13])
        perm = np.array([stat(prng.permutation(lab)) for _ in range(icfg["n_permutations"])])
        tests.append({"A": A, "B": B, "within_minus_between_rho": obs_stat,
                      "p_perm": float((1 + (perm >= obs_stat).sum()) / (1 + len(perm))),
                      "n_A": int((lab == A).sum()), "n_B": int((lab == B).sum()),
                      "n_observables": int(m.sum())})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_path(cfg, "interpret", "stability_permutation_tests.csv"), index=False)

    summ = agree.groupby(["kind", "pair"]).agg(["median", lambda x: np.percentile(x, 5),
                                                lambda x: np.percentile(x, 95)])
    summ.to_csv(out_path(cfg, "interpret", "rank_agreement_summary.csv"))
    phi_share = imp_df.assign(phi_block=imp_df[PHI_VARS].sum(axis=1) / imp_df[obs].sum(axis=1))
    phi_share.groupby("strategy")["phi_block"].describe().to_csv(
        out_path(cfg, "interpret", "phi_block_share.csv"))
    log(f"interpretabilidad: {len(imp)} modelos, {len(agree)} pares comparados")
    return agree, tests


# simetrías
def _rotate(sub: pd.DataFrame, alpha: float) -> pd.DataFrame:
    out = sub.copy()
    for c in PHI_VARS:
        m = out[c] != SENTINEL
        out.loc[m, c] = wrap_angle(out.loc[m, c].values + alpha)
    return out


def _reflect(sub: pd.DataFrame) -> pd.DataFrame:
    """Rotación de pi alrededor de un eje transverso: (eta, phi) -> (-eta, -phi).
    Las variables DER son invariantes bajo esta operación, salvo DER_met_phi_centrality
    si el archivo usa la definición F1 (sin factor de signo): entonces cambia de signo."""
    out = sub.copy()
    for c in ETA_VARS + PHI_VARS:
        m = out[c] != SENTINEL
        out.loc[m, c] = -out.loc[m, c].values
    if met_phi_centrality_odd():
        c = "DER_met_phi_centrality"
        m = out[c] != SENTINEL
        out.loc[m, c] = -out.loc[m, c].values
    return out


def run_symmetry(cfg, df, strategies):
    """Cuánto cambia la predicción del XGBoost (semilla 0) al transformar los eventos
    de prueba por una simetría exacta. Un clasificador físicamente consistente debería
    ser (casi) invariante; P4_canon lo es por construcción."""
    scfg = cfg["symmetry"]
    sp = get_split(cfg, df, "random")
    rng = np.random.default_rng([cfg["split"]["seed"], 17])
    rows = np.sort(rng.choice(sp["test"], min(scfg["n_rows"], len(sp["test"])), replace=False))
    sub = df.iloc[rows]
    y = sub["y"].values
    alphas = rng.uniform(-np.pi, np.pi, scfg["n_rotations"])
    recs = []
    for strat in strategies:
        try:
            bst, it = _booster(cfg, strat, 0)
        except Exception:
            continue
        pred = lambda d: bst.predict(xgb.DMatrix(make_features(d, strat)[0]),
                                     iteration_range=(0, it + 1))
        p0 = pred(sub)
        transforms = [(f"rotacion_{a:+.2f}", _rotate(sub, a)) for a in alphas]
        transforms.append(("reflexion_eta_phi", _reflect(sub)))
        for name, d in transforms:
            p1 = pred(d)
            dp = np.abs(p1 - p0)
            recs.append({"strategy": strat, "transform": name, "mean_abs_dp": dp.mean(),
                         "p99_abs_dp": np.percentile(dp, 99), "max_abs_dp": dp.max(),
                         "frac_dp_gt_0.05": (dp > 0.05).mean(),
                         "auc_orig": roc_auc_score(y, p0), "auc_transf": roc_auc_score(y, p1)})
    res = pd.DataFrame(recs)
    res.to_csv(out_path(cfg, "interpret", "symmetry_invariance.csv"), index=False)
    log("prueba de simetría completada")
    return res
