"""Análises adicionais sobre predições já salvas (baratas, sem retreino):
  * significância binada (forma inteira) vs AMS de um corte;
  * probabilidades físicas por mudança de prior, calibração ponderada e razão de
    verossimilhança no limiar ótimo (Neyman–Pearson);
  * desempenho por categoria de jets (0, 1, >=2) e significância combinada;
e o treino com pesos de evento (ablação M1.c), que sim requer treino."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import out_path
from .data import class_totals, eval_weights, renormalize_weights
from .experiments import FeatureCache, best_params, get_split, load_preds, log, pred_path
from .metrics import ams, best_ams_threshold, selected_yields
from .models import build_estimator, internal_split, predict_proba
from .significance import (add_cut_edge, best_constrained_cut, binned_edges, binned_significance, cut_significance, density_ratio,
                           prior_shift, weighted_reliability, yield_closure)

CATS = {0: "0 jets", 1: "1 jet", 2: ">=2 jets"}


def _model_runs(cfg):
    """(modelo, estratégia, nº de sementes, prevalência de treino) de tudo o que existe."""
    runs = [(m, s, cfg["seeds"][m], None) for m in cfg["models"] for s in cfg["strategies"]]
    wa = cfg.get("weights_ablation", {})
    if wa.get("enabled"):
        runs += [("xgb_w", s, wa["seeds"], 0.5) for s in wa["strategies"]]
    return runs


#  treino com pesos de evento
def train_weighted(cfg, df, fc: FeatureCache):
    """XGBoost treinado com pesos de evento, balanceados para que cada classe some 1.
    Assim o classificador vê a distribuição física DENTRO de cada classe (mistura real
    Z/tt/W no fundo), sem que o desbalance ~1:600 domine a perda."""
    wa = cfg["weights_ablation"]
    sp = get_split(cfg, df, "random")
    y = df["y"].values
    w = df["Weight"].values.astype(float)
    def balanced(idx):
        ww = w[idx].copy()
        for c in (0, 1):
            m = y[idx] == c
            ww[m] /= ww[m].sum()
        return ww * len(idx) / 2
    for strat in wa["strategies"]:
        X, _ = fc.get(strat)
        params = best_params(cfg, "xgb", strat)
        for seed in range(wa["seeds"]):
            path = pred_path(cfg, "random", "xgb_w", strat, seed)
            if path.exists():
                continue
            t0 = time.time()
            est = build_estimator("xgb", params, X, seed, cfg)
            fit_idx, es_idx = internal_split(sp["train"], y, seed)
            est.fit(X.iloc[fit_idx], y[fit_idx], sample_weight=balanced(fit_idx),
                    eval_set=[(X.iloc[es_idx], y[es_idx])],
                    sample_weight_eval_set=[balanced(es_idx)], verbose=False)
            va = sp["val"]
            np.savez(path, p_val=predict_proba(est, X.iloc[va]).astype(np.float32),
                     p_test=predict_proba(est, X.iloc[sp["test"]]).astype(np.float32),
                     fit_seconds=time.time() - t0, best_iteration=int(est.best_iteration))
            log(f"  xgb_w/{strat} seed {seed}: {time.time() - t0:.0f} s")


# significância binada + prior físico
def run_significance_prior(cfg, df):
    sp = get_split(cfg, df, "random")
    tot = class_totals(df)
    y = df["y"].values
    y_va, y_te = y[sp["val"]], y[sp["test"]]
    w_va = eval_weights(df, sp["val"], "random", tot)
    w_te = eval_weights(df, sp["test"], "random", tot)
    pi_phys = tot[1] / (tot[0] + tot[1])
    pi_sim = float(y[sp["train"]].mean())
    sc = cfg["significance"]
    rows, rel, gboot = [], {}, []
    B = cfg["evaluation"]["n_bootstrap"]
    pos, neg = np.where(y_te == 1)[0], np.where(y_te == 0)[0]
    tot_te = {1: w_te[y_te == 1].sum(), 0: w_te[y_te == 0].sum()}
    for model, strat, n_seeds, pi_tr in _model_runs(cfg):
        pi_train = pi_sim if pi_tr is None else pi_tr
        for seed, pr in enumerate(load_preds(cfg, "random", model, strat, n_seeds)):
            pv, pt = pr["p_val"].astype(float), pr["p_test"].astype(float)
            thr, _, _ = best_ams_threshold(pv, y_va, w_va, cfg["ams"]["n_threshold_grid"],
                                           cfg["ams"]["b_reg"])
            sel = pt > thr
            a = float(ams(w_te[sel & (y_te == 1)].sum(), w_te[sel & (y_te == 0)].sum(),
                          cfg["ams"]["b_reg"]))
            # corte único e bins com a MESMA proteção (>= min_bkg_events de fundo simulado)
            thr_c = best_constrained_cut(pv, y_va, w_va, cfg["ams"]["n_threshold_grid"],
                                         sc["min_bkg_events"])
            edges = binned_edges(pv, y_va, w_va, sc["n_bins"], sc["min_bkg_events"])
            edges = add_cut_edge(edges, thr_c, pv, y_va, sc["min_bkg_events"])
            z_bin, _, _ = binned_significance(edges, pt, y_te, w_te, protect=thr_c)
            z_cut = cut_significance(thr_c, pt, y_te, w_te)
            pf = prior_shift(pt, pi_train, pi_phys)
            _, ece_raw = weighted_reliability(pt, y_te, w_te, cfg["prior_shift"]["n_bins"])
            r_phys, ece_phys = weighted_reliability(pf, y_te, w_te, cfg["prior_shift"]["n_bins"])
            lam = float(density_ratio(np.array([thr]), pi_train)[0])
            rows.append({"model": model, "strategy": strat, "seed": seed,
                         "ams_cut": a, "z_cut_constrained": z_cut, "z_binned": z_bin,
                         "gain_shape_over_cut": z_bin / max(z_cut, 1e-12),
                         "n_bins_used": len(edges) - 1,
                         "ece_w_raw": ece_raw, "ece_w_prior_shift": ece_phys,
                         "yield_ratio_all": yield_closure(pf, y_te, w_te),
                         "yield_ratio_selected": yield_closure(pf, y_te, w_te, sel),
                         "pi_train": pi_train, "pi_phys": pi_phys, "threshold": thr,
                         "lambda_at_threshold": lam,
                         "local_s_over_b_at_threshold": lam * pi_phys / (1 - pi_phys)})
            if seed == 0:
                # bootstrap del cociente (variabilidad de muestreo de la prueba); bins y
                # corte fijados en validación, mismos remuestreos para todas las configuraciones
                g = np.empty(B)
                for b in range(B):
                    rb = np.random.default_rng([cfg["split"]["seed"], 29, b])
                    idx = np.concatenate([rb.choice(pos, len(pos)), rb.choice(neg, len(neg))])
                    wb = renormalize_weights(w_te[idx], y_te[idx], tot_te)
                    zb = binned_significance(edges, pt[idx], y_te[idx], wb, protect=thr_c)[0]
                    zc = cut_significance(thr_c, pt[idx], y_te[idx], wb)
                    # sem fundo acima do corte, Z de Asimov não está definido: remuestreo
                    # descartado (e contado), em vez de um cociente infinito
                    nb_cut = ((pt[idx] >= thr_c) & (y_te[idx] == 0)).sum()
                    g[b] = zb / zc if (nb_cut > 0 and zc > 0) else np.nan
                gboot.append({"model": model, "strategy": strat,
                              "gain_shape_over_cut": z_bin / max(z_cut, 1e-12),
                              "boot_mean": np.nanmean(g), "ci_low": np.nanpercentile(g, 2.5),
                              "ci_high": np.nanpercentile(g, 97.5), "n_bootstrap": B,
                              "n_discarded": int(np.isnan(g).sum()),
                              "n_bkg_events_above_cut_test": int(((pt >= thr_c) & (y_te == 0)).sum())})
                rel[(model, strat)] = r_phys
                np.save(out_path(cfg, "metrics", "random",
                                 f"reliability_weighted__{model}__{strat}.npy"), r_phys)
    res = pd.DataFrame(rows)
    res.to_csv(out_path(cfg, "metrics", "significance_prior_per_seed.csv"), index=False)
    pd.DataFrame(gboot).to_csv(out_path(cfg, "metrics", "significance_gain_bootstrap.csv"),
                               index=False)
    num = [c for c in res.columns if c not in ("model", "strategy", "seed")]
    g = res.groupby(["model", "strategy"])[num]
    g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).reset_index().to_csv(
        out_path(cfg, "metrics", "significance_prior_summary.csv"), index=False)
    log(f"significância binada e prior físico: {len(res)} execuções")
    return res


#  categorias de jets
def run_per_category(cfg, df):
    """Métricas por categoria (0, 1, >=2 jets). Os pesos NÃO são renormalizados por
    categoria (os rendimentos de cada categoria devem continuar físicos). Em cada
    categoria o limiar é escolhido em validação; a significância combinada
    sqrt(sum AMS_k^2) é a de uma análise categorizada."""
    sp = get_split(cfg, df, "random")
    tot = class_totals(df)
    y = df["y"].values
    cat = np.minimum(df["PRI_jet_num"].values, 2)
    y_va, y_te, c_va, c_te = y[sp["val"]], y[sp["test"]], cat[sp["val"]], cat[sp["test"]]
    w_va = eval_weights(df, sp["val"], "random", tot)
    w_te = eval_weights(df, sp["test"], "random", tot)
    rows = []
    runs = _model_runs(cfg)
    gap_steps = []
    gdir = out_path(cfg, "preds", "gap", "x").parent
    if gdir.exists():
        gap_steps = sorted(p.stem for p in gdir.glob("*.npz"))
    for model, strat, n_seeds, _ in runs + [("gap", s, 1, None) for s in gap_steps]:
        if model == "gap":
            z = np.load(gdir / f"{strat}.npz")
            preds = [{"p_val": z["p_val"], "p_test": z["p_test"]}]
        else:
            preds = load_preds(cfg, "random", model, strat, n_seeds)
        for seed, pr in enumerate(preds):
            pv, pt = pr["p_val"].astype(float), pr["p_test"].astype(float)
            ams_k = []
            for k in (0, 1, 2):
                mv, mt = c_va == k, c_te == k
                thr, _, _ = best_ams_threshold(pv[mv], y_va[mv], w_va[mv],
                                               cfg["ams"]["n_threshold_grid"], cfg["ams"]["b_reg"])
                s, b = selected_yields(pt[mt], y_te[mt], w_te[mt], [thr])
                a = float(ams(s[0], b[0], cfg["ams"]["b_reg"]))
                ams_k.append(a)
                rows.append({"model": model, "strategy": strat, "seed": seed, "category": CATS[k],
                             "n_test": int(mt.sum()),
                             "auc": roc_auc_score(y_te[mt], pt[mt]),
                             "auc_w": roc_auc_score(y_te[mt], pt[mt], sample_weight=w_te[mt]),
                             "ams": a})
            rows.append({"model": model, "strategy": strat, "seed": seed,
                         "category": "combinada", "n_test": len(y_te),
                         "auc": np.nan, "auc_w": np.nan,
                         "ams": float(np.sqrt(np.sum(np.square(ams_k))))})
    res = pd.DataFrame(rows)
    res.to_csv(out_path(cfg, "metrics", "per_category_per_seed.csv"), index=False)
    g = res.groupby(["model", "strategy", "category"])[["auc", "auc_w", "ams"]]
    g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).reset_index().to_csv(
        out_path(cfg, "metrics", "per_category_summary.csv"), index=False)

    # importância SHAP agrupada por categoria (amostra salva em 'interpret', semente 0)
    recs = []
    for strat in cfg["strategies"]:
        f = out_path(cfg, "interpret", f"shap_sample__{strat}.npz")
        if not f.exists():
            continue
        zz = np.load(f, allow_pickle=True)
        names = list(zz["observables"])
        jn = zz["values"][:, names.index("PRI_jet_num")]
        for k in (0, 1, 2):
            m = np.minimum(jn, 2) == k
            if m.sum() == 0:
                continue
            imp = np.abs(zz["shap"][m]).mean(0)
            recs += [{"strategy": strat, "category": CATS[k], "observable": n, "mean_abs_shap": v}
                     for n, v in zip(names, imp)]
    if recs:
        pd.DataFrame(recs).to_csv(out_path(cfg, "interpret", "shap_by_category.csv"), index=False)
    log("análise por categoria de jets completada")
    return res


__all__ = ["train_weighted", "run_significance_prior", "run_per_category"]
