"""Pruebas unitarias de las piezas críticas. Ejecutar:  pytest -q tests/"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_synthetic import make  # noqa: E402

from higgsml.data import (JET1_VARS, JET2_VARS, SENTINEL, random_split,  # noqa: E402
                          renormalize_weights)
from higgsml.features import STRATEGIES, make_features, observables  # noqa: E402
from higgsml.interpret import _reflect, _rotate  # noqa: E402
from higgsml.metrics import ams, best_ams_threshold, selected_yields  # noqa: E402
from higgsml.models import AdditiveLR, PerCategoryClassifier, _LRFactory, build_estimator  # noqa: E402


@pytest.fixture(scope="module")
def df():
    d = make(4000, seed=1)
    d["y"] = (d.Label == "s").astype(np.int8)
    d["jet_cat"] = d.PRI_jet_num.clip(upper=3).astype(np.int8)
    return d


def test_ams_limits():
    assert ams(0.0, 100.0) == pytest.approx(0.0)
    s, b = 1.0, 1e6   # régimen s << b: AMS -> s / sqrt(b + b_reg)
    assert ams(s, b) == pytest.approx(s / np.sqrt(b + 10), rel=1e-3)


def test_ams_subsample_scaling_and_renormalization():
    rng = np.random.default_rng(0)
    y = (rng.random(200000) < 0.3).astype(int)
    w = np.where(y == 1, 0.002, 1.0)
    score = rng.random(len(y)) + 0.3 * y
    thr = 0.8   # selecciona señal y fondo (régimen s << b)
    full = ams(w[(score > thr) & (y == 1)].sum(), w[(score > thr) & (y == 0)].sum())
    sub = rng.choice(len(y), 30000, replace=False)   # f = 0.15
    raw = ams(w[sub][(score[sub] > thr) & (y[sub] == 1)].sum(),
              w[sub][(score[sub] > thr) & (y[sub] == 0)].sum())
    totals = {1: w[y == 1].sum(), 0: w[y == 0].sum()}
    wr = renormalize_weights(w[sub], y[sub], totals)
    ren = ams(wr[(score[sub] > thr) & (y[sub] == 1)].sum(), wr[(score[sub] > thr) & (y[sub] == 0)].sum())
    assert raw / full == pytest.approx(np.sqrt(0.15), rel=0.05)
    assert ren == pytest.approx(full, rel=0.05)


def test_selected_yields_bruteforce():
    rng = np.random.default_rng(1)
    sc, y, w = rng.random(500), rng.integers(0, 2, 500), rng.random(500)
    ts = np.array([0.1, 0.5, 0.9])
    s, b = selected_yields(sc, y, w, ts)
    for t, si, bi in zip(ts, s, b):
        assert si == pytest.approx(w[(sc > t) & (y == 1)].sum())
        assert bi == pytest.approx(w[(sc > t) & (y == 0)].sum())
    thr, a, _ = best_ams_threshold(sc, y, w, 50)
    assert np.isfinite(thr) and a >= 0


def test_sentinel_matches_jet_topology(df):
    for c in JET2_VARS:
        assert ((df[c] == SENTINEL) == (df.PRI_jet_num <= 1)).all()
    for c in JET1_VARS:
        assert ((df[c] == SENTINEL) == (df.PRI_jet_num == 0)).all()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_features_groups(df, strategy):
    X, groups = make_features(df, strategy)
    assert set(X.columns) == set(groups)
    assert set(groups.values()) <= set(observables())
    if strategy != "P1":
        assert not (X == SENTINEL).any().any()
        assert (X["MMC_missing"] == (df.DER_mass_MMC == SENTINEL)).all()


def test_p3_preserves_missing(df):
    X, _ = make_features(df, "P3")
    m = df.PRI_jet_leading_phi == SENTINEL
    assert X.loc[m, "PRI_jet_leading_phi_sin"].isna().all()
    assert X.loc[~m, "PRI_jet_leading_phi_cos"].notna().all()


def test_canonical_is_exactly_invariant(df):
    X0, _ = make_features(df, "P4_canon")
    for d in (_rotate(df, 1.234), _rotate(df, -2.9), _reflect(df)):
        X1, _ = make_features(d, "P4_canon")
        diff = (X1 - X0).abs().max().max()
        assert diff < 1e-9, diff


def test_noncanonical_changes_under_rotation(df):
    X0, _ = make_features(df, "P2")
    X1, _ = make_features(_rotate(df, 1.0), "P2")
    assert (X1["PRI_lep_phi"] - X0["PRI_lep_phi"]).abs().max() > 0.1


def test_imputer_fitted_on_train_only(df):
    X, _ = make_features(df, "P2")
    sp = random_split(df, seed=0)
    est = build_estimator("lr", {"C": 1.0}, X, 0, {}).fit(X.iloc[sp["train"]], df.y.values[sp["train"]])
    imp = est.named_steps["pre"].named_transformers_["cont"].named_steps["imp"]
    cont = [c for c in X.columns if c != "MMC_missing" and not c.startswith("jet_num_")]
    j = cont.index("DER_mass_MMC")
    assert imp.statistics_[j] == pytest.approx(X.iloc[sp["train"]]["DER_mass_MMC"].median())


def test_split_disjoint_and_stratified(df):
    sp = random_split(df, seed=3)
    a, b, c = (set(sp[k]) for k in ("train", "val", "test"))
    assert not (a & b) and not (a & c) and not (b & c)
    assert len(a | b | c) == len(df)
    for k in sp:
        assert abs(df.y.values[sp[k]].mean() - df.y.mean()) < 0.02


def test_ladder_estimators(df):
    X, _ = make_features(df, "P4_canon", log=True, resonance=True)
    y = df.y.values
    for est in (PerCategoryClassifier(base=_LRFactory(1.0)), AdditiveLR(C=1.0, n_bins=8),
                PerCategoryClassifier(base=AdditiveLR(C=1.0, n_bins=8))):
        p = est.fit(X, y).predict_proba(X)[:, 1]
        assert p.shape == (len(X),) and np.all((p >= 0) & (p <= 1))


def test_grouped_shap_additivity(df):
    import xgboost as xgb
    from higgsml.interpret import grouped_shap
    X, groups = make_features(df, "P3")
    bst = xgb.train({"max_depth": 3, "objective": "binary:logistic"},
                    xgb.DMatrix(X, label=df.y.values), num_boost_round=20)
    G = grouped_shap(bst, 19, X, groups)
    full = bst.predict(xgb.DMatrix(X), pred_contribs=True)
    margin = bst.predict(xgb.DMatrix(X), output_margin=True)
    assert np.allclose(G.sum(axis=1).values + full[:, -1], margin, atol=1e-4)
    assert (G["PRI_tau_phi"] != 0).any()   # sin y cos sumados en su observable


# análises adicionais
from higgsml.metrics import ams as _ams  # noqa: E402
from higgsml.significance import (asimov_z, binned_edges, binned_significance,  # noqa: E402
                                  density_ratio, prior_shift)


def test_asimov_equals_ams_without_regularization():
    assert asimov_z(5.0, 100.0) == pytest.approx(_ams(5.0, 100.0, b_reg=0.0))


def test_binned_one_bin_equals_inclusive():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000); w = rng.random(2000); sc = rng.random(2000)
    z, s, b = binned_significance(np.array([-np.inf, np.inf]), sc, y, w)
    assert z == pytest.approx(asimov_z(w[y == 1].sum(), w[y == 0].sum()))


def test_binned_edges_min_background():
    rng = np.random.default_rng(3)
    y = (rng.random(20000) < 0.3).astype(int)
    sc = rng.random(20000) * 0.7 + 0.3 * y
    w = np.where(y == 1, 0.01, 1.0)
    edges = binned_edges(sc, y, w, n_bins=20, min_bkg_events=50)
    counts = np.histogram(sc[y == 0], bins=edges)[0]
    assert (counts >= 50).all() and len(edges) >= 3


def test_prior_shift_is_exact_bayes():
    # densidades conhecidas: sinal N(1,1), fundo N(0,1) -> p_s/p_b = exp(x - 1/2)
    x = np.linspace(-3, 4, 50)
    lam = np.exp(x - 0.5)
    post = lambda pi: lam * pi / (lam * pi + 1 - pi)
    p_tr = post(0.34)
    assert np.allclose(prior_shift(p_tr, 0.34, 0.0017), post(0.0017), rtol=1e-6)
    assert np.allclose(density_ratio(p_tr, 0.34), lam, rtol=1e-6)


def test_learning_subsample_stratified(df):
    from higgsml.learning import _subsample
    sp = random_split(df, seed=0)
    sub = _subsample(df, sp["train"], 0.1, 0, 2026)
    assert set(sub) <= set(sp["train"])
    assert abs(len(sub) - 0.1 * len(sp["train"])) < 10
    assert abs(df.y.values[sub].mean() - df.y.values[sp["train"]].mean()) < 0.01
    assert not np.array_equal(sub, _subsample(df, sp["train"], 0.1, 1, 2026))


def test_nested_bins_dominate_single_cut():
    from higgsml.significance import add_cut_edge
    rng = np.random.default_rng(5)
    y = (rng.random(40000) < 0.3).astype(int)
    sc = rng.random(40000) * 0.8 + 0.25 * y
    w = np.where(y == 1, 0.01, 1.0)
    edges = add_cut_edge(binned_edges(sc, y, w, 15, 30), 0.7, sc, y, 30)
    assert 0.7 in edges
    z_bin, _, _ = binned_significance(edges, sc, y, w)
    from higgsml.significance import cut_significance
    z_cut = cut_significance(0.7, sc, y, w)
    z_two, _, _ = binned_significance(np.array([-np.inf, 0.7, np.inf]), sc, y, w)
    assert z_two >= z_cut - 1e-12     # a região abaixo do corte só soma
    assert z_bin >= z_cut - 1e-12


def test_xgb_early_stopping_does_not_use_validation(df):
    from higgsml.models import fit_estimator
    X, _ = make_features(df, "P2")
    cfg = {"xgb": {"max_estimators": 50, "early_stopping_rounds": 5}}
    est = build_estimator("xgb", {"max_depth": 3}, X, 0, cfg)
    fit_estimator(est, "xgb", X, df.y.values, seed=0)   # sem validação: deve funcionar
    assert est.best_iteration >= 0


def test_constrained_cut_respects_minimum():
    from higgsml.significance import best_constrained_cut
    rng = np.random.default_rng(6)
    y = (rng.random(30000) < 0.3).astype(int)
    sc = np.clip(rng.normal(0.4 + 0.3 * y, 0.15), 0, 1)
    w = np.where(y == 1, 0.01, 1.0)
    t = best_constrained_cut(sc, y, w, 200, 40)
    assert ((sc > t) & (y == 0)).sum() >= 40


#  definición de DER_met_phi_centrality
def test_met_phi_formula_detected():
    from higgsml.data import met_phi_centrality_check
    d2 = make(4000, seed=5, met_phi_with_sign=True)
    d1 = make(4000, seed=5, met_phi_with_sign=False)
    assert met_phi_centrality_check(d2)["formula"] == "F2"
    c1 = met_phi_centrality_check(d1)
    assert c1["formula"] == "F1" and c1["odd_under_reflection"] is True


def test_canonical_invariant_with_odd_centrality():
    """Con la definición F1 la centralidad cambia de signo bajo la reflexión: P4 debe
    seguir siendo exactamente invariante si la paridad se declara impar."""
    from higgsml.features import set_met_phi_centrality_odd
    d = make(3000, seed=2, met_phi_with_sign=False)
    d["y"] = (d["Label"] == "s").astype(np.int8)
    d["jet_cat"] = d["PRI_jet_num"].clip(upper=3).astype(np.int8)
    try:
        set_met_phi_centrality_odd(True)
        X0, _ = make_features(d, "P4_canon")
        X1, _ = make_features(_reflect(d), "P4_canon")   # _reflect también invierte C
        assert (X1 - X0).abs().max().max() < 1e-9
        # y la reflexión sí cambia la centralidad en la representación no canónica
        Y0, _ = make_features(d, "P2")
        Y1, _ = make_features(_reflect(d), "P2")
        assert (Y1["DER_met_phi_centrality"] + Y0["DER_met_phi_centrality"]).abs().max() < 1e-9
    finally:
        set_met_phi_centrality_odd(False)


def test_established_difference_rule():
    import pandas as pd  
    from higgsml.hypotheses import _established
    r = lambda lo, hi, sd: pd.Series({"ci_low": lo, "ci_high": hi, "seed_diff_mean": sd})
    assert _established(r(0.001, 0.003, 0.002)) == 1
    assert _established(r(-0.003, -0.001, -0.002)) == -1
    assert _established(r(-0.001, 0.003, 0.002)) == 0     # IC contiene el cero
    assert _established(r(0.001, 0.003, -0.002)) == 0     # semillas en sentido contrario


def test_nesting_survives_empty_background_bins():
    """Bins sin fondo en la prueba (solo señal en la cola alta) se funden sin cruzar el
    corte: la significancia binada sigue sin ser menor que la del corte único."""
    from higgsml.significance import cut_significance
    rng = np.random.default_rng(11)
    y = (rng.random(50000) < 0.3).astype(int)
    sc = rng.random(50000) * 0.8 + 0.25 * y          # cola > 0.8 solo con señal
    w = np.where(y == 1, 0.002, 1.0)
    edges = np.unique(np.r_[-np.inf, np.quantile(sc[y == 1], np.linspace(0, 1, 21)[1:-1]),
                            0.7, np.inf])
    z_bin, _, b = binned_significance(edges, sc, y, w, protect=0.7)
    assert (b > 0).all()
    assert z_bin >= cut_significance(0.7, sc, y, w) - 1e-12
