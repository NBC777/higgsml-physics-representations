"""Modelos, preprocesamiento dependiente de los datos (ajustado solo en entrenamiento)
y espacios de búsqueda de hiperparámetros con presupuesto igual para todos."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from xgboost import XGBClassifier

from .features import binary_columns

MODELS = ["lr", "rf", "xgb", "mlp"]


# espacios de búsqueda
def sample_params(model: str, rng: np.random.Generator) -> dict:
    """Una configuración aleatoria del espacio de búsqueda de cada modelo."""
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))  # log-uniforme
    if model == "lr":
        return {"C": lu(1e-3, 1e2)}
    if model == "rf":
        return {"max_depth": [None, 12, 16, 24][rng.integers(4)],
                "min_samples_leaf": int([1, 5, 20, 50][rng.integers(4)]),
                "max_features": ["sqrt", 0.3, 0.5][rng.integers(3)]}
    if model == "xgb":
        return {"learning_rate": lu(0.02, 0.2), "max_depth": int(rng.integers(3, 11)),
                "min_child_weight": lu(1, 20), "subsample": float(rng.uniform(0.6, 1.0)),
                "colsample_bytree": float(rng.uniform(0.6, 1.0)),
                "reg_lambda": lu(0.1, 10)}
    if model == "mlp":
        hl = [(64, 64), (128, 64), (128, 128, 64), (256, 128)]
        return {"hidden_layer_sizes": hl[rng.integers(len(hl))], "alpha": lu(1e-6, 1e-2),
                "learning_rate_init": lu(1e-4, 3e-3)}
    raise ValueError(model)


# estimadores
def _dense_preproc(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    """Imputación por mediana (+ escalamiento) de las columnas continuas; las binarias
    pasan sin cambios. Ajustado dentro del Pipeline, es decir, solo con entrenamiento."""
    binc = binary_columns(X)
    cont = [c for c in X.columns if c not in binc]
    steps = [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer([("cont", Pipeline(steps), cont), ("bin", "passthrough", binc)],
                             verbose_feature_names_out=False)


def build_estimator(model: str, params: dict, X: pd.DataFrame, seed: int, cfg: dict):
    """Estimador listo para .fit(X, y). XGBoost recibe NaN de forma nativa (o el
    centinela en P1) y no necesita preprocesamiento."""
    if model == "lr":
        return Pipeline([("pre", _dense_preproc(X, scale=True)),
                         ("clf", LogisticRegression(C=params["C"], max_iter=3000))])
    if model == "rf":
        return Pipeline([("pre", _dense_preproc(X, scale=False)),
                         ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                        random_state=seed, **params))])
    if model == "mlp":
        return Pipeline([("pre", _dense_preproc(X, scale=True)),
                         ("clf", MLPClassifier(batch_size=1024, max_iter=200,
                                               early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=10, random_state=seed,
                                               **params))])
    if model == "xgb":
        return XGBClassifier(n_estimators=cfg["xgb"]["max_estimators"], tree_method="hist",
                             early_stopping_rounds=cfg["xgb"]["early_stopping_rounds"],
                             eval_metric="logloss", n_jobs=-1, random_state=seed, **params)
    raise ValueError(model)


def internal_split(idx, y, seed, frac=0.1):
    """Separa uma fração estratificada do TREINO para parada antecipada, de modo que a
    validação fique reservada à seleção de modelos e do limiar (igual ao MLP)."""
    from sklearn.model_selection import train_test_split
    a, b = train_test_split(idx, test_size=frac, stratify=y[idx], random_state=seed)
    return np.sort(a), np.sort(b)


def fit_estimator(est, model, Xtr, ytr, Xva=None, yva=None, seed=0):
    """Ajusta o estimador. Para XGBoost, a parada antecipada usa 10% interno do treino;
    Xva/yva não são usados no ajuste (mantidos na assinatura por compatibilidade)."""
    if model == "xgb":
        ytr = np.asarray(ytr)
        a, b = internal_split(np.arange(len(ytr)), ytr, seed)
        est.fit(Xtr.iloc[a], ytr[a], eval_set=[(Xtr.iloc[b], ytr[b])], verbose=False)
    else:
        est.fit(Xtr, ytr)
    return est


def predict_proba(est, X) -> np.ndarray:
    return est.predict_proba(X)[:, 1]


# modelos de la escalera LR
class AdditiveLR(BaseEstimator, ClassifierMixin):
    """Modelo aditivo no lineal: cada variable continua se discretiza por cuantiles
    (one-hot) y se ajusta una regresión logística. Captura no linealidades univariadas
    (p. ej., un pico de masa) pero NO interacciones entre variables."""

    def __init__(self, C=1.0, n_bins=20):
        self.C = C
        self.n_bins = n_bins

    def fit(self, X, y):
        binc = binary_columns(X)
        cont = [c for c in X.columns if c not in binc]
        kb_kwargs = dict(n_bins=self.n_bins, encode="onehot", strategy="quantile",
                         subsample=200_000, random_state=0)
        if _kbins_has_qmethod():
            kb_kwargs["quantile_method"] = "averaged_inverted_cdf"
        disc = Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("kb", KBinsDiscretizer(**kb_kwargs))])
        self.pipe_ = Pipeline([
            ("pre", ColumnTransformer([("cont", disc, cont), ("bin", "passthrough", binc)])),
            ("clf", LogisticRegression(C=self.C, max_iter=3000))])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # bins duplicados en variables con valores repetidos
            self.pipe_.fit(X, y)
        self.classes_ = self.pipe_.classes_
        return self

    def predict_proba(self, X):
        return self.pipe_.predict_proba(X)


def _kbins_has_qmethod() -> bool:
    import inspect
    return "quantile_method" in inspect.signature(KBinsDiscretizer.__init__).parameters


class PerCategoryClassifier(BaseEstimator, ClassifierMixin):
    """Un clasificador independiente por categoría de jets (0, 1, >=2), como en los
    análisis del canal. Cada uno solo ve las variables definidas en su categoría
    (las columnas totalmente vacías se eliminan dentro de cada submodelo)."""

    def __init__(self, base=None, cat_col="PRI_jet_num"):
        self.base = base
        self.cat_col = cat_col

    @staticmethod
    def _cat(X, col):
        return np.minimum(X[col].values, 2).astype(int)

    def fit(self, X, y):
        y = np.asarray(y)
        cats = self._cat(X, self.cat_col)
        self.models_ = {}
        for k in np.unique(cats):
            m = cats == k
            Xk = X.loc[m].dropna(axis=1, how="all")
            self.models_[k] = (list(Xk.columns), clone(self.base).fit(Xk, y[m]))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        cats = self._cat(X, self.cat_col)
        out = np.zeros((len(X), 2))
        for k, (cols, mdl) in self.models_.items():
            m = cats == k
            if m.any():
                out[m] = mdl.predict_proba(X.loc[m, cols])
        return out


def ladder_estimator(kind: str, C: float, X: pd.DataFrame, n_bins: int):
    """Estimadores de la escalera de la regresión logística (sección 'gap')."""
    if kind == "lr":
        return build_estimator("lr", {"C": C}, X, 0, {})
    if kind == "lr_percat":
        return PerCategoryClassifier(base=_LRFactory(C))
    if kind == "additive":
        return AdditiveLR(C=C, n_bins=n_bins)
    if kind == "additive_percat":
        return PerCategoryClassifier(base=AdditiveLR(C=C, n_bins=n_bins))
    raise ValueError(kind)


class _LRFactory(BaseEstimator, ClassifierMixin):
    """LR estandarizada que construye su preprocesamiento según las columnas recibidas
    (necesario dentro de PerCategoryClassifier, donde cada categoría tiene otras columnas)."""

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.est_ = build_estimator("lr", {"C": self.C}, X, 0, {}).fit(X, y)
        self.classes_ = self.est_.classes_
        return self

    def predict_proba(self, X):
        return self.est_.predict_proba(X)
