"""Estrategias de representación (transformaciones SIN parámetros estimados de los datos).

Todo lo que aquí se calcula es una función determinista de cada evento por separado
(no usa medias, medianas ni cuantiles del conjunto), por lo que puede aplicarse antes
de la partición sin fuga de información. Las operaciones que sí dependen de los datos
(imputación, escalamiento, discretización) están en `models.py`, dentro de Pipelines
ajustados exclusivamente sobre entrenamiento.

Cada columna producida se asigna a uno de los 30 observables originales ("grupo"),
para poder comparar importancias entre estrategias con columnas distintas.

Estrategias

P1        30 variables originales con el centinela -999.0 (referencia del benchmark).
P2        -999.0 -> NaN; indicador de MMC indefinida; one-hot de PRI_jet_num.
          (No se añaden los 10 indicadores de jets: son idénticos a funciones de
          PRI_jet_num y repartirían arbitrariamente la importancia.)
P2_nophi  P2 sin los cinco ángulos azimutales absolutos (control de ablación).
P3        P2 con cada phi sustituido por (sin phi, cos phi); NaN se preserva.
P4_canon  P2 canonizado por las simetrías exactas de colisiones pp simétricas:
          (i) rotación global en phi: se usan Delta-phi respecto del tau hadrónico;
          (ii) rotación de pi alrededor de un eje transverso, (eta, phi) -> (-eta, -phi):
               se fija eta_tau >= 0. Ambas son rotaciones propias (no paridad).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import (ETA_VARS, JET1_VARS, JET2_VARS, LOG_VARS, M_H, M_Z, MMC, PHI_VARS,
                   SENTINEL, physics_columns)

STRATEGIES = ["P1", "P2", "P2_nophi", "P3", "P4_canon"]

# Paridad de DER_met_phi_centrality bajo (eta,phi)->(-eta,-phi). La fija run.py una sola
# vez a partir de la verificación del archivo (data.met_phi_centrality_check) o de la
# configuración. True = la variable cambia de signo (definición F1); False = invariante.
_MET_PHI_C_ODD = False


def set_met_phi_centrality_odd(odd: bool) -> None:
    global _MET_PHI_C_ODD
    _MET_PHI_C_ODD = bool(odd)


def met_phi_centrality_odd() -> bool:
    return _MET_PHI_C_ODD


def wrap_angle(x: np.ndarray) -> np.ndarray:
    """Lleva un ángulo a [-pi, pi)."""
    return (x + np.pi) % (2 * np.pi) - np.pi


def _base(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    cols = physics_columns(df)
    cols = [c for c in cols if c not in ("y", "jet_cat")]
    X = df[cols].astype(float).copy()
    groups = {c: c for c in cols}
    return X, groups


def _explicit_missing(X: pd.DataFrame, groups: dict, jet_cat: pd.Series) -> None:
    X.replace(SENTINEL, np.nan, inplace=True)
    X["MMC_missing"] = X[MMC].isna().astype(float)
    groups["MMC_missing"] = MMC
    for k in range(4):
        name = f"jet_num_{k}"
        X[name] = (jet_cat.values == k).astype(float)
        groups[name] = "PRI_jet_num"


def canonicalize(X: pd.DataFrame, groups: dict) -> None:
    """Rotación a phi_tau = 0 y reflexión (eta,phi)->(-eta,-phi) para eta_tau >= 0.
    Modifica X in situ. Requiere NaN (no centinela) en los ángulos indefinidos."""
    phi_tau = X["PRI_tau_phi"].values
    # Orientación canónica: eta_tau > 0; si eta_tau == 0 (valores redondeados en el
    # archivo), se desempata con eta_lep y luego con el signo de Delta-phi(lep, tau).
    key = X["PRI_tau_eta"].values.copy()
    tie = key == 0
    key[tie] = X["PRI_lep_eta"].values[tie]
    tie = key == 0
    key[tie] = wrap_angle(X["PRI_lep_phi"].values[tie] - phi_tau[tie])
    flip = np.where(key < 0, -1.0, 1.0)
    for c in PHI_VARS:
        if c == "PRI_tau_phi":
            continue
        d = wrap_angle(X[c].values - phi_tau) * flip
        new = "dphi_" + c.replace("PRI_", "").replace("_phi", "")
        X[new] = d
        groups[new] = c
    for c in ETA_VARS:
        X[c] = X[c].values * flip
    if _MET_PHI_C_ODD and "DER_met_phi_centrality" in X.columns:
        # con la definición F1, la centralidad cambia de signo bajo la reflexión
        X["DER_met_phi_centrality"] = X["DER_met_phi_centrality"].values * flip
    X.drop(columns=PHI_VARS, inplace=True)
    for c in PHI_VARS:
        groups.pop(c, None)


def make_features(df: pd.DataFrame, strategy: str, log: bool = False,
                  resonance: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    """Construye la matriz de entrada de una estrategia.

    log:       aplica log1p a masas y momentos (solo estrategias con NaN explícito).
    resonance: añade |m_MMC - m_H| y |m_MMC - m_Z| (variables de ventana de masa).
    Devuelve (X, groups) con groups[col] = observable original de procedencia.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Estrategia desconocida: {strategy}")
    X, groups = _base(df)
    if strategy == "P1":
        if log or resonance:
            raise ValueError("log/resonance requieren una estrategia con ausencia explícita")
        return X, groups

    _explicit_missing(X, groups, df["jet_cat"])

    if resonance:
        X["mmc_dist_H"] = np.abs(X[MMC] - M_H)
        X["mmc_dist_Z"] = np.abs(X[MMC] - M_Z)
        groups["mmc_dist_H"] = MMC
        groups["mmc_dist_Z"] = MMC

    if strategy == "P2_nophi":
        X.drop(columns=PHI_VARS, inplace=True)
        for c in PHI_VARS:
            groups.pop(c)
    elif strategy == "P3":
        for c in PHI_VARS:
            X[c + "_sin"] = np.sin(X[c])   # sin(NaN) = NaN: la ausencia se conserva
            X[c + "_cos"] = np.cos(X[c])
            groups[c + "_sin"] = c
            groups[c + "_cos"] = c
            X.drop(columns=c, inplace=True)
            groups.pop(c)
    elif strategy == "P4_canon":
        canonicalize(X, groups)

    if log:
        for c in LOG_VARS:
            if c in X.columns:
                X[c] = np.log1p(np.clip(X[c], 0, None))
        for c in ("mmc_dist_H", "mmc_dist_Z"):
            if c in X.columns:
                X[c] = np.log1p(X[c])

    assert set(X.columns) == set(groups), "grupos y columnas desalineados"
    return X, groups


def binary_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c == "MMC_missing" or c.startswith("jet_num_")]


def observables() -> list[str]:
    """Lista fija de los 30 observables (para alinear rankings entre estrategias)."""
    base = (["DER_mass_MMC", "DER_mass_transverse_met_lep", "DER_mass_vis", "DER_pt_h",
             "DER_deltaeta_jet_jet", "DER_mass_jet_jet", "DER_prodeta_jet_jet",
             "DER_deltar_tau_lep", "DER_pt_tot", "DER_sum_pt", "DER_pt_ratio_lep_tau",
             "DER_met_phi_centrality", "DER_lep_eta_centrality",
             "PRI_tau_pt", "PRI_tau_eta", "PRI_tau_phi", "PRI_lep_pt", "PRI_lep_eta",
             "PRI_lep_phi", "PRI_met", "PRI_met_phi", "PRI_met_sumet", "PRI_jet_num",
             "PRI_jet_leading_pt", "PRI_jet_leading_eta", "PRI_jet_leading_phi",
             "PRI_jet_subleading_pt", "PRI_jet_subleading_eta", "PRI_jet_subleading_phi",
             "PRI_jet_all_pt"])
    assert len(base) == 30
    return base


__all__ = ["STRATEGIES", "make_features", "canonicalize", "wrap_angle", "binary_columns",
           "observables", "JET1_VARS", "JET2_VARS"]
