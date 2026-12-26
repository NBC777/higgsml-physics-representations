"""Lectura del archivo oficial, grupos de columnas, particiones y pesos.

Todas las funciones son deterministas dado el archivo y las semillas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SENTINEL = -999.0
AUX = ["EventId", "Weight", "Label", "KaggleSet", "KaggleWeight"]

# Variables indefinidas si PRI_jet_num <= 1 (documentación del dataset)
JET2_VARS = [
    "DER_deltaeta_jet_jet", "DER_mass_jet_jet", "DER_prodeta_jet_jet",
    "DER_lep_eta_centrality", "PRI_jet_subleading_pt",
    "PRI_jet_subleading_eta", "PRI_jet_subleading_phi",
]
# Variables indefinidas si PRI_jet_num == 0
JET1_VARS = ["PRI_jet_leading_pt", "PRI_jet_leading_eta", "PRI_jet_leading_phi"]
MMC = "DER_mass_MMC"

PHI_VARS = ["PRI_tau_phi", "PRI_lep_phi", "PRI_met_phi",
            "PRI_jet_leading_phi", "PRI_jet_subleading_phi"]
ETA_VARS = ["PRI_tau_eta", "PRI_lep_eta", "PRI_jet_leading_eta", "PRI_jet_subleading_eta"]

# Variables positivas con colas largas (masas, momentos, energías): candidatas a log1p
LOG_VARS = [
    "DER_mass_MMC", "DER_mass_transverse_met_lep", "DER_mass_vis", "DER_pt_h",
    "DER_mass_jet_jet", "DER_pt_tot", "DER_sum_pt", "DER_pt_ratio_lep_tau",
    "PRI_tau_pt", "PRI_lep_pt", "PRI_met", "PRI_met_sumet",
    "PRI_jet_leading_pt", "PRI_jet_subleading_pt", "PRI_jet_all_pt",
]

M_H = 125.0 # masa del Higgs en la simulación (GeV)
M_Z = 91.1876   # masa del Z (GeV)


def physics_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in AUX]


def load_dataset(path: str) -> pd.DataFrame:
    """Lee el CSV oficial (o el sintético de prueba) y valida su estructura."""
    df = pd.read_csv(path)
    missing = [c for c in AUX if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas auxiliares: {missing}")
    feats = physics_columns(df)
    if len(feats) != 30:
        raise ValueError(f"Se esperaban 30 características físicas, hay {len(feats)}")
    for c in JET2_VARS + JET1_VARS + [MMC] + PHI_VARS + ETA_VARS:
        if c not in df.columns:
            raise ValueError(f"Falta la columna {c}")
    df = df.reset_index(drop=True)
    df["y"] = (df["Label"] == "s").astype(np.int8)
    df["jet_cat"] = df["PRI_jet_num"].clip(upper=3).astype(np.int8)
    return df


def class_totals(df: pd.DataFrame, col: str = "Weight") -> dict[int, float]:
    """Sumas de pesos por clase en el archivo completo (rendimientos esperados)."""
    return {1: float(df.loc[df.y == 1, col].sum()), 0: float(df.loc[df.y == 0, col].sum())}


def renormalize_weights(w: np.ndarray, y: np.ndarray, totals: dict[int, float]) -> np.ndarray:
    """Reescala los pesos de un subconjunto para que, por clase, sumen lo mismo que
    en el archivo completo. Necesario porque Weight está normalizado al conjunto
    completo: en un subconjunto de fracción f las sumas caen ~f y el AMS ~sqrt(f)."""
    w = np.asarray(w, dtype=float).copy()
    y = np.asarray(y)
    for cls in (0, 1):
        m = y == cls
        s = w[m].sum()
        if s > 0:
            w[m] *= totals[cls] / s
    return w


def random_split(df: pd.DataFrame, seed: int, fractions=(0.70, 0.15, 0.15)) -> dict[str, np.ndarray]:
    """Partición estratificada por Label x categoría de jets (0,1,2,>=3)."""
    f_tr, f_va, f_te = fractions
    assert abs(f_tr + f_va + f_te - 1) < 1e-9
    strat = df["y"].astype(str) + "_" + df["jet_cat"].astype(str)
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, train_size=f_tr, stratify=strat, random_state=seed)
    va, te = train_test_split(rest, train_size=f_va / (f_va + f_te),
                              stratify=strat.iloc[rest], random_state=seed + 1)
    return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}


def official_split(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Partición oficial del desafío: t=entrenamiento, b=tabla pública (validación),
    v=tabla privada (prueba). Los eventos 'u' no se usan."""
    ks = df["KaggleSet"].values
    return {"train": np.where(ks == "t")[0], "val": np.where(ks == "b")[0],
            "test": np.where(ks == "v")[0]}


def eval_weights(df: pd.DataFrame, idx: np.ndarray, protocol: str, totals: dict[int, float]) -> np.ndarray:
    """Pesos usados para métricas físicas en un subconjunto.
    - protocolo aleatorio: Weight renormalizado por clase a los totales del archivo.
    - protocolo oficial: KaggleWeight, ya normalizado dentro de cada subconjunto."""
    if protocol == "official":
        return df["KaggleWeight"].values[idx].astype(float)
    return renormalize_weights(df["Weight"].values[idx], df["y"].values[idx], totals)


# obtención del archivo de datos
def ensure_data(cfg: dict) -> str:
    """Devuelve la ruta del CSV. Si no existe: (i) con la clave `synthetic` en la
    configuración, genera el conjunto sintético de prueba; (ii) con `data_url`, intenta
    descargarlo. Si ninguna opción funciona, explica cómo obtenerlo a mano."""
    from pathlib import Path
    path = Path(cfg["data_path"])
    if path.exists():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if cfg.get("synthetic"):
        from .synthetic import make
        sc = cfg["synthetic"]
        make(int(sc.get("n", 60000)), int(sc.get("seed", 0)),
             bool(sc.get("met_phi_with_sign", True))).to_csv(path, index=False)
        return str(path)
    url = cfg.get("data_url")
    if url:
        import urllib.request
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            print(f"descargando {url} -> {path} (unos 190 MB)", flush=True)
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)
            return str(path)
        except Exception as exc:  # noqa: BLE001
            if tmp.exists():
                tmp.unlink()
            raise SystemExit(
                f"No se pudo descargar {url} ({exc}).\nDescargue a mano el archivo "
                f"atlas-higgs-challenge-2014-v2.csv.gz del registro "
                f"https://opendata.cern.ch/record/328 y guárdelo en {path}.") from exc
    raise SystemExit(f"No existe {path}. Descárguelo de https://opendata.cern.ch/record/328.")


def check_rows(df: pd.DataFrame, cfg: dict) -> None:
    exp = cfg.get("expected_rows")
    if exp is not None and len(df) != int(exp):
        raise SystemExit(f"El archivo tiene {len(df)} eventos y se esperaban {exp}: "
                         f"¿es el archivo oficial completo?")


#fórmula de DER_met_phi_centrality
MET_PHI_C = "DER_met_phi_centrality"


def met_phi_centrality_check(df: pd.DataFrame, tol: float = 2e-3) -> dict:
    """Decide qué definición reproduce DER_met_phi_centrality a partir de las PRI.

    F1 (documentación 2014, v1.8): A = sin(phi_met - phi_lep), B = sin(phi_had - phi_met).
    F2 (FAIR Universe, apéndice C): A y B multiplicados por sign(sin(phi_had - phi_lep)).
    C = (A+B)/sqrt(A^2+B^2). Solo difieren donde sin(phi_had - phi_lep) < 0; con F1 la
    variable cambia de signo bajo (eta,phi)->(-eta,-phi); con F2 es invariante."""
    pm, pl, ph = (df[c].to_numpy(float) for c in ("PRI_met_phi", "PRI_lep_phi", "PRI_tau_phi"))
    obs = df[MET_PHI_C].to_numpy(float)
    ok = (obs != SENTINEL) & (pm != SENTINEL) & (pl != SENTINEL) & (ph != SENTINEL)
    neg = ok & (np.sin(ph - pl) < 0)
    out = {"n_events": int(ok.sum()), "n_sign_negative": int(neg.sum()), "tolerance": tol}
    for name, with_sign in (("F1", False), ("F2", True)):
        a, b = np.sin(pm - pl), np.sin(ph - pm)
        if with_sign:
            s = np.sign(np.sin(ph - pl))
            a, b = a * s, b * s
        with np.errstate(invalid="ignore", divide="ignore"):
            c = (a + b) / np.sqrt(a ** 2 + b ** 2)
        good = np.isfinite(c)
        out[f"{name}_match_all"] = float(np.mean(np.abs(c - obs)[ok & good] < tol))
        out[f"{name}_match_sign_negative"] = float(np.mean(np.abs(c - obs)[neg & good] < tol))
    f1, f2 = out["F1_match_sign_negative"], out["F2_match_sign_negative"]
    if f2 > 0.9 and f2 > f1:
        out["formula"], out["odd_under_reflection"] = "F2", False
    elif f1 > 0.9 and f1 > f2:
        out["formula"], out["odd_under_reflection"] = "F1", True
    else:
        out["formula"], out["odd_under_reflection"] = "indeterminada", None
    return out
