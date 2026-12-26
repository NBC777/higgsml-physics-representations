"""Genera un conjunto SINTÉTICO con el mismo esquema del archivo oficial, solo para
probar que el código corre de punta a punta. Sus números no tienen valor físico.

    python -m higgsml.synthetic --n 60000 --out data/synthetic.csv.gz

(run.py lo genera solo cuando la configuración tiene la clave `synthetic`.)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def met_phi_centrality(phi_met, phi_lep, phi_had, with_sign: bool = True):
    """C = (A+B)/sqrt(A^2+B^2). with_sign=True: A y B multiplicados por
    sign(sin(phi_had - phi_lep)) (forma invariante bajo (eta,phi)->(-eta,-phi))."""
    a = np.sin(phi_met - phi_lep)
    b = np.sin(phi_had - phi_met)
    if with_sign:
        s = np.sign(np.sin(phi_had - phi_lep))
        a, b = a * s, b * s
    return (a + b) / np.sqrt(a ** 2 + b ** 2)


def make(n: int, seed: int = 0, met_phi_with_sign: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.34).astype(int)
    jet = np.where(y == 1, rng.choice(4, n, p=[.30, .32, .25, .13]),
                   rng.choice(4, n, p=[.44, .30, .18, .08]))
    mmc = np.where(y == 1, rng.normal(125, 18, n),
                   np.where(rng.random(n) < .5, rng.normal(91, 14, n), rng.gamma(4, 30, n)))
    mmc = np.abs(mmc) + 10
    vis = mmc * rng.uniform(.5, .8, n)
    tau_pt = 20 + rng.gamma(2, 9, n) * (1 + .2 * y)
    lep_pt = 26 + rng.gamma(2, 10, n)
    met = rng.gamma(2, 18, n)
    mt = np.where(y == 1, rng.gamma(2, 15, n), rng.gamma(3, 20, n))
    phi = lambda: rng.uniform(-np.pi, np.pi, n)
    eta = lambda s=1.2: rng.normal(0, s, n)
    jl_pt = 30 + rng.gamma(2, 25, n); js_pt = 30 + rng.gamma(2, 12, n)
    jl_eta, js_eta = eta(2), eta(2)
    deta = np.abs(jl_eta - js_eta) + .8 * y
    d = {
        "EventId": np.arange(100000, 100000 + n),
        "DER_mass_MMC": mmc, "DER_mass_transverse_met_lep": mt, "DER_mass_vis": vis,
        "DER_pt_h": rng.gamma(2, 30, n), "DER_deltaeta_jet_jet": deta,
        "DER_mass_jet_jet": rng.gamma(3, 120, n) * (1 + y), "DER_prodeta_jet_jet": jl_eta * js_eta,
        "DER_deltar_tau_lep": rng.uniform(.5, 4, n), "DER_pt_tot": rng.gamma(2, 8, n),
        "DER_sum_pt": tau_pt + lep_pt + jl_pt * (jet > 0), "DER_pt_ratio_lep_tau": lep_pt / tau_pt,
        "DER_lep_eta_centrality": rng.uniform(0, 1, n) * (1 + .3 * y) / 1.3,
        "PRI_tau_pt": tau_pt, "PRI_tau_eta": eta(), "PRI_tau_phi": phi(),
        "PRI_lep_pt": lep_pt, "PRI_lep_eta": eta(), "PRI_lep_phi": phi(),
        "PRI_met": met, "PRI_met_phi": phi(), "PRI_met_sumet": 100 + rng.gamma(3, 60, n),
        "PRI_jet_num": jet, "PRI_jet_leading_pt": jl_pt, "PRI_jet_leading_eta": jl_eta,
        "PRI_jet_leading_phi": phi(), "PRI_jet_subleading_pt": js_pt,
        "PRI_jet_subleading_eta": js_eta, "PRI_jet_subleading_phi": phi(),
        "PRI_jet_all_pt": np.where(jet == 0, 0.0, jl_pt + js_pt * (jet > 1)),
    }
    df = pd.DataFrame(d)
    df.insert(12, "DER_met_phi_centrality",
              met_phi_centrality(df["PRI_met_phi"].values, df["PRI_lep_phi"].values,
                                 df["PRI_tau_phi"].values, met_phi_with_sign))
    jet2 = ["DER_deltaeta_jet_jet", "DER_mass_jet_jet", "DER_prodeta_jet_jet",
            "DER_lep_eta_centrality", "PRI_jet_subleading_pt", "PRI_jet_subleading_eta",
            "PRI_jet_subleading_phi"]
    jet1 = ["PRI_jet_leading_pt", "PRI_jet_leading_eta", "PRI_jet_leading_phi"]
    df.loc[jet <= 1, jet2] = -999.0
    df.loc[jet == 0, jet1] = -999.0
    df.loc[rng.random(n) < np.where(y == 1, .05, .20), "DER_mass_MMC"] = -999.0
    df["Weight"] = np.where(y == 1, rng.uniform(.001, .005, n), rng.lognormal(0, 1, n))
    df["Label"] = np.where(y == 1, "s", "b")
    ks = rng.choice(["t", "b", "v", "u"], n, p=[.305, .122, .55, .023])
    df["KaggleSet"] = ks
    df["KaggleWeight"] = df["Weight"]
    tot = {c: df.loc[df.Label == c, "Weight"].sum() for c in "sb"}
    for k in "tbvu":
        for c in "sb":
            m = (df.KaggleSet == k) & (df.Label == c)
            df.loc[m, "KaggleWeight"] *= tot[c] / df.loc[m, "Weight"].sum()
    return df.round(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--out", default="data/synthetic.csv.gz")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    make(a.n).to_csv(a.out, index=False)
    print(f"sintético: {a.n} eventos -> {a.out}")
