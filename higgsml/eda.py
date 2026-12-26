"""Análisis exploratorio con las verificaciones pedidas por el parecer:
estructura, duplicados sin identificadores, pesos por clase, correspondencia fila a
fila entre centinela y multiplicidad de jets, y el caso separado de DER_mass_MMC."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import out_path
from .data import AUX, JET1_VARS, JET2_VARS, MMC, M_H, M_Z, SENTINEL, class_totals, \
    physics_columns
from .experiments import log


def run_eda(cfg, df: pd.DataFrame) -> dict:
    feats = [c for c in physics_columns(df) if c not in ("y", "jet_cat")]
    nj = df["PRI_jet_num"]
    res = {"n_events": int(len(df)), "n_columns_original": len(feats) + len(AUX),
           "n_physics": len(feats)}

    # 1. calidad
    F = df[feats].to_numpy(dtype=float)
    res["nan_count"] = int(np.isnan(F).sum())
    res["inf_count"] = int(np.isinf(F).sum())
    res["duplicates_physics_only"] = int(df.duplicated(subset=feats).sum())
    res["duplicates_incl_eventid"] = int(df.duplicated(subset=feats + ["EventId"]).sum())

    # 2. clases: eventos y rendimientos esperados
    tot = class_totals(df)
    res["n_signal"], res["n_background"] = int(df.y.sum()), int((1 - df.y).sum())
    res["sum_weight_signal"], res["sum_weight_background"] = tot[1], tot[0]
    res["b_over_s_events"] = res["n_background"] / res["n_signal"]
    res["b_over_s_weighted"] = tot[0] / tot[1]
    ks = df.groupby("KaggleSet").agg(n=("y", "size"), n_signal=("y", "sum"),
                                     sum_kaggleweight=("KaggleWeight", "sum"),
                                     sum_weight=("Weight", "sum"))
    ks.to_csv(out_path(cfg, "eda", "kaggleset_summary.csv"))

    # 3. centinela: conteos y correspondencia fila a fila
    rows = []
    for c in feats:
        n = int((df[c] == SENTINEL).sum())
        if n:
            rows.append({"variable": c, "n_sentinel": n, "pct": 100 * n / len(df)})
    sent = pd.DataFrame(rows).sort_values("n_sentinel", ascending=False)
    sent.to_csv(out_path(cfg, "eda", "sentinel_counts.csv"), index=False)
    res["n_vars_with_sentinel"] = len(sent)

    checks = {}
    for name, grp, cond in [("jet2", JET2_VARS, nj <= 1), ("jet1", JET1_VARS, nj == 0)]:
        masks = [(df[c] == SENTINEL).values for c in grp]
        checks[f"{name}_masks_identical"] = bool(all((m == masks[0]).all() for m in masks))
        checks[f"{name}_mask_equals_condition"] = bool((masks[0] == cond.values).all())
        checks[f"{name}_n_mismatch"] = int((masks[0] != cond.values).sum())
        pd.crosstab(nj, masks[0], rownames=["PRI_jet_num"], colnames=["sentinela"]).to_csv(
            out_path(cfg, "eda", f"crosstab_{name}.csv"))
    res.update(checks)
    allpt0 = df.loc[nj == 0, "PRI_jet_all_pt"]
    res["jet_all_pt_zero_when_no_jets"] = bool((allpt0 == 0).all())

    # 4. DER_mass_MMC indefinida
    mmc_na = df[MMC] == SENTINEL
    ct = pd.crosstab([nj, mmc_na], df["Label"])
    ct.to_csv(out_path(cfg, "eda", "crosstab_mmc_jets_label.csv"))
    for flag, name in [(False, "defined"), (True, "undefined")]:
        m = mmc_na == flag
        res[f"mmc_{name}_n"] = int(m.sum())
        res[f"mmc_{name}_signal_frac_events"] = float(df.y[m].mean())
        res[f"mmc_{name}_signal_frac_weighted"] = float(
            df.Weight[m & (df.y == 1)].sum() / df.Weight[m].sum())
    res["mmc_median_defined"] = float(df.loc[~mmc_na, MMC].median())

    # 5. estadísticos descriptivos (excluyendo el centinela), para la tabla del manuscrito
    desc = []
    for c in ["DER_mass_MMC", "DER_mass_vis", "DER_mass_transverse_met_lep", "PRI_tau_pt",
              "PRI_lep_pt", "PRI_met"]:
        v = df.loc[df[c] != SENTINEL, c]
        desc.append({"variable": c, "n": int(len(v)), "media": v.mean(), "mediana": v.median(),
                     "minimo": v.min(), "maximo": v.max()})
    pd.DataFrame(desc).to_csv(out_path(cfg, "eda", "descriptivos.csv"), index=False)

    with open(out_path(cfg, "eda", "eda_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    _eda_figures(cfg, df, sent)
    log("EDA completado: " + json.dumps({k: res[k] for k in
        ["duplicates_physics_only", "b_over_s_weighted", "jet2_mask_equals_condition",
         "jet1_mask_equals_condition"]}))
    return res


def _eda_figures(cfg, df, sent):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(sent["variable"][::-1], sent["pct"][::-1], color="#3b6ea5")
    ax.set_xlabel("Events with sentinel value (%)")
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "eda_centinela.pdf")); plt.close(fig)

    # Distribuciones por clase, ponderadas (física) y sin ponderar (simulación)
    vars_ = [(MMC, "$m_{\\mathrm{MMC}}$ (GeV)", (0, 250)),
             ("DER_mass_vis", "$m_{\\mathrm{vis}}$ (GeV)", (0, 200)),
             ("DER_mass_transverse_met_lep", "$m_T(\\ell, E_T^{\\mathrm{miss}})$ (GeV)", (0, 150)),
             ("PRI_tau_pt", "$p_T(\\tau_{\\mathrm{had}})$ (GeV)", (20, 120))]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for j, (c, lab, rng_) in enumerate(vars_):
        d = df[df[c] != SENTINEL]
        for i, weighted in enumerate([False, True]):
            ax = axes[i, j]
            for cls, name, col in [(0, "Fondo", "#d1495b"), (1, "Señal", "#00798c")]:
                m = d.y == cls
                ax.hist(d.loc[m, c], bins=60, range=rng_, density=True, histtype="step",
                        lw=1.5, color=col, label=name,
                        weights=d.loc[m, "Weight"] if weighted else None)
            if c == MMC:
                for mval in (M_Z, M_H):
                    ax.axvline(mval, color="gray", ls=":", lw=1)
            ax.set_xlabel(lab)
            ax.set_ylabel("Density (weighted)" if weighted else "Density (events)")
       
    axes[0, 0].legend()
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "eda_distribuciones.pdf")); plt.close(fig)
