"""Figuras (rótulos en español) y tablas LaTeX a partir de los CSV de resultados.
Solo lee resultados ya calculados: puede regenerarse sin reentrenar nada."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import out_path
from .data import M_H, M_Z, class_totals, eval_weights
from .experiments import get_split, load_preds, log
from .metrics import weighted_efficiencies

MODEL_NAMES = {"lr": "Regresión logística", "rf": "Random Forest", "xgb": "XGBoost", "mlp": "MLP",
               "xgb_w": "XGBoost (pesos)"}
COLORS = {"P1": "#1b4965", "P2": "#e07a5f", "P2_nophi": "#81b29a", "P3": "#f2cc8f",
          "P4_canon": "#6d597a"}


def _f(x, nd=4):
    return "--" if pd.isna(x) else f"{x:.{nd}f}"


def tex_escape(x) -> str:
    """Escapa '_' y '%' fuera de los entornos matemáticos $...$."""
    parts = str(x).split("$")
    for i in range(0, len(parts), 2):
        parts[i] = parts[i].replace("_", "\\_").replace("%", "\\%")
    return "$".join(parts)


def latex_table(df: pd.DataFrame, caption: str, label: str, path) -> None:
    """Tabla LaTeX. Con más de 25 filas usa longtable (paginable); con más de 7 columnas,
    reduce la tabla al ancho de la página. Requiere los paquetes booktabs y longtable."""
    cols = list(df.columns)
    spec = "l" * 2 + "r" * (len(cols) - 2)
    head = " & ".join(tex_escape(c) for c in cols) + " \\\\"
    body = [" & ".join(tex_escape(v) for v in r.values) + " \\\\" for _, r in df.iterrows()]
    if len(df) > 25:
        lines = ["{\\footnotesize", f"\\begin{{longtable}}{{{spec}}}",
                 f"\\caption{{{caption}}}\\label{{{label}}}\\\\", "\\toprule", head, "\\midrule",
                 "\\endfirsthead", "\\toprule", head, "\\midrule", "\\endhead",
                 "\\bottomrule", "\\endlastfoot"] + body + ["\\end{longtable}}"]
    else:
        tab = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head, "\\midrule"] + body + \
              ["\\bottomrule", "\\end{tabular}"]
        if len(cols) > 7:
            tab = ["\\resizebox{\\textwidth}{!}{%"] + tab + ["}"]
        lines = ["\\begin{table}[H]", "\\centering", f"\\caption{{{caption}}}",
                 f"\\label{{{label}}}", "\\small"] + tab + ["\\end{table}"]
    path.write_text("\n".join(lines), encoding="utf-8")


# Métrica principal de las hipótesis (config: hypotheses.metric); fija las figuras y
# tablas de comparación. "auc" = ROC-AUC sin pesos; "auc_w" = ROC-AUC ponderada.
MAIN = "auc"

# Idioma de los rótulos de las figuras (config: report.language = "es" | "en").
# Las figuras no llevan título: la descripción va en el pie de figura del manuscrito.
LANG = "es"
_T = {
    "es": {
        "auc": "ROC-AUC", "auc_w": "ROC-AUC ponderada", "ams_test": "AMS (prueba)",
        "strategy": "Estrategia",
        "eff_s": "Eficiencia de señal $\\varepsilon_S$ (ponderada)",
        "rej_b": "Rechazo de fondo $1/\\varepsilon_B$ (ponderado)",
        "mean_pred": "Probabilidad predicha media", "obs_frac": "Fracción observada de señal",
        "shap_bar": "Media de |SHAP| agrupado por observable (log-odds)",
        "shap_mmc": "SHAP de $m_{\\mathrm{MMC}}$ (log-odds)",
        "shap_swarm": "Valor SHAP agrupado (log-odds); color: cuantil del valor del observable",
        "spearman": "$\\rho$ de Spearman", "wtau": "$\\tau$ ponderada",
        "auc_w_test": "ROC-AUC ponderada (prueba)", "test": "prueba",
        "n_train": "Eventos de entrenamiento", "lr": "Regresión logística",
        "delta_ref": "vs. referencia (IC 95%)",
        "z_cut": "Significancia de Asimov, mejor corte único",
        "z_bin": "Significancia binada de Asimov (forma completa)",
        "phys_pred": "Probabilidad física predicha (tras cambio de prior)",
        "phys_obs": "Fracción de señal ponderada observada",
        "auc_w_xgb": "ROC-AUC ponderada (XGBoost)",
        "models": {"lr": "Regresión logística", "rf": "Random Forest", "xgb": "XGBoost",
                   "mlp": "MLP", "xgb_w": "XGBoost (pesos)"},
    },
    "en": {
        "auc": "ROC-AUC", "auc_w": "Weighted ROC-AUC", "ams_test": "AMS (test)",
        "strategy": "Strategy",
        "eff_s": "Signal efficiency $\\varepsilon_S$ (weighted)",
        "rej_b": "Background rejection $1/\\varepsilon_B$ (weighted)",
        "mean_pred": "Mean predicted probability", "obs_frac": "Observed signal fraction",
        "shap_bar": "Mean |grouped SHAP| per observable (log-odds)",
        "shap_mmc": "SHAP value of $m_{\\mathrm{MMC}}$ (log-odds)",
        "shap_swarm": "Grouped SHAP value (log-odds); color: observable value quantile",
        "spearman": "Spearman $\\rho$", "wtau": "Weighted $\\tau$",
        "auc_w_test": "Weighted ROC-AUC (test)", "test": "test",
        "n_train": "Training events", "lr": "Logistic regression",
        "delta_ref": "vs. reference (95% CI)",
        "z_cut": "Asimov significance, best single cut",
        "z_bin": "Binned Asimov significance (full shape)",
        "phys_pred": "Predicted physical probability (after prior shift)",
        "phys_obs": "Observed weighted signal fraction",
        "auc_w_xgb": "Weighted ROC-AUC (XGBoost)",
        "models": {"lr": "Logistic regression", "rf": "Random Forest", "xgb": "XGBoost",
                   "mlp": "MLP", "xgb_w": "XGBoost (weighted)"},
    },
}


def L(key):
    return _T[LANG][key]


def make_report(cfg, df):
    global MAIN, LANG
    MAIN = cfg.get("hypotheses", {}).get("metric", "auc")
    LANG = cfg.get("report", {}).get("language", "es")
    if LANG not in _T:
        raise SystemExit(f"report.language debe ser 'es' o 'en', no {LANG!r}")
    _tables(cfg)
    _fig_strategies(cfg)
    _fig_roc(cfg, df)
    _fig_calibration(cfg)
    _fig_shap(cfg)
    _fig_stability(cfg)
    _fig_gap(cfg)
    _fig_learning(cfg)
    _fig_significance(cfg)
    _fig_physical_calibration(cfg)
    _fig_categories(cfg)
    _extra_tables(cfg)
    log(f"figuras y tablas en {cfg['output_dir']}/figures y /tables")


#tablas
def _tables(cfg):
    p = out_path(cfg, "metrics", "summary_random.csv")
    if p.exists():
        s = pd.read_csv(p)
        t = pd.DataFrame({
            "Modelo": s.model.map(MODEL_NAMES), "Estrategia": s.strategy,
            "AUC": [f"{a:.4f} $\\pm$ {_f(b)}" for a, b in zip(s.auc_mean, s.auc_sd)],
            "AUC pond.": [f"{a:.4f} $\\pm$ {_f(b)}" for a, b in zip(s.auc_w_mean, s.auc_w_sd)],
            "AMS": [f"{a:.3f} $\\pm$ {_f(b, 3)}" for a, b in zip(s.ams_mean, s.ams_sd)],
            "$1/\\varepsilon_B$(0.5)": [f"{a:.1f}" for a in s.rej_50_mean],
            "Brier": [f"{a:.4f}" for a in s.brier_mean], "ECE": [f"{a:.4f}" for a in s.ece_mean],
            "Semillas": s.n_seeds})
        latex_table(t, "Desempeño en prueba (partición aleatoria): media $\\pm$ desviación "
                       "estándar entre semillas de entrenamiento. AMS con pesos renormalizados "
                       "por clase y umbral elegido en validación.", "tab:main",
                    out_path(cfg, "tables", "tab_main.tex"))
    p = out_path(cfg, "metrics", "paired_random.csv")
    if p.exists():
        d = pd.read_csv(p)
        d = d[d.metric.isin([MAIN, "ams"])]
        t = pd.DataFrame({"A": d.A, "B": d.B, "Métrica": d.metric,
                          "Dif. (A$-$B)": d.diff_boot_mean.map(lambda x: f"{x:+.4f}"),
                          "IC 95%": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(d.ci_low, d.ci_high)],
                          "$p_{\\mathrm{boot}}$": d.p_boot.map(lambda x: f"{x:.3f}"),
                          "Dif. semillas": [f"{a:+.4f} $\\pm$ {_f(b)}" for a, b in
                                            zip(d.seed_diff_mean, d.seed_diff_sd)]})
        latex_table(t, "Comparaciones pareadas (bootstrap del conjunto de prueba, semilla 0) y "
                       "diferencia media entre semillas emparejadas.", "tab:paired",
                    out_path(cfg, "tables", "tab_paired.tex"))
    p = out_path(cfg, "metrics", "summary_official.csv")
    if p.exists():
        s = pd.read_csv(p)
        t = pd.DataFrame({"Modelo": s.model.map(MODEL_NAMES), "Estrategia": s.strategy,
                          "AMS (v)": [f"{a:.3f} $\\pm$ {_f(b, 3)}" for a, b in zip(s.ams_mean, s.ams_sd)],
                          "AMS (b)": [f"{a:.3f}" for a in s.ams_val_mean],
                          "AUC pond.": [f"{a:.4f}" for a in s.auc_w_mean],
                          "Fracción aceptada": [f"{a:.3f}" for a in s.accepted_frac_mean]})
        latex_table(t, "Protocolo oficial (KaggleSet): entrenamiento en \\texttt{t}, umbral en "
                       "\\texttt{b} (tabla pública), evaluación en \\texttt{v} (tabla privada) "
                       "con KaggleWeight.", "tab:official", out_path(cfg, "tables", "tab_official.tex"))
    p = out_path(cfg, "metrics", "gap_ladder.csv")
    if p.exists():
        g = pd.read_csv(p)
        t = pd.DataFrame({"Paso": g.step, "AUC pond.": g.auc_w.map(lambda x: f"{x:.4f}"),
                          "Brecha cerrada (AUC pond.)": [
                              f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in
                              zip(g.auc_w_gap_closed, g.auc_w_gap_ci_low, g.auc_w_gap_ci_high)],
                          "AMS": g.ams.map(lambda x: f"{x:.3f}")})
        latex_table(t, "Escalera de modelos logísticos: fracción de la brecha con XGBoost (P2) "
                       "cerrada por cada representación física.", "tab:gap",
                    out_path(cfg, "tables", "tab_gap.tex"))
    rows = []
    for f in sorted(out_path(cfg, "tuning", "x").parent.glob("*.json")):
        r = json.loads(f.read_text())
        rows.append({"Modelo": r["model"], "Estrategia": r["strategy"],
                     "Hiperparámetros": json.dumps(r["best"]["params"]).replace("{", "").replace("}", ""),
                     "Val.": f"{r['best']['score']:.4f}", "Intentos": r["n_iter"]})
    if rows:
        latex_table(pd.DataFrame(rows), "Hiperparámetros seleccionados en validación "
                    "(mismo presupuesto de búsqueda para cada combinación).", "tab:hparams",
                    out_path(cfg, "tables", "tab_hparams.tex"))
    p = out_path(cfg, "interpret", "symmetry_invariance.csv")
    if p.exists():
        s = pd.read_csv(p)
        s["tipo"] = np.where(s["transform"].str.startswith("rot"), "rotación $\\phi$", "reflexión $(\\eta,\\phi)$")
        a = s.groupby(["strategy", "tipo"]).agg(dp=("mean_abs_dp", "mean"), p99=("p99_abs_dp", "mean"),
                                                dauc=("auc_transf", "mean"), auc=("auc_orig", "mean"))
        a = a.reset_index()
        t = pd.DataFrame({"Estrategia": a.strategy, "Transformación": a.tipo,
                          "$\\langle|\\Delta p|\\rangle$": a.dp.map(lambda x: f"{x:.2e}"),
                          "P99 $|\\Delta p|$": a.p99.map(lambda x: f"{x:.2e}"),
                          "$\\Delta$AUC": (a.dauc - a.auc).map(lambda x: f"{x:+.1e}")})
        latex_table(t, "Invariancia de XGBoost bajo simetrías exactas de las colisiones $pp$.",
                    "tab:symmetry", out_path(cfg, "tables", "tab_symmetry.tex"))


#  figuras
def _fig_strategies(cfg):
    p = out_path(cfg, "metrics", "summary_random.csv")
    if not p.exists():
        return
    s = pd.read_csv(p)
    models = [m for m in MODEL_NAMES if m in set(s.model)]
    strats = [x for x in COLORS if x in set(s.strategy)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, met, lab in [(axes[0], MAIN, L(MAIN)), (axes[1], "ams", L("ams_test"))]:
        for i, m in enumerate(models):
            for j, st in enumerate(strats):
                r = s[(s.model == m) & (s.strategy == st)]
                if r.empty:
                    continue
                x = i + (j - (len(strats) - 1) / 2) * 0.13
                ax.errorbar(x, r[f"{met}_mean"].iloc[0], yerr=np.nan_to_num(r[f"{met}_sd"].iloc[0]),
                            fmt="o", color=COLORS[st], label=st if i == 0 else None, capsize=3)
        ax.set_xticks(range(len(models)), [L("models")[m] for m in models])
        ax.set_ylabel(lab); ax.grid(alpha=0.3)
    axes[0].legend(title=L("strategy"), fontsize=8)
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_estrategias.pdf")); plt.close(fig)


def _fig_roc(cfg, df):
    sp = get_split(cfg, df, "random")
    y = df["y"].values[sp["test"]]
    w = eval_weights(df, sp["test"], "random", class_totals(df))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for m in MODEL_NAMES:
        pr = load_preds(cfg, "random", m, "P2", 1)
        if not pr:
            continue
        es, eb, nb = weighted_efficiencies(pr[0]["p_test"].astype(float), y, w)
        ok = nb >= 5
        ax.plot(es[ok], 1 / np.maximum(eb[ok], 1e-12), label=L("models")[m])
    ax.set_yscale("log"); ax.set_xlabel(L("eff_s"))
    ax.set_ylabel(L("rej_b"))
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_roc_rechazo.pdf")); plt.close(fig)


def _fig_calibration(cfg):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
    any_ = False
    for m in MODEL_NAMES:
        f = out_path(cfg, "metrics", "random", f"reliability__{m}__P2.npy")
        if f.exists():
            r = np.load(f)
            ax.errorbar(r[:, 0], r[:, 1], yerr=1.96 * r[:, 2], fmt="o-", ms=3, capsize=2,
                        label=L("models")[m])
            any_ = True
    if any_:
        ax.set_xlabel(L("mean_pred")); ax.set_ylabel(L("obs_frac"))
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_calibracion.pdf"))
    plt.close(fig)


def _fig_shap(cfg):
    p = out_path(cfg, "interpret", "importance_by_seed.csv")
    if not p.exists():
        return
    imp = pd.read_csv(p)
    obs = [c for c in imp.columns if c not in ("strategy", "seed")]
    d = imp[imp.strategy == "P2"][obs]
    order = d.mean().sort_values(ascending=False).index[:20][::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(order, d[order].mean(), xerr=d[order].std(ddof=1) if len(d) > 1 else None,
            color="#3b6ea5", capsize=2)
    ax.set_xlabel(L("shap_bar"))
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_shap_global.pdf")); plt.close(fig)

    f = out_path(cfg, "interpret", "shap_sample__P2.npz")
    if not f.exists():
        return
    z = np.load(f, allow_pickle=True)
    S, V, names = z["shap"], z["values"], list(z["observables"])
    j = names.index("DER_mass_MMC")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ok = ~np.isnan(V[:, j])
    ax.scatter(V[ok, j], S[ok, j], s=2, alpha=0.3, c=z["labels"][ok], cmap="coolwarm")
    for mval, lab in [(M_Z, "$m_Z$"), (M_H, "$m_H$")]:
        ax.axvline(mval, color="k", ls=":", lw=1); ax.text(mval + 2, ax.get_ylim()[1] * 0.9, lab)
    ax.set_xlim(0, 300); ax.set_xlabel("$m_{\\mathrm{MMC}}$ (GeV)")
    ax.set_ylabel(L("shap_mmc"))
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_shap_dependencia_mmc.pdf")); plt.close(fig)

    top = list(np.argsort(-np.abs(S).mean(0))[:10])[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    rng = np.random.default_rng(0)
    for row, k in enumerate(top):
        v = V[:, k]
        col = np.full(len(v), 0.5)
        okk = ~np.isnan(v)
        if okk.sum() > 1:
            col[okk] = pd.Series(v[okk]).rank(pct=True).values
        ax.scatter(S[:, k], row + rng.uniform(-0.3, 0.3, len(v)), c=col, cmap="viridis",
                   s=2, alpha=0.4)
    ax.set_yticks(range(len(top)), [names[k] for k in top])
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel(L("shap_swarm"))
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_shap_beeswarm.pdf")); plt.close(fig)


def _fig_stability(cfg):
    p = out_path(cfg, "interpret", "rank_agreement_pairs.csv")
    if not p.exists():
        return
    a = pd.read_csv(p)
    groups = sorted(a.pair.unique(), key=lambda x: ("|" in x, x))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, met, lab in [(axes[0], "spearman", L("spearman")),
                         (axes[1], "weighted_tau", L("wtau"))]:
        data = [a[a.pair == g][met].values for g in groups]
        bp = ax.boxplot(data, patch_artist=True)
        for patch, g in zip(bp["boxes"], groups):
            patch.set_facecolor("#cfe1f2" if "|" not in g else "#f4d6cc")
        ax.set_xticks(range(1, len(groups) + 1), [g.replace("|", "\n") for g in groups],
                      rotation=90, fontsize=7)
        ax.set_ylabel(lab); ax.grid(alpha=0.3)
    # azul = misma estrategia (referencia nula); rojo = entre estrategias (va en el pie)
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_estabilidad.pdf")); plt.close(fig)


def _fig_gap(cfg):
    p = out_path(cfg, "metrics", "gap_ladder.csv")
    if not p.exists():
        return
    g = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(g))
    ax.bar(x, g.auc_w, yerr=[g.auc_w - g.auc_w_ci_low, g.auc_w_ci_high - g.auc_w],
           color=["#999"] + ["#3b6ea5"] * (len(g) - 2) + ["#e07a5f"], capsize=3)
    ax.set_xticks(x, g.step)
    lo = g.auc_w_ci_low.min()
    ax.set_ylim(lo - 0.01, g.auc_w_ci_high.max() + 0.005)
    ax.set_ylabel(L("auc_w_test"))
    for xi, v in zip(x, g.auc_w_gap_closed):
        ax.text(xi, lo - 0.008, f"{100 * v:.0f}%", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_brecha.pdf")); plt.close(fig)


# análisis adicionales
def _fig_learning(cfg):
    p = out_path(cfg, "metrics", "learning_curves_runs.csv")
    if not p.exists():
        return
    r = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, fam in zip(axes, ["xgb", "lr"]):
        d = r[r.model == fam]
        for name, g in d.groupby("config"):
            m = g.groupby("n_train")[MAIN].agg(["mean", "std", "count"]).reset_index()
            err = m["std"].fillna(0) / np.sqrt(m["count"])
            col = COLORS.get(name.replace("xgb_", ""), None)
            ax.errorbar(m["n_train"], m["mean"], yerr=1.96 * err, marker="o", ms=3, capsize=2,
                        label=name, color=col)
        ax.set_xscale("log"); ax.set_xlabel(L("n_train"))
        ax.set_ylabel(f"{L(MAIN)} ({L('test')})"); ax.grid(alpha=0.3, which="both")
        ax.set_title("XGBoost" if fam == "xgb" else L("lr"))
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_curvas_aprendizaje.pdf")); plt.close(fig)

    q = out_path(cfg, "metrics", "learning_curves_paired.csv")
    if q.exists():
        d = pd.read_csv(q)
        d = d[(d.metric == MAIN) & (d.config != d.reference)]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, fam in zip(axes, ["xgb", "lr"]):
            for name, g in d[d.family == fam].groupby("config"):
                g = g.sort_values("n_train")
                ax.errorbar(g.n_train, g.diff_mean, yerr=[g.diff_mean - g.ci_low, g.ci_high - g.diff_mean],
                            marker="o", ms=3, capsize=2, label=name,
                            color=COLORS.get(name.replace("xgb_", ""), None))
            ax.axhline(0, color="k", lw=0.8); ax.set_xscale("log")
            ax.set_xlabel(L("n_train"))
            ax.set_ylabel(f"$\\Delta$ {L(MAIN)} {L('delta_ref')}")
            ax.set_title("XGBoost (ref. P2)" if fam == "xgb" else f"{L('lr')} (ref. L0)")
            ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_curvas_diferencias.pdf")); plt.close(fig)


def _fig_significance(cfg):
    p = out_path(cfg, "metrics", "significance_prior_summary.csv")
    if not p.exists():
        return
    s = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for st, g in s.groupby("strategy"):
        ax.errorbar(g.z_cut_constrained_mean, g.z_binned_mean, xerr=g.z_cut_constrained_sd.fillna(0),
                    yerr=g.z_binned_sd.fillna(0), fmt="o", color=COLORS.get(st), label=st, capsize=2)
        for _, r in g.iterrows():
            ax.annotate(r.model, (r.z_cut_constrained_mean, r.z_binned_mean), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
    lim = [0, max(s.z_binned_mean.max(), s.z_cut_constrained_mean.max()) * 1.1]
    ax.plot(lim, lim, ls="--", color="gray", lw=1)
    ax.set_xlabel(L("z_cut"))
    ax.set_ylabel(L("z_bin"))
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_significancia.pdf")); plt.close(fig)


def _fig_physical_calibration(cfg):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    any_ = False
    for m in list(MODEL_NAMES):
        f = out_path(cfg, "metrics", "random", f"reliability_weighted__{m}__P2.npy")
        if f.exists():
            r = np.load(f)
            if len(r):
                ax.plot(r[:, 0], np.maximum(r[:, 1], 1e-7), "o-", ms=3, label=L("models")[m])
                any_ = True
    if any_:
        ax.plot([1e-6, 1], [1e-6, 1], ls="--", color="gray", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(L("phys_pred"))
        ax.set_ylabel(L("phys_obs"))
        ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
        fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_calibracion_fisica.pdf"))
    plt.close(fig)


def _fig_categories(cfg):
    p = out_path(cfg, "metrics", "per_category_summary.csv")
    if not p.exists():
        return
    s = pd.read_csv(p)
    s = s[(s.model == "xgb") & (s.category != "combinada")]
    if s.empty:
        return
    cats = ["0 jets", "1 jet", ">=2 jets"]
    strats = [x for x in COLORS if x in set(s.strategy)]
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, st in enumerate(strats):
        g = s[s.strategy == st].set_index("category").reindex(cats)
        x = np.arange(len(cats)) + (j - (len(strats) - 1) / 2) * 0.14
        ax.errorbar(x, g.auc_w_mean, yerr=g.auc_w_sd.fillna(0), fmt="o", color=COLORS[st],
                    label=st, capsize=2)
    ax.set_xticks(range(len(cats)), ["0 jets", "1 jet", "$\\geq$2 jets"])
    ax.set_ylabel(L("auc_w_xgb")); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path(cfg, "figures", "fig_categorias.pdf")); plt.close(fig)


def _extra_tables(cfg):
    p = out_path(cfg, "metrics", "significance_prior_summary.csv")
    if p.exists():
        s = pd.read_csv(p)
        t = pd.DataFrame({
            "Modelo": s.model.map(MODEL_NAMES), "Estrategia": s.strategy,
            "AMS (corte)": [f"{a:.3f} $\\pm$ {_f(b, 3)}" for a, b in zip(s.ams_cut_mean, s.ams_cut_sd)],
            "$Z$ corte": [f"{a:.3f} $\\pm$ {_f(b, 3)}" for a, b in zip(s.z_cut_constrained_mean, s.z_cut_constrained_sd)],
            "$Z$ binada": [f"{a:.3f} $\\pm$ {_f(b, 3)}" for a, b in zip(s.z_binned_mean, s.z_binned_sd)],
            "Ganancia forma": s.gain_shape_over_cut_mean.map(lambda x: f"{x:.3f}"),
            "ECE$_w$ sin corr.": s.ece_w_raw_mean.map(lambda x: f"{x:.2e}"),
            "ECE$_w$ prior físico": s.ece_w_prior_shift_mean.map(lambda x: f"{x:.2e}"),
            "$\\hat s/s$ (todos)": s.yield_ratio_all_mean.map(lambda x: f"{x:.3f}"),
            "$\\hat s/s$ (selec.)": s.yield_ratio_selected_mean.map(lambda x: f"{x:.3f}"),
            "$\\Lambda$ en el umbral": s.lambda_at_threshold_mean.map(lambda x: f"{x:.1f}")})
        latex_table(t, "Significancia de un corte (AMS del desafío y Asimov con la misma protección "
                       "estadística que los bins) frente a la significancia binada de la forma de la salida, y calibración ponderada antes y después del cambio "
                       "al prior físico. $\\hat s/s$: rendimiento de señal predicho ($\\sum w\\,p$) sobre el observado. $\\Lambda$: razón de densidades $p_s/p_b$ estimada en el "
                       "umbral óptimo.", "tab:significance",
                    out_path(cfg, "tables", "tab_significance.tex"))
    p = out_path(cfg, "metrics", "per_category_summary.csv")
    if p.exists():
        s = pd.read_csv(p)
        s = s[s.model == "xgb"]
        t = pd.DataFrame({"Modelo": s.model.map(MODEL_NAMES), "Estrategia": s.strategy,
                          "Categoría": s.category,
                          "AUC pond.": s.auc_w_mean.map(lambda x: _f(x)),
                          "AMS": [f"{a:.3f} $\\pm$ {_f(b, 3)}" for a, b in zip(s.ams_mean, s.ams_sd)]})
        latex_table(t, "Desempeño de XGBoost por categoría de jets; \\emph{combinada} = "
                       "$\\sqrt{\\sum_k \\mathrm{AMS}_k^2}$ con umbral propio por categoría.",
                    "tab:categories", out_path(cfg, "tables", "tab_categories.tex"))
    p = out_path(cfg, "metrics", "learning_curves_paired.csv")
    if p.exists():
        d = pd.read_csv(p)
        d = d[(d.metric == MAIN) & (d.config != d.reference)]
        t = pd.DataFrame({"Configuración": d.config, "Referencia": d.reference,
                          "$N_{\\mathrm{train}}$": d.n_train,
                          f"$\\Delta$ {_T['es'][MAIN]}": d.diff_mean.map(lambda x: f"{x:+.4f}"),
                          "IC 95%": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(d.ci_low, d.ci_high)],
                          "Réplicas": d.n_reps})
        latex_table(t, "Curvas de aprendizaje: diferencia pareada (mismas submuestras) frente a "
                       "la referencia de cada familia.", "tab:learning",
                    out_path(cfg, "tables", "tab_learning.tex"))
