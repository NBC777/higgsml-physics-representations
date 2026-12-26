"""Contraste automático de las hipótesis H1--H7 con los criterios fijados antes de la
ejecución (manuscrito, Tabla de criterios de decisión).

Veredictos: "confirmada", "refutada" o "no concluyente". Cada fila lleva la evidencia
numérica usada, leída de los archivos de los pasos anteriores; si falta un archivo, la
hipótesis queda "sin datos" y se indica qué paso hay que correr.

Diferencia ESTABLECIDA = el IC bootstrap pareado del 95 % excluye el cero Y la diferencia
media entre semillas emparejadas tiene el mismo signo que la diferencia bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import out_path
from .experiments import log

CONF, REF, NC, ND = "confirmada", "refutada", "no concluyente", "sin datos"


def _read(cfg, *parts):
    p = out_path(cfg, *parts)
    return pd.read_csv(p) if p.exists() else None


def _established(r) -> int:
    """+1 / -1 si la diferencia A-B está establecida en ese sentido; 0 si no."""
    if r.ci_low > 0:
        sign = 1
    elif r.ci_high < 0:
        sign = -1
    else:
        return 0
    sd = r.seed_diff_mean
    if pd.isna(sd) or np.sign(sd) != sign:
        return 0
    return sign


def _pair(paired, a, b, metric):
    r = paired[(paired.A == a) & (paired.B == b) & (paired.metric == metric)]
    return None if r.empty else r.iloc[0]


def _fmt(r):
    return (f"{r.A} − {r.B}: {r.diff_boot_mean:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}], "
            f"semillas {r.seed_diff_mean:+.4f}")


def evaluate_hypotheses(cfg) -> pd.DataFrame:
    hc = cfg.get("hypotheses", {})
    met = hc.get("metric", "auc")
    alpha = float(hc.get("alpha", 0.05))
    rows = []
    paired = _read(cfg, "metrics", "paired_random.csv")

    def add(h, verdict, evidence):
        rows.append({"hipotesis": h, "veredicto": verdict, "evidencia": evidence})

    # H1: árboles, P1 vs P2 sin diferencia establecida
    if paired is None:
        add("H1", ND, "falta metrics/paired_random.csv (paso evaluate)")
        add("H2", ND, "falta metrics/paired_random.csv (paso evaluate)")
        add("H3", ND, "falta metrics/paired_random.csv (paso evaluate)")
    else:
        ev, est = [], []
        for m in ("rf", "xgb"):
            r = _pair(paired, f"{m}/P1", f"{m}/P2", met)
            if r is not None:
                ev.append(_fmt(r)); est.append(_established(r))
        add("H1", ND if not ev else (CONF if all(e == 0 for e in est) else REF), "; ".join(ev))

        # H2: LR y MLP, P2 no peor que P1  (A=P1, B=P2: P2 peor <=> diferencia > 0 establecida)
        ev, est = [], []
        for m in ("lr", "mlp"):
            r = _pair(paired, f"{m}/P1", f"{m}/P2", met)
            if r is not None:
                ev.append(_fmt(r)); est.append(_established(r))
        add("H2", ND if not ev else (REF if any(e == 1 for e in est) else CONF), "; ".join(ev))

        # H3: XGBoost, P2_nophi no peor que P2 y P3 no mejor que P2_nophi
        r1 = _pair(paired, "xgb/P2_nophi", "xgb/P2", met)
        r2 = _pair(paired, "xgb/P3", "xgb/P2_nophi", met)
        if r1 is None or r2 is None:
            add("H3", ND, "faltan comparaciones xgb/P2_nophi−P2 o xgb/P3−P2_nophi")
        else:
            bad = _established(r1) == -1 or _established(r2) == 1
            add("H3", REF if bad else CONF, f"{_fmt(r1)}; {_fmt(r2)}")

    # H4: curvas de aprendizaje, XGBoost P4 vs P2
    lc = _read(cfg, "metrics", "learning_curves_paired.csv")
    small = [float(f) for f in hc.get("h4_small_fractions", [0.01, 0.03, 0.1])]
    if lc is None:
        add("H4", ND, "falta metrics/learning_curves_paired.csv (paso learning)")
    else:
        d = lc[(lc.config == "xgb_P4_canon") & (lc.metric == met)].sort_values("frac")
        if d.empty:
            add("H4", ND, "sin filas xgb_P4_canon en las curvas de aprendizaje")
        else:
            pos_small = bool(((d.frac.isin(small)) & (d.ci_low > 0)).any())
            shrinks = bool(d.diff_mean.iloc[-1] < d.diff_mean.iloc[0])
            n = lambda x: "n/d" if pd.isna(x) else f"{x:+.4f}"
            ev = "; ".join(f"f={f:g}: {n(m)} [{n(a)}, {n(b)}]"
                           for f, m, a, b in zip(d.frac, d.diff_mean, d.ci_low, d.ci_high))
            add("H4", CONF if (pos_small and shrinks) else REF, ev)

    # H5: fracción de la brecha cerrada por L2
    gap = _read(cfg, "metrics", "gap_ladder.csv")
    thr = hc.get("h5_threshold")
    if gap is None or gap[gap.step == "L2"].empty:
        add("H5", ND, "falta metrics/gap_ladder.csv (paso gap)")
    else:
        g = gap[gap.step == "L2"].iloc[0]
        val, lo, hi = g[f"{met}_gap_closed"], g[f"{met}_gap_ci_low"], g[f"{met}_gap_ci_high"]
        ev = f"L2 cierra {val:.3f} [{lo:.3f}, {hi:.3f}] de la brecha"
        if thr is None:
            add("H5", NC, ev + " (umbral h5_threshold no fijado en la configuración)")
        else:
            thr = float(thr)
            v = CONF if lo >= thr else (REF if hi < thr else NC)
            add("H5", v, ev + f"; umbral {thr:.2f}")

    # H6: cociente significancia binada / corte único, XGBoost con P2
    gb = _read(cfg, "metrics", "significance_gain_bootstrap.csv")
    ps = _read(cfg, "metrics", "significance_prior_per_seed.csv")
    if gb is None or ps is None:
        add("H6", ND, "faltan archivos del paso significance")
    else:
        b = gb[(gb.model == "xgb") & (gb.strategy == "P2")]
        s = ps[(ps.model == "xgb") & (ps.strategy == "P2")]["gain_shape_over_cut"]
        if b.empty or s.empty:
            add("H6", ND, "sin filas xgb/P2 en el paso significance")
        else:
            b = b.iloc[0]
            sd = s.std(ddof=1) if len(s) > 1 else 0.0
            ok_boot, ok_seed = b.ci_low > 1, (s.mean() - 2 * sd) > 1
            v = CONF if (ok_boot and ok_seed) else (REF if b.ci_high <= 1 else NC)
            ev = (f"bootstrap {b.gain_shape_over_cut:.4f} [{b.ci_low:.4f}, {b.ci_high:.4f}]; "
                  f"semillas {s.mean():.4f} ± {sd:.4f} (n={len(s)})")
            if "n_discarded" in b and b.n_discarded > 0:
                ev += (f"; aviso: {int(b.n_discarded)} remuestreos sin fondo sobre el corte "
                       f"({int(b.n_bkg_events_above_cut_test)} eventos de fondo en la prueba)")
            add("H6", v, ev)

    # H7: prueba de permutación de la estabilidad SHAP
    pt = _read(cfg, "interpret", "stability_permutation_tests.csv")
    if pt is None or pt.empty:
        add("H7", ND, "falta interpret/stability_permutation_tests.csv (paso interpret)")
    else:
        rej = pt[pt.p_perm < alpha]
        ev = "; ".join(f"{a}–{b}: p={p:.4f}" for a, b, p in zip(pt.A, pt.B, pt.p_perm))
        add("H7", CONF if rej.empty else REF, ev)

    res = pd.DataFrame(rows)
    res.to_csv(out_path(cfg, "metrics", "hypotheses.csv"), index=False)
    _latex(cfg, res, met)
    log("hipótesis: " + ", ".join(f"{h}={v}" for h, v in zip(res.hipotesis, res.veredicto)))
    return res


def _latex(cfg, res, met):
    esc = lambda x: (str(x).replace("_", "\\_").replace("%", "\\%")
                     .replace("&", "\\&").replace("−", "$-$"))
    lines = ["\\begin{table}[H]", "\\centering",
             f"\\caption{{Contraste de las hipótesis con los criterios fijados antes de la "
             f"ejecución (métrica principal: {esc(met)}).}}", "\\label{tab:hipotesis}",
             "\\footnotesize", "\\begin{tabularx}{\\textwidth}{llX}", "\\toprule",
             "Hipótesis & Veredicto & Evidencia \\\\", "\\midrule"]
    for h, v, e in zip(res.hipotesis, res.veredicto, res.evidencia):
        lines.append(f"{h} & {esc(v)} & {esc(e)} \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}", "\\end{table}"]
    out_path(cfg, "tables", "tab_hipotesis.tex").write_text("\n".join(lines) + "\n",
                                                            encoding="utf-8")
