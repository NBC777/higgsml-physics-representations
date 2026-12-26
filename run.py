"""Punto de entrada único del análisis.

Uso:
    python run.py                               # todo, en orden, con config.yaml
    python run.py all       --config config_prueba.yaml    # prueba rápida con datos sintéticos
    python run.py eda       --config config.yaml
    python run.py tune      --config ...               # búsqueda de hiperparámetros
    python run.py train     --config ...              # partición aleatoria, todas las semillas
    python run.py weights   --config ...               # XGBoost con pesos de evento (ablación)
    python run.py official  --config ...         # partición oficial KaggleSet
    python run.py evaluate  --config ...                 # métricas, IC bootstrap, pareadas
    python run.py significance --config ...               # significancia binada + prior físico
    python run.py interpret --config ...                 # SHAP agrupado + estabilidad
    python run.py symmetry  --config ...                # invariancia bajo simetrías
    python run.py gap       --config ...                # escalera de la brecha no lineal
    python run.py categories --config ...                # métricas por categoría de jets
    python run.py learning  --config ...              # curvas de aprendizaje
    python run.py hypotheses --config ...               # contraste automático de H1--H7
    python run.py report    --config ...               # figuras y tablas LaTeX

Cada paso guarda sus salidas y se puede relanzar: lo ya calculado no se repite.
Para recalcular un paso, borre su carpeta dentro de output_dir.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from higgsml.config import load_config, record_environment
from higgsml.config import out_path
from higgsml.data import check_rows, ensure_data, load_dataset, met_phi_centrality_check
from higgsml.experiments import FeatureCache, log, train_and_predict, tune
from higgsml.features import set_met_phi_centrality_odd

STEPS = ["eda", "tune", "train", "weights", "official", "evaluate", "significance", "interpret",
         "symmetry", "gap", "categories", "learning", "hypotheses", "report"]


def resolve_met_phi_parity(cfg, df) -> bool:
    """Fija la paridad de DER_met_phi_centrality bajo (eta,phi)->(-eta,-phi).
    symmetry.met_phi_centrality: auto (verifica en el archivo) | invariant | odd."""
    mode = cfg.get("symmetry", {}).get("met_phi_centrality", "auto")
    chk = met_phi_centrality_check(df)
    chk["mode"] = mode
    if mode == "auto":
        if chk["odd_under_reflection"] is None:
            raise SystemExit(
                "No se pudo decidir la fórmula de DER_met_phi_centrality "
                f"(F1 {chk['F1_match_sign_negative']:.3f}, F2 {chk['F2_match_sign_negative']:.3f}). "
                "Fije symmetry.met_phi_centrality: invariant | odd en la configuración.")
        odd = bool(chk["odd_under_reflection"])
    elif mode in ("invariant", "odd"):
        odd = mode == "odd"
    else:
        raise SystemExit(f"symmetry.met_phi_centrality inválido: {mode}")
    chk["odd_used"] = odd
    with open(out_path(cfg, "eda", "met_phi_centrality_check.json"), "w", encoding="utf-8") as fh:
        json.dump(chk, fh, indent=2)
    # Coherencia con ejecuciones anteriores: la paridad cambia la representación P4.
    man = out_path(cfg, "logs", "run_manifest.json")
    prev = json.loads(man.read_text()) if man.exists() else {}
    if "met_phi_centrality_odd" in prev and prev["met_phi_centrality_odd"] != odd:
        p4 = list(Path(cfg["output_dir"]).rglob("*P4_canon*"))
        if p4:
            raise SystemExit(
                "La paridad de DER_met_phi_centrality cambió respecto de la ejecución anterior "
                f"y existen {len(p4)} resultados de P4_canon calculados con la otra. Borre "
                f"{cfg['output_dir']} (o esos archivos) y vuelva a correr.")
    prev["met_phi_centrality_odd"] = odd
    man.write_text(json.dumps(prev, indent=2))
    set_met_phi_centrality_odd(odd)
    log(f"DER_met_phi_centrality: fórmula {chk['formula']} "
        f"(F1 {chk['F1_match_sign_negative']:.3f}, F2 {chk['F2_match_sign_negative']:.3f}); "
        f"{'cambia de signo' if odd else 'invariante'} bajo la reflexión")
    return odd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", default="all", choices=STEPS + ["all"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data", default=None, help="ruta del CSV (sobrescribe data_path)")
    ap.add_argument("--models", nargs="+", default=None,
                    help="limita tune/train a estos modelos (para repartir el trabajo)")
    ap.add_argument("--strategies", nargs="+", default=None,
                    help="limita tune/train a estas estrategias")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.data:
        cfg["data_path"] = args.data
    if args.models:
        cfg["models"] = [m for m in cfg["models"] if m in args.models]
    if args.strategies:
        cfg["strategies"] = [x for x in cfg["strategies"] if x in args.strategies]
    env = record_environment(cfg)
    log(f"config {cfg['_config_path']} (hash {cfg['_config_hash']}); "
        f"sklearn {env['scikit-learn']}, xgboost {env['xgboost']}")
    t0 = time.time()
    df = load_dataset(ensure_data(cfg))
    check_rows(df, cfg)
    log(f"datos: {len(df)} eventos")
    resolve_met_phi_parity(cfg, df)
    fc = FeatureCache(df)
    steps = STEPS if args.step == "all" else [args.step]

    for step in steps:
        log(f"=== {step} ===")
        if step == "eda":
            from higgsml.eda import run_eda
            run_eda(cfg, df)
        elif step == "tune":
            for m in cfg["models"]:
                for s in cfg["strategies"]:
                    tune(cfg, df, fc, m, s)
        elif step == "train":
            for m in cfg["models"]:
                for s in cfg["strategies"]:
                    train_and_predict(cfg, df, fc, "random", m, s, cfg["seeds"][m])
        elif step == "weights":
            if cfg.get("weights_ablation", {}).get("enabled"):
                from higgsml.extras import train_weighted
                train_weighted(cfg, df, fc)
        elif step == "significance":
            from higgsml.extras import run_significance_prior
            run_significance_prior(cfg, df)
        elif step == "categories":
            from higgsml.extras import run_per_category
            run_per_category(cfg, df)
        elif step == "learning":
            if cfg.get("learning_curves", {}).get("enabled"):
                from higgsml.learning import run_learning_curves
                run_learning_curves(cfg, df, fc)
        elif step == "official":
            oc = cfg.get("official", {})
            if oc.get("enabled"):
                for m in oc["models"]:
                    for s in oc["strategies"]:
                        tune(cfg, df, fc, m, s)   # no-op si ya existe
                        train_and_predict(cfg, df, fc, "official", m, s, oc["seeds"][m])
        elif step == "evaluate":
            from higgsml.evaluate import evaluate_protocol
            models, seeds = list(cfg["models"]), dict(cfg["seeds"])
            wa = cfg.get("weights_ablation", {})
            if wa.get("enabled"):
                models.append("xgb_w")
                seeds["xgb_w"] = wa["seeds"]
            evaluate_protocol(cfg, df, "random", models, cfg["strategies"], seeds)
            oc = cfg.get("official", {})
            if oc.get("enabled"):
                evaluate_protocol(cfg, df, "official", oc["models"], oc["strategies"], oc["seeds"])
        elif step == "interpret":
            from higgsml.interpret import run_interpretability
            run_interpretability(cfg, df, cfg["strategies"], cfg["seeds"]["xgb"])
        elif step == "symmetry":
            from higgsml.interpret import run_symmetry
            run_symmetry(cfg, df, cfg["strategies"])
        elif step == "gap":
            if cfg.get("gap", {}).get("enabled"):
                from higgsml.gap import run_gap
                run_gap(cfg, df, fc)
        elif step == "hypotheses":
            from higgsml.hypotheses import evaluate_hypotheses
            evaluate_hypotheses(cfg)
        elif step == "report":
            from higgsml.report import make_report
            make_report(cfg, df)
    log(f"terminado en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
