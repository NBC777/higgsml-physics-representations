"""Carga de configuración y registro del entorno de ejecución."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(path)
    cfg["_config_hash"] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    out = Path(cfg["output_dir"])
    for sub in ["eda", "tuning", "preds", "models", "metrics", "interpret", "figures", "tables", "logs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    return cfg


def out_path(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["output_dir"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def record_environment(cfg: dict) -> dict:
    """Guarda versiones de paquetes y plataforma junto con los resultados."""
    import matplotlib
    import numpy
    import pandas
    import scipy
    import sklearn
    import xgboost

    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "matplotlib": matplotlib.__version__,
        "config_path": cfg["_config_path"],
        "config_hash": cfg["_config_hash"],
    }
    with open(out_path(cfg, "logs", "environment.json"), "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=2)
    return env
