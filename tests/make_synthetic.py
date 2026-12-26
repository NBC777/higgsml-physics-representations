"""Compatibilidad: el generador sintético vive en higgsml/synthetic.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from higgsml.synthetic import make, met_phi_centrality  # noqa: E402,F401

__all__ = ["make", "met_phi_centrality"]

if __name__ == "__main__":
    import runpy
    runpy.run_module("higgsml.synthetic", run_name="__main__")
