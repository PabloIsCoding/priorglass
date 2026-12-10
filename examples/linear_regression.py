"""Export an unsampled regression to reports/gallery/features/linear_regression.html."""

import sys
from pathlib import Path

import pymc as pm

from pymc_visualizer import export_html


def build_model():
    with pm.Model(coords={"row": range(6)}) as model:
        x = pm.Data("x", [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dims="row")
        alpha = pm.Normal("alpha", mu=0, sigma=2)
        beta = pm.Normal("beta", mu=0, sigma=1)
        sigma = pm.HalfNormal("sigma", sigma=1)
        mu = pm.Deterministic("mu", alpha + beta * x, dims="row")
        pm.Normal("y", mu=mu, sigma=sigma, observed=[-2.9, -1.2, 0.5, 2.4, 3.5, 5.2], dims="row")
    return model


def write_report(path):
    return export_html(build_model(), path)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from examples.gallery.build import build_feature_examples

    build_feature_examples("linear_regression")
