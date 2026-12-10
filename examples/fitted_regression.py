"""Export before- and after-fitting views of a two-feature regression in one report."""

import sys
from pathlib import Path

import numpy as np
import pymc as pm

from pymc_visualizer import export_html


def write_report(path):
    rng = np.random.default_rng(42)
    predictors = rng.normal(size=(30, 2))
    response = 0.5 + predictors @ [1.5, -0.75] + rng.normal(0, 0.4, size=30)

    with pm.Model(coords={"row": range(30), "feature": ["length", "width"]}) as model:
        x = pm.Data("x", predictors, dims=("row", "feature"))
        alpha = pm.Normal("alpha", mu=0, sigma=2)
        beta = pm.Normal("beta", mu=0, sigma=1, dims="feature")
        sigma = pm.HalfNormal("sigma", sigma=1)
        mu = pm.Deterministic("mu", alpha + x @ beta, dims="row")
        pm.Normal("y", mu=mu, sigma=sigma, observed=response, dims="row")

        prior = pm.sample_prior_predictive(draws=150, random_seed=42)
        idata = pm.sample(
            draws=150,
            tune=150,
            chains=2,
            cores=1,
            random_seed=42,
            progressbar=False,
            compute_convergence_checks=False,
        )

    idata.update({name: prior[name] for name in ("prior", "prior_predictive")})
    return export_html(model, path, idata=idata, max_draws=200)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from examples.gallery.build import build_feature_examples

    build_feature_examples("fitted_regression")
