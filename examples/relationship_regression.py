"""Export linear and grouped logistic relationships with prior and posterior draws."""

import sys
from pathlib import Path

import numpy as np
import pymc as pm

from pymc_visualizer import export_html


def linear_model():
    rng = np.random.default_rng(42)
    x_values = np.linspace(-2, 2, 30)
    outcomes = 0.6 + 1.4 * x_values + rng.normal(0, 0.4, x_values.size)
    with pm.Model(coords={"row": range(x_values.size)}) as model:
        x = pm.Data("x", x_values, dims="row")
        alpha = pm.Normal("alpha", sigma=1.5)
        beta = pm.Normal("beta", sigma=1.5)
        sigma = pm.HalfNormal("sigma")
        pm.Deterministic("mu", alpha + beta * x, dims="row")
        # An inline likelihood parameter can be plotted independently.
        pm.Normal("y", mu=alpha + beta * x, sigma=sigma, observed=outcomes, dims="row")
        pm.Deterministic("x_squared", x**2, dims="row")
    return model


def grouped_model():
    rng = np.random.default_rng(64)
    x_values = np.tile(np.linspace(-2, 2, 24), 3)
    groups = np.repeat(np.arange(3), 24)
    log_odds = np.array([-1.5, 0, 1.5])[groups] + 1.2 * x_values
    outcomes = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    coords = {"group": ["North", "Central", "South"], "row": range(x_values.size)}
    with pm.Model(coords=coords) as model:
        x = pm.Data("x", x_values, dims="row")
        group_index = pm.Data("group_index", groups, dims="row")
        center = pm.Normal("center")
        spread = pm.HalfNormal("spread")
        offsets = pm.Normal("offsets", dims="group")
        intercept = pm.Deterministic("intercept", center + spread * offsets, dims="group")
        beta = pm.Normal("beta")
        eta = pm.Deterministic("log_odds", intercept[group_index] + beta * x, dims="row")
        probability = pm.Deterministic("probability", pm.math.sigmoid(eta), dims="row")
        pm.Bernoulli("observed", p=probability, observed=outcomes, dims="row")
    return model


def write_report(model, path):
    with model:
        prior = pm.sample_prior_predictive(draws=150, random_seed=42)
        idata = pm.sample(
            draws=150,
            tune=250,
            chains=2,
            cores=1,
            target_accept=0.9,
            random_seed=42,
            progressbar=False,
            compute_convergence_checks=False,
        )
        pm.sample_posterior_predictive(
            idata, extend_inferencedata=True, random_seed=42, progressbar=False
        )
    idata.update({name: prior[name] for name in ("prior", "prior_predictive")})
    return export_html(model, path, idata=idata, include_predictive=True, max_draws=200)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from examples.gallery.build import build_feature_examples

    build_feature_examples("linear_relationships", "grouped_relationships")
