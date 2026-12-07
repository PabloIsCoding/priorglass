"""Export the same two-feature regression before and after fitting."""

from pathlib import Path

import numpy as np
import pymc as pm

from pymc_visualizer import export_html


def main():
    rng = np.random.default_rng(42)
    predictors = rng.normal(size=(30, 2))
    response = 0.5 + predictors @ [1.5, -0.75] + rng.normal(0, 0.4, size=30)
    output = Path("reports")
    output.mkdir(exist_ok=True)

    with pm.Model(coords={"row": range(30), "feature": ["length", "width"]}) as model:
        x = pm.Data("x", predictors, dims=("row", "feature"))
        alpha = pm.Normal("alpha", mu=0, sigma=2)
        beta = pm.Normal("beta", mu=0, sigma=1, dims="feature")
        sigma = pm.HalfNormal("sigma", sigma=1)
        mu = pm.Deterministic("mu", alpha + x @ beta, dims="row")
        pm.Normal("y", mu=mu, sigma=sigma, observed=response, dims="row")

        print(export_html(model, output / "regression_before_fitting.html"))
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

    idata.extend(prior)
    print(export_html(model, output / "regression_after_fitting.html", idata=idata, max_draws=200))


if __name__ == "__main__":
    main()
