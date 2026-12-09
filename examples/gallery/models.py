"""Small reproductions of the model-building sections of the PyMC tutorials."""

import numpy as np
import pymc as pm

DATA_SEED = 8927


def linear_regression(*, named_predictor=False):
    rng = np.random.default_rng(DATA_SEED)
    values = np.linspace(0, 1, 200)
    observations = 1 + 2 * values + rng.normal(scale=0.5, size=values.size)
    with pm.Model() as model:
        x = pm.Data("x", values) if named_predictor else values
        sigma = pm.HalfCauchy("sigma", beta=10)
        intercept = pm.Normal("Intercept", 0, sigma=20)
        slope = pm.Normal("slope", 0, sigma=20)
        pm.Normal("y", mu=intercept + slope * x, sigma=sigma, observed=observations)
    return model, observations


def radon():
    rng = np.random.default_rng(DATA_SEED)
    counties = ("Aitkin", "Anoka", "Becker", "Beltrami")
    homes = np.array([14, 24, 30, 28])
    county = np.repeat(np.arange(len(counties)), homes)
    floor = np.concatenate([np.repeat([0, 1], size // 2) for size in homes])
    # Generate log-radon on the scale used in the tutorial.
    county_intercepts = np.array([0.3, 0.8, 1.25, 1.7])
    log_radon = county_intercepts[county] - 0.6 * floor + rng.normal(0, 0.4, county.size)
    coords = {"county": counties, "obs_id": np.arange(county.size)}
    with pm.Model(coords=coords) as model:
        floor_idx = pm.Data("floor_idx", floor, dims="obs_id")
        county_idx = pm.Data("county_idx", county, dims="obs_id")
        mu_a = pm.Normal("mu_a", 0, sigma=10)
        sigma_a = pm.Exponential("sigma_a", 1)
        alpha = pm.Normal("alpha", mu=mu_a, sigma=sigma_a, dims="county")
        beta = pm.Normal("beta", 0, sigma=10)
        sd_y = pm.Exponential("sd_y", 1)
        pm.Normal(
            "y_like",
            mu=alpha[county_idx] + beta * floor_idx,
            sigma=sd_y,
            observed=log_radon,
            dims="obs_id",
        )
    return model, log_radon


def coal_disasters():
    # Jarrett's annual counts as listed in the PyMC v5.16.1 tutorial.
    # A dash denotes an unavailable year. The final observed year is 1961.
    counts = """
    4 5 4 0 1 4 3 4 0 6 3 3 4 0 2 6
    3 3 5 4 5 3 1 4 4 1 5 5 3 4 2 5
    2 2 3 4 2 1 3 - 2 1 1 1 1 3 0 0
    1 0 1 1 0 0 3 1 0 3 2 2 0 1 1 1
    0 1 0 1 0 0 0 2 1 0 0 0 1 1 0 2
    3 3 1 - 2 1 1 1 1 2 4 2 0 0 1 4
    0 0 0 1 0 0 0 0 0 1 0 0 1 0 1
    """
    entries = counts.split()
    years = np.arange(1851, 1851 + len(entries))
    observed = np.ma.array(
        [0 if count == "-" else int(count) for count in entries],
        mask=[count == "-" for count in entries],
    )
    with pm.Model() as model:
        switchpoint = pm.DiscreteUniform("switchpoint", lower=years.min(), upper=years.max())
        early_rate = pm.Exponential("early_rate", 1.0)
        late_rate = pm.Exponential("late_rate", 1.0)
        rate = pm.math.switch(switchpoint >= years, early_rate, late_rate)
        pm.Poisson("disasters", rate, observed=observed)
    return model, observed.compressed()


def stochastic_volatility():
    rng = np.random.default_rng(DATA_SEED)
    dates = np.datetime_as_string(np.arange("2008-05-05", "2008-06-02", dtype="datetime64[D]"))
    log_volatility = rng.normal(0, 0.08, size=dates.size).cumsum()
    observed = 0.01 * rng.standard_t(8, size=dates.size) * np.exp(log_volatility)
    with pm.Model(coords={"time": dates.tolist()}) as model:
        step_size = pm.Exponential("step_size", 10)
        volatility = pm.GaussianRandomWalk(
            "volatility", sigma=step_size, dims="time", init_dist=pm.Normal.dist(0, 100)
        )
        nu = pm.Exponential("nu", 0.1)
        pm.StudentT("returns", nu=nu, lam=np.exp(-2 * volatility), observed=observed, dims="time")
        pm.Deterministic("exp_volatility", pm.math.exp(volatility), dims="time")
    return model, observed


def zero_inflated_poisson():
    observed = np.array([0, 0, 1, 2, 2, 3, 4, 0])
    with pm.Model() as model:
        ap = pm.Normal("ap", 0, 1)
        al = pm.Normal("al", 0, 10)
        pm.ZeroInflatedPoisson(
            "y_obs", psi=1 - pm.math.sigmoid(ap), mu=pm.math.exp(al), observed=observed
        )
    return model, observed


def censored_normal():
    observed = np.array([-1, -1, 0.3, 1])
    lower, upper = -1, 1
    scale = (upper - lower) / 2
    with pm.Model() as model:
        mu = pm.Normal("mu", 0, scale)
        sigma = pm.HalfNormal("sigma", scale)
        pm.Censored("obs", pm.Normal.dist(mu, sigma), lower=lower, upper=upper, observed=observed)
    return model, observed
