"""Small reproductions of the model-building sections of the PyMC tutorials."""

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from arviz import from_dict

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


def forest_counts(*, marginalized=False):
    observed = np.array([[7, 2, 1], [2, 5, 3]])
    coords = {"forest": ("North", "South"), "species": ("pine", "oak", "ebony")}
    dims = ("forest", "species")
    with pm.Model(coords=coords) as model:
        frac = pm.Dirichlet("frac", a=np.ones(len(coords["species"])), dims="species")
        conc = pm.LogNormal("conc", mu=1, sigma=1)
        if marginalized:
            pm.DirichletMultinomial("counts", n=10, a=frac * conc, observed=observed, dims=dims)
        else:
            p = pm.Dirichlet("p", a=frac * conc, dims=dims)
            pm.Multinomial("counts", n=10, p=p, observed=observed, dims=dims)
    return model, observed


def forest_draws(model):
    p = np.array(
        [[[0.60, 0.30, 0.10], [0.15, 0.55, 0.30]], [[0.65, 0.20, 0.15], [0.30, 0.40, 0.30]]]
    )
    idata = from_dict(
        posterior={"p": p[None, ...]}, coords=model.coords, dims={"p": ["forest", "species"]}
    )
    idata.posterior = idata.posterior.sel(
        forest=["South", "North"], species=["ebony", "pine", "oak"]
    )
    idata.posterior = idata.posterior.transpose("chain", "draw", "species", "forest")
    return idata


def ordinal_trolley():
    response = np.array([1, 4, 7])
    row_count = len(response)
    coords = {
        "scenario": ("Baseline", "Action and intention", "Action and contact"),
        "cutpoint": range(1, 7),
        "cumulative boundary": range(8),
        "response": range(1, 8),
    }
    with pm.Model(coords=coords) as model:
        action = pm.Data("action", [0, 1, 1], dims="scenario")
        intention = pm.Data("intention", [0, 1, 0], dims="scenario")
        contact = pm.Data("contact", [0, 0, 1], dims="scenario")
        a = pm.Normal(
            "a",
            0,
            10,
            transform=pm.distributions.transforms.Ordered(),
            initval=np.linspace(-2, 2, 6),
            dims="cutpoint",
        )
        bA = pm.Normal("bA", 0, 10)
        bI = pm.Normal("bI", 0, 10)
        bC = pm.Normal("bC", 0, 10)
        phi = pm.Deterministic("phi", bA * action + bI * intention + bC * contact, dims="scenario")
        cumulative = pt.sigmoid(a[None, :] - phi[:, None])
        p_cum = pm.Deterministic(
            "p_cum",
            pt.concatenate([pt.zeros((row_count, 1)), cumulative, pt.ones((row_count, 1))], axis=1),
            dims=("scenario", "cumulative boundary"),
        )
        p = pm.Deterministic("p", p_cum[:, 1:] - p_cum[:, :-1], dims=("scenario", "response"))
        pm.Categorical("resp_obs", p=p, observed=response - 1, dims="scenario")
    return model, response - 1


def trolley_draws(model):
    inputs = ("a", "bA", "bI", "bC")
    outputs = ("phi", "p_cum", "p")
    points = [
        ([-2.0, -1.2, -0.4, 0.3, 1.1, 2.4], -0.75, 0.25, -1.25),
        ([-1.8, -0.8, 0.0, 0.6, 1.2, 2.7], -0.50, -0.25, -1.50),
    ]
    evaluate = pytensor.function(
        [model[name] for name in inputs], [model[name] for name in outputs]
    )
    values = [(*point, *evaluate(*point)) for point in points]
    samples = dict(zip(inputs + outputs, zip(*values, strict=True), strict=True))
    idata = from_dict(
        posterior={name: np.array(values)[None, ...] for name, values in samples.items()},
        coords=model.coords,
        dims={name: list(dims) for name, dims in model.named_vars_to_dims.items()},
    )
    idata.posterior = idata.posterior.sel(
        scenario=["Action and contact", "Baseline", "Action and intention"],
        response=[7, 2, 5, 1, 6, 3, 4],
    ).transpose("chain", "draw", "response", "scenario", "cumulative boundary", "cutpoint")
    return idata
