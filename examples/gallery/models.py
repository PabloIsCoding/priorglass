"""Small reproductions of the model-building sections of the PyMC tutorials."""

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from arviz import from_dict
from pymc.ode import DifferentialEquation
from pytensor.graph import Apply, Op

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
        {"posterior": {"p": p[None, ...]}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"p": ["forest", "species"]},
    )
    idata["posterior"] = idata.posterior.dataset.sel(
        forest=["South", "North"], species=["ebony", "pine", "oak"]
    )
    idata["posterior"] = idata.posterior.dataset.transpose("chain", "draw", "species", "forest")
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
        {"posterior": {name: np.array(values)[None, ...] for name, values in samples.items()}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={name: list(dims) for name, dims in model.named_vars_to_dims.items()},
    )
    idata["posterior"] = idata.posterior.dataset.sel(
        scenario=["Action and contact", "Baseline", "Action and intention"],
        response=[7, 2, 5, 1, 6, 3, 4],
    ).transpose("chain", "draw", "response", "scenario", "cumulative boundary", "cutpoint")
    return idata


def measurement_error():
    observed = {
        "mar_obs": np.array([5.4, 8.0, 9.8]),
        "div_obs": np.array([7.5, 9.4, 11.6]),
    }
    with pm.Model(coords={"region": ["Coast", "Central", "Highlands"]}) as model:
        age = pm.Data("A", [27.0, 25.0, 22.0], dims="region")
        mar_sd = pm.Data("mar_sd", [0.2, 0.45, 0.6], dims="region")
        div_sd = pm.Data("div_sd", [0.3, 0.7, 0.9], dims="region")
        sigma = pm.HalfCauchy("sigma", 2.5)
        a = pm.Normal("a", 0, 10)
        bA = pm.Normal("bA", 0, 10)
        bR = pm.Normal("bR", 0, 10)
        mar_est = pm.Flat("mar_est", dims="region", initval=observed["mar_obs"])
        div_est = pm.Normal(
            "div_est",
            a + bA * age + bR * mar_est,
            sigma,
            dims="region",
            initval=observed["div_obs"],
        )
        pm.Normal("div_obs", div_est, div_sd, observed=observed["div_obs"], dims="region")
        pm.Normal("mar_obs", mar_est, mar_sd, observed=observed["mar_obs"], dims="region")
    return model, observed


def measurement_draws(model):
    idata = from_dict(
        {
            "posterior": {
                "mar_est": np.array([[[5.1, 7.2, 9.3], [5.3, 7.5, 9.5]]]),
                "div_est": np.array([[[7.7, 9.1, 11.3], [7.6, 9.2, 11.4]]]),
            }
        },
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"mar_est": ["region"], "div_est": ["region"]},
    )
    idata["posterior"] = idata.posterior.dataset.sel(region=["Highlands", "Coast", "Central"])
    return idata


def cafe_waiting_times():
    observed = np.array([4.3, 3.1, 4.7, 3.4, 8.2, 10.4, 8.7, 11.1])
    coords = {
        "café": ["Harbor", "Market"],
        "coefficient": ["Intercept", "Afternoon slope"],
        "visit": range(len(observed)),
    }
    with pm.Model(coords=coords) as model:
        cafe_idx = pm.Data("cafe_idx", [0] * 4 + [1] * 4, dims="visit")
        afternoon = pm.Data("afternoon", [0, 1] * 4, dims="visit")
        packed = pm.LKJCholeskyCov(
            "chol_cov", n=2, eta=2, sd_dist=pm.HalfCauchy.dist(beta=2), compute_corr=False
        )
        chol = pm.Deterministic("chol", pm.math.expand_packed_triangular(2, packed))
        sigma_cafe = pm.Deterministic(
            "sigma_cafe", pt.sqrt(pt.sum(chol**2, axis=1)), dims="coefficient"
        )
        pm.Deterministic(
            "Rho", pt.sum(chol[0] * chol[1], keepdims=True) / (sigma_cafe[0] * sigma_cafe[1])
        )
        ab = pm.Normal("ab", mu=0, sigma=10, dims="coefficient")
        ab_cafe = pm.MvNormal("ab_cafe", mu=ab, chol=chol, dims=("café", "coefficient"))
        mu = ab_cafe[:, 0][cafe_idx] + ab_cafe[:, 1][cafe_idx] * afternoon
        sigma = pm.HalfCauchy("sigma", beta=2)
        pm.Normal("wait", mu=mu, sigma=sigma, observed=observed, dims="visit")
    return model, observed


def cafe_draws(model):
    idata = from_dict(
        {"posterior": {"ab_cafe": np.array([[[[4.5, -1.25], [8.5, 2.25]]]])}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"ab_cafe": ["café", "coefficient"]},
    )
    idata["posterior"] = idata.posterior.dataset.transpose("chain", "draw", "coefficient", "café")
    return idata


def spatial_tool_counts():
    locations = np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 2.5]])
    squared_distances = np.square(locations[:, None] - locations[None, :]).sum(axis=-1)
    observed = np.array([14, 8, 21])
    coords = {
        "society": ["Harbor", "Reef", "Atoll"],
        "neighbor": ["Harbor", "Reef", "Atoll"],
        "record": ["Reef", "Harbor", "Atoll"],
    }
    with pm.Model(coords=coords) as model:
        distances = pm.Data("Dmatsq", squared_distances, dims=("society", "neighbor"))
        society = pm.Data("society_idx", [1, 0, 2], dims="record")
        logpop = pm.Data("logpop", [1.5, 2.25, 3.0], dims="record")
        etasq = pm.HalfCauchy("etasq", 1)
        rhosq = pm.HalfCauchy("rhosq", 1)
        cov = etasq * (pt.exp(-rhosq * distances) + 0.01 * pt.eye(len(locations)))
        g = pm.MvNormal("g", mu=np.zeros(len(locations)), cov=cov, dims="society")
        a = pm.Normal("a", 0, 10)
        bp = pm.Normal("bp", 0, 1)
        log_rate = pm.Deterministic("log_rate", a + g[society] + bp * logpop, dims="record")
        pm.Poisson("total_tools", pt.exp(log_rate), observed=observed, dims="record")
    return model, observed


def spatial_draws(model):
    return from_dict(
        {
            "posterior": {
                "g": np.array([[[0.6, -0.75, 0.25], [-0.4, 0.2, 0.9]]]),
                "a": np.array([[1.1, 0.7]]),
                "bp": np.array([[0.35, 0.65]]),
            }
        },
        coords={"society": ["Atoll", "Harbor", "Reef"]},
        dims={"g": ["society"]},
    )


def marginal_gp_regression():
    observed = np.array([1.3, -0.2, -0.8, 1.6])
    coords = {"point": ["A", "B", "C", "D"], "feature": ["Position"]}
    with pm.Model(coords=coords) as model:
        x = pm.Data("X", [[0.0], [0.6], [1.8], [4.1]], dims=("point", "feature"))
        ell = pm.Gamma("ell", alpha=2, beta=1)
        eta = pm.HalfCauchy("eta", beta=5)
        gp = pm.gp.Marginal(cov_func=eta**2 * pm.gp.cov.Matern52(1, ell))
        sigma = pm.HalfCauchy("sigma", beta=5)
        gp.marginal_likelihood("y", X=x, y=observed, sigma=sigma, dims="point")
    return model, observed


class NumPyLogLikelihood(Op):
    def make_node(self, observed, slope, intercept, sigma, predictor):
        inputs = list(map(pt.as_tensor_variable, (observed, slope, intercept, sigma, predictor)))
        return Apply(self, inputs, [inputs[0].type()])

    def perform(self, node, inputs, outputs):
        observed, slope, intercept, sigma, predictor = inputs
        residual = (observed - (slope * predictor + intercept)) / sigma
        logp = -0.5 * (residual**2 + np.log(2 * np.pi)) - np.log(sigma)
        outputs[0][0] = np.asarray(logp, dtype=node.outputs[0].dtype)


def black_box_likelihood():
    predictor = np.arange(10, dtype=float)
    sigma = 1.0
    slope, intercept = 0.4, 3.0
    rng = np.random.default_rng(716743)
    observed = slope * predictor + intercept + rng.normal(scale=sigma, size=predictor.size)
    with pm.Model() as model:
        m = pm.Uniform("m", -10, 10, initval=slope)
        c = pm.Uniform("c", -10, 10, initval=intercept)
        pm.CustomDist(
            "likelihood", m, c, sigma, predictor, observed=observed, logp=NumPyLogLikelihood()
        )
    return model, observed


def _lotka_volterra_rhs(y, time, rates):
    hare, lynx = y[0], y[1]
    interaction = hare * lynx
    return [rates[0] * hare - rates[1] * interaction, rates[3] * interaction - rates[2] * lynx]


_LOTKA_PARAMETERS = ("alpha", "beta", "gamma", "delta", "xto", "yto")
_LOTKA_CENTER = (0.55, 0.055, 0.72, 0.035, 20.0, 7.0)


def lotka_volterra():
    times = (0.0, 0.5, 1.25, 2.0)
    observed = np.array([[22.0, 6.0], [28.0, 5.0], [35.0, 7.0], [32.0, 11.0]])
    solver = DifferentialEquation(_lotka_volterra_rhs, times, n_states=2, n_theta=4, t0=times[0])
    with pm.Model(coords={"time": times, "species": ["Hare", "Lynx"]}) as model:
        widths = (0.1, 0.01, 0.1, 0.01, 1.0, 1.0)
        alpha, beta, gamma, delta, xto, yto = (
            pm.TruncatedNormal(name, mu=center, sigma=width, lower=0, initval=center)
            for name, center, width in zip(_LOTKA_PARAMETERS, _LOTKA_CENTER, widths, strict=True)
        )
        sigma = pm.HalfNormal("sigma", 10)
        states = solver(y0=[xto, yto], theta=[alpha, beta, gamma, delta])
        trajectory = pm.Deterministic("trajectory", states, dims=("time", "species"))
        pm.Normal("Y_obs", mu=trajectory, sigma=sigma, observed=observed, dims=("time", "species"))
    return model, observed


def lotka_volterra_draws(model):
    inputs = [model[name] for name in _LOTKA_PARAMETERS]
    parameters = np.asarray([_LOTKA_CENTER, (0.65, 0.05, 0.8, 0.04, 23.0, 5.0)])
    trajectories = np.stack(
        [model["trajectory"].eval(dict(zip(inputs, draw, strict=True))) for draw in parameters]
    )
    # Save the two axes in reverse order and deliberately shuffle the time and species labels.
    times = [2, 0, 3, 1]
    species = [1, 0]
    return from_dict(
        {
            "posterior": {
                name: parameters[None, :, index] for index, name in enumerate(_LOTKA_PARAMETERS)
            }
            | {"trajectory": trajectories[:, times][:, :, species].transpose(0, 2, 1)[None, ...]}
        },
        coords={
            "time": np.asarray(model.coords["time"])[times],
            "species": np.asarray(model.coords["species"])[species],
        },
        dims={"trajectory": ["species", "time"]},
    )
