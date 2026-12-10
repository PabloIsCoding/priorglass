import json
import re

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.scalar as ps
import pytensor.tensor as pt
import pytest
import xarray as xr
from pymc.ode import DifferentialEquation
from scipy.stats import norm, truncnorm

from priorglass import export_html
from priorglass._expressions import array_constant, inspect_expression


def payload(report):
    match = re.search(
        r'<script id="model-data" type="application/json">(.*?)</script>', report, re.S
    )
    return json.loads(match[1])


def test_graph_previews_round_numeric_literals_only(rounding_model, tmp_path):
    report = payload(export_html(rounding_model, tmp_path / "rounding.html").read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    assert nodes["tilt"]["card"]["lines"][0] == "Normal(2.718, 0.3)"
    adjusted = nodes["adjusted"]["card"]["lines"][0]
    assert "-0.1235" in adjusted
    assert re.search(r"6\.789e-0?11", adjusted, re.I)
    assert re.search(r"8\.765e\+?42", adjusted, re.I)
    assert "0.125" in adjusted
    assert nodes["tagged"]["card"]["lines"][0] == "channel_1.234567890123 + 9007199254740993"


def test_rounding_respects_unpublished_array_constants(rounding_model, tmp_path):
    report = payload(export_html(rounding_model, tmp_path / "hidden.html", publish={}).read_text())
    node = next(node for node in report["nodes"] if node["name"] == "adjusted")
    assert "fixed array (shape 2 × 2)" in node["card"]["lines"][0]
    for digits in ("0.12345678901234", "0.1235", "6.789", "8.765"):
        assert digits not in json.dumps(node)


def test_rounding_preserves_model_plot_calculations(rounding_model, tmp_path):
    report = payload(export_html(rounding_model, tmp_path / "precision.html").read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    mean, sigma = 2.718281828459045, 0.1 + 0.2
    chart = nodes["tilt"]["chart"]
    np.testing.assert_allclose(chart["y"], norm.pdf(chart["x"], mean, sigma), rtol=1e-12)

    relationships = report["relationships"]
    (target,) = relationships["targets"][nodes["scaled"]["id"]]
    plot = relationships["plots"][target["plot"]]
    grid = np.asarray(plot["axes"][0]["values"])
    np.testing.assert_array_equal(plot["sources"]["model"]["values"][0][0], grid * mean)


@pytest.fixture(scope="module")
def forecast_nodes(forecast_model, tmp_path_factory):
    path = tmp_path_factory.mktemp("forecast") / "model.html"
    report = payload(export_html(forecast_model, path).read_text())
    return {node["name"]: node for node in report["nodes"]}


@pytest.mark.parametrize("kind", ["fixed", "conditional"])
def test_inverse_cdf_uniform_bounds(forecast_nodes, kind):
    node = forecast_nodes[f"{kind}_probability"]
    parameters = node["distribution"]["parameters"]
    assert [p["name"] for p in parameters] == ["lower", "upper"]
    for parameter in parameters:
        assert "erfc(" in (parameter["expression"] or ""), parameter
        assert ("[mode]" in parameter["expression"]) == (kind == "conditional")
    assert parameters[0]["expression"] != parameters[1]["expression"]
    assert bool(node["chart"]) == (kind == "fixed")


@pytest.mark.parametrize(
    ("name", "terms"),
    [
        ("fixed_level", ("erfinv(", "fixed_probability")),
        ("conditional_level", ("erfinv(", "conditional_probability", "[mode]")),
        ("change", ("expm1(start)",)),
        ("path", ("cumsum(", "log1p(", "flow")),
        ("net", ("concatenate(", "flow", "start", " if ", " else ", "0.3")),
    ],
)
def test_forecast_deterministic_equations(forecast_nodes, name, terms):
    node = forecast_nodes[name]
    assert node.get("formula_tree"), node.get("formula_note")
    for term in terms:
        assert term in node["formula"]


def test_cumulative_axis_and_mode_are_distinguishable(tmp_path):
    with pm.Model() as model:
        grid = pm.Normal("grid", shape=(2, 3))
        pm.Deterministic("across", pt.cumsum(grid, axis=1))
        pm.Deterministic("down", pt.cumsum(grid, axis=0))
        pm.Deterministic("product", pt.cumprod(grid, axis=1))
        pm.Deterministic("flattened", pt.cumsum(grid))
    nodes = {
        n["name"]: n
        for n in payload(export_html(model, tmp_path / "axis.html").read_text())["nodes"]
    }
    assert nodes["across"]["formula"] == "cumsum(grid, axis=1)"
    assert nodes["down"]["formula"] == "cumsum(grid, axis=0)"
    assert nodes["product"]["formula"] == "cumprod(grid, axis=1)"
    assert nodes["flattened"]["formula"] == "cumsum(grid, axis=None)"


def test_large_shared_expression_keeps_size_diagnostic(tmp_path):
    with pm.Model() as model:
        term = pm.Normal("start")
        for _ in range(24):
            term = term + term
        pm.Deterministic("expanded", term)
    report = payload(export_html(model, tmp_path / "large.html").read_text())
    node = next(node for node in report["nodes"] if node["name"] == "expanded")
    assert node["formula"] is None
    assert node["formula_note"] == "Expression is too large"


def test_conditional_transform_honors_selective_export(forecast_model, tmp_path):
    prior = az.from_dict({"prior": {"conditional_level": np.array([[0.7, 0.3]])}})
    path = export_html(forecast_model, tmp_path / "select.html", idata=prior, publish={})
    report = payload(path.read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    parameters = nodes["conditional_probability"]["distribution"]["parameters"]
    for parameter in parameters:
        assert "erfc(" in (parameter["expression"] or "")
        assert "[mode]" in parameter["expression"]
    assert "erfinv(" in (nodes["conditional_level"]["formula"] or "")
    assert "0.31234" not in json.dumps(report)
    assert "0.67891" not in json.dumps(report)
    assert not report.get("draws")


def test_observed_custom_dist_preserves_user_supplied_family_name(tmp_path):
    with pm.Model() as model:
        center = pm.Normal("center")
        pm.CustomDist(
            "measurement",
            center,
            class_name="SensorNoise",
            logp=lambda value, mu: pm.logp(pm.Normal.dist(mu, 1), value),
            observed=[0.1, 0.4],
        )
    report = payload(export_html(model, tmp_path / "custom.html").read_text())
    node = next(node for node in report["nodes"] if node["name"] == "measurement")
    distribution = node["distribution"]
    assert distribution["family"] == "CustomDist"
    assert distribution["display_name"] == "SensorNoise"


@pytest.mark.parametrize("class_name", ["Normal", "Categorical"])
@pytest.mark.parametrize("symbolic", [False, True], ids=["logp", "symbolic"])
def test_observed_custom_dist_name_does_not_enable_builtin_inspectors(
    tmp_path, class_name, symbolic
):
    kwargs = (
        {"dist": lambda mu, size: pm.Cauchy.dist(mu, 1, size=size)}
        if symbolic
        else {"logp": lambda value, mu: pm.logp(pm.Cauchy.dist(mu, 1), value)}
    )
    with pm.Model(coords={"row": ["A", "B"]}) as model:
        location = pm.Normal("location", dims="row")
        pm.CustomDist(
            "reading",
            location,
            class_name=class_name,
            observed=[0.1, 0.4],
            dims="row",
            **kwargs,
        )
    path = export_html(model, tmp_path / "custom.html", include_observed_points=True)
    node = next(node for node in payload(path.read_text())["nodes"] if node["name"] == "reading")
    assert "categories" not in node
    assert "measurements" not in node
    distribution = node["distribution"]
    assert distribution["family"] == "CustomDist"
    assert distribution["display_name"] == class_name


@pytest.mark.parametrize(
    ("species_labels", "saved_times", "show_paths"),
    [
        (["Hare", "Lynx"], [0.75, 0.0, 0.25], True),
        (["Hare", "Hare"], [0.75, 0.0, 0.25], False),
        (["Hare", "Lynx"], [1.0, 0.0, 0.25], False),
    ],
    ids=["aligned", "ambiguous-species", "unmatched-time"],
)
def test_ode_paths_with_species_labels_supplied_only_by_caller(
    tmp_path, species_labels, saved_times, show_paths
):
    times = [0.0, 0.25, 0.75]
    solver = DifferentialEquation(lambda y, t, p: p[0] * y, times, n_states=2, n_theta=1)
    with pm.Model(coords={"time": times}) as model:
        model.add_coord("species", length=2)
        rate = pm.Normal("rate")
        pm.Deterministic("trajectory", solver([1.0, 2.0], [rate]), dims=("time", "species"))
    draws = az.from_dict(
        {"posterior": {"trajectory": np.array([[[[33, 11, 22], [8, 2, 4]]]])}},
        coords={"species": species_labels, "time": saved_times},
        dims={"trajectory": ["species", "time"]},
    )
    report = payload(export_html(model, tmp_path / "paths.html", idata=draws).read_text())
    node = next(node for node in report["nodes"] if node["name"] == "trajectory")
    group = report["draws"][node["id"]]["posterior"]
    assert group["axes"][1]["labels"] == species_labels
    if not show_paths:
        assert "time" not in group
        return
    time = group["time"]["choices"][group["time"]["default"]]
    assert time["x"] == times
    for species, expected in enumerate(([11, 22, 33], [2, 4, 8])):
        assert [group["values"][row * 2 + species][0] for row in time["rows"]] == expected


@pytest.mark.parametrize("named_predictor", [False, True])
def test_marginal_matern_covariance_before_sampling(tmp_path, named_predictor):
    observed = [1.0, -0.5, 2.0]
    with pm.Model() as model:
        x = np.array([[0.0], [1.0], [3.0]])
        if named_predictor:
            x = pm.Data("predictor", x)
        length = pm.Gamma("length", 2, 1)
        amplitude = pm.HalfCauchy("amplitude", 5)
        noise = pm.HalfCauchy("noise", 5)
        gp = pm.gp.Marginal(cov_func=amplitude**2 * pm.gp.cov.Matern52(1, length))
        gp.marginal_likelihood("y", X=x, y=observed, sigma=noise, jitter=0.002)
        other = pm.gp.Marginal(cov_func=amplitude**2 * pm.gp.cov.ExpQuad(1, length))
        other.marginal_likelihood("other", X=x, y=observed, sigma=noise)
    report = payload(export_html(model, tmp_path / "gp.html").read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    y = nodes["y"]
    distribution = y["distribution"]
    assert distribution["family"] == "MvNormal"
    assert "integrates out the training function" in distribution["explanation"]
    predictor = "predictor" if named_predictor else "array([[0.0], [1.0], [3.0]])"
    expressions = [parameter["expression"] for parameter in distribution["parameters"]]
    assert expressions == [
        "0",
        f"amplitude ** 2 * Matern52({predictor}, length) + "
        f"(noise ** 2 + 0.002) * eye(rows({predictor}))",
    ]
    assert "explanation" not in nodes["other"]["distribution"]
    assert y["summary"]["stats"]["count"] == len(observed)
    node_names = {node["id"]: node["name"] for node in nodes.values()}
    parents = {node_names[edge["source"]] for edge in report["edges"] if edge["target"] == y["id"]}
    assert parents == {"length", "amplitude", "noise"} | (
        {"predictor"} if named_predictor else set()
    )


def test_marginal_matern_preserves_active_predictor_columns(tmp_path):
    with pm.Model() as model:
        # All rows coincide on the active feature, despite large changes in the other one.
        x = pm.Data("X", [[0.0, 1.0], [0.0, 100.0], [0.0, -7.0]])
        length = pm.Gamma("length", 2, 1)
        amplitude = pm.HalfCauchy("amplitude", 5)
        noise = pm.HalfCauchy("noise", 5)
        kernel = pm.gp.cov.Matern52(2, length, active_dims=[0])
        gp = pm.gp.Marginal(cov_func=amplitude**2 * kernel)
        gp.marginal_likelihood("y", X=x, y=np.array([0.5, 0.4, 0.9]), sigma=noise)
    report = payload(export_html(model, tmp_path / "active_feature.html").read_text())
    outcome = next(node for node in report["nodes"] if node["name"] == "y")
    cov = next(p for p in outcome["distribution"]["parameters"] if p["name"] == "cov")
    assert cov["expression"] == (
        "amplitude ** 2 * Matern52(X[:, :1], length) + (noise ** 2 + 1e-06) * eye(rows(X))"
    )


def test_lkj_half_cauchy_scale_exports_before_sampling(tmp_path):
    # Exercise via the public API on both the minimum and locked PyMC versions.
    with pm.Model() as model:
        pm.LKJCholeskyCov(
            "packed", n=2, eta=3, sd_dist=pm.HalfCauchy.dist(beta=4), compute_corr=False
        )
    report = payload(export_html(model, tmp_path / "lkj.html").read_text())
    (node,) = report["nodes"]
    distribution = node["distribution"]
    assert distribution["family"] == "LKJCholeskyCov"
    parameters = {p["name"]: p for p in distribution["parameters"]}
    assert parameters["n"]["expression"] == "2"
    assert parameters["eta"]["expression"] == "3"
    scale = parameters["sd_dist"]["distribution"]
    assert scale["family"] == "HalfCauchy"
    beta = next(p for p in scale["parameters"] if p["name"] == "beta")
    assert float(beta["expression"]) == 4


def test_measurement_rows_accept_positional_standard_error_data(tmp_path):
    with pm.Model(coords={"region": ["West", "East"], "other": ["East", "West"]}) as model:
        latent = pm.Flat("latent", dims="region")
        errors = pm.Data("errors", [0.25, 0.75])
        other_errors = pm.Data("other_errors", [0.75, 0.25], dims="other")
        pm.Normal("reading", latent, errors, observed=[6, 9], dims="region")
        pm.Normal("other_reading", latent, other_errors, observed=[6, 9], dims="region")
    report = payload(
        export_html(model, tmp_path / "rows.html", include_observed_points=True).read_text()
    )
    nodes = {node["name"]: node for node in report["nodes"]}
    rows = nodes["reading"]["measurements"]
    assert rows["axis"]["labels"] == ["West", "East"]
    assert rows["observed"] == [6, 9]
    assert rows["standard_errors"] == [0.25, 0.75]
    assert "measurements" not in nodes["other_reading"]


def test_measurement_rows_align_latent_draws_and_respect_export_limits(tmp_path):
    sites = ["First", "Second", "Third"]
    with pm.Model(coords={"site": sites, "other": sites}) as model:
        latent = pm.Flat("latent", dims="site")
        errors = pm.Data("errors", [0.1, 0.4, 0.8], dims="site")
        pm.Normal("reading", latent, errors, observed=[1.0, 3.2, 5.3], dims="site")
        pm.Normal("other_reading", latent, errors, observed=[1.0, 3.2, 5.3], dims="other")
        pm.Normal("fixed_error_reading", latent, [0.1, 0.4, 0.8], observed=[1, 3, 5], dims="site")
    idata = az.from_dict(
        {"posterior": {"latent": np.array([[[4.8, 1.1, 2.7]]])}},
        coords={"site": ["Third", "First", "Second"]},
        dims={"latent": ["site"]},
    )
    path = tmp_path / "measurements.html"

    def export(**options):
        report = payload(export_html(model, path, idata=idata, **options).read_text())
        return report, {node["name"]: node for node in report["nodes"]}

    report, nodes = export(include_observed_points=True)
    reading = nodes["reading"]
    measured = reading["measurements"]
    assert measured["axis"]["labels"] == sites
    assert measured["observed"] == [1, 3.2, 5.3]
    assert measured["standard_errors"] == [0.1, 0.4, 0.8]
    row = measured["sources"]["posterior"][1]
    assert report["draws"][measured["latent"]]["posterior"]["values"][row] == [2.7]
    assert reading["has_posterior"]
    assert "measurements" not in nodes["other_reading"]
    assert nodes["fixed_error_reading"]["measurements"]["standard_errors"] == [0.1, 0.4, 0.8]

    for options in ({}, {"include_observed_points": True, "max_values": 0}):
        _, nodes = export(**options)
        assert "measurements" not in nodes["reading"]
    _, nodes = export(include_observed_points=True, max_draws=0)
    assert nodes["reading"]["measurements"]["sources"] == {}
    assert nodes["reading"]["measurements"]["observed"] == [1, 3.2, 5.3]

    idata["posterior"] = idata.posterior.dataset.assign_coords(site=["Third", "First", "First"])
    _, nodes = export(include_observed_points=True)
    assert nodes["reading"]["measurements"]["sources"] == {}
    assert "has_posterior" not in nodes["reading"]


@pytest.mark.parametrize("saved_labels", [["second", "first"], ["second", "second"]])
def test_categorical_likelihood_only_uses_unambiguous_named_probabilities(tmp_path, saved_labels):
    with pm.Model(coords={"category": ["first", "second"]}) as model:
        p = pm.Dirichlet("p", a=[1, 1], dims="category")
        pm.Categorical("outcomes", p=p, observed=[0, 1, 1])
        pm.Multinomial("counts", n=4, p=p, observed=[1, 3], dims="category")
    idata = az.from_dict(
        {"posterior": {"p": np.array([[[0.7, 0.3]]])}},
        coords={"category": saved_labels},
        dims={"p": ["category"]},
    )
    path = tmp_path / "categories.html"
    report = payload(export_html(model, path, idata=idata, max_values=0).read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    assert nodes["outcomes"]["summary"] is nodes["counts"]["summary"] is None
    category_source = nodes["outcomes"]["categories"]
    assert category_source["axes"] == [{"name": "category", "labels": ["first", "second"]}]
    if saved_labels[0] != saved_labels[1]:
        assert category_source["sources"] == {"posterior": [[1, 0]]}
        assert nodes["outcomes"]["has_posterior"]
    else:
        assert category_source["sources"] == {}
        assert "has_posterior" not in nodes["outcomes"]

    limited = payload(export_html(model, path, idata=idata, max_draws=0).read_text())
    nodes = {node["name"]: node for node in limited["nodes"]}
    assert "draws" not in limited
    assert nodes["outcomes"]["categories"]["sources"] == {}
    assert nodes["counts"]["summary"]["category_totals"]["counts"] == [1, 3]


@pytest.mark.parametrize(
    ("posterior", "has_draws"),
    [
        pytest.param([[np.nan, np.nan]], False, id="missing"),
        pytest.param([[np.nan, 0.6], [0.4, np.nan]], True, id="incomplete-vectors"),
        pytest.param([[0.4, 0.4], [-0.2, 1.2]], True, id="invalid-probabilities"),
    ],
)
def test_unusable_categorical_posterior_leaves_valid_prior_available(
    tmp_path, posterior, has_draws
):
    with pm.Model(coords={"category": ["first", "second"]}) as model:
        p = pm.Dirichlet("p", a=[1, 1], dims="category")
        pm.Categorical("outcomes", p=p, observed=[0, 1, 1])
    idata = az.from_dict(
        {"prior": {"p": np.array([[[0.4, 0.6]]])}, "posterior": {"p": np.array([posterior])}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"p": ["category"]},
    )
    report = payload(export_html(model, tmp_path / "categories.html", idata=idata).read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    assert nodes["p"].get("has_posterior", False) == has_draws
    outcome = nodes["outcomes"]
    assert "has_posterior" not in outcome
    assert set(outcome["categories"]["sources"]) == {"prior"}


@pytest.mark.parametrize("observation_dim", [None, "other"])
def test_categorical_draws_use_probability_rows_only_with_compatible_observations(
    tmp_path, observation_dim
):
    coords = {"site": ["South", "North"], "species": ["oak", "pine"]}
    with pm.Model(coords={**coords, "other": ["one", "two"]}) as model:
        p = pm.Dirichlet("p", a=[1, 1], dims=("site", "species"))
        pm.Categorical("outcomes", p=p, observed=[0, 1], dims=observation_dim)
    idata = az.from_dict(
        {"posterior": {"p": np.array([[[[0.25, 0.75], [0.6, 0.4]]]])}},
        coords=coords,
        dims={"p": ["site", "species"]},
    )
    idata["posterior"] = idata.posterior.dataset.isel(site=[1, 0], species=[1, 0])
    report = payload(export_html(model, tmp_path / "sites.html", idata=idata).read_text())
    outcome = next(node for node in report["nodes"] if node["name"] == "outcomes")
    if observation_dim is not None:
        assert "categories" not in outcome
        return
    assert "categories" in outcome
    table = outcome["categories"]
    assert [axis["labels"] for axis in table["axes"]] == [coords["site"], coords["species"]]
    rows, categories = table["sources"]["posterior"]
    series = report["draws"][table["variable"]]["posterior"]["values"]
    displayed = np.asarray(series).reshape(2, 2)[np.ix_(rows, categories)]
    np.testing.assert_allclose(displayed, [[0.25, 0.75], [0.6, 0.4]])


@pytest.mark.parametrize("batched", [False, True])
def test_zero_inflated_poisson_displays_component_weights_before_fitting(tmp_path, batched):
    with pm.Model() as model:
        ap = pm.Normal("ap", shape=4 if batched else None)
        al = pm.Normal("al")
        pm.ZeroInflatedPoisson(
            "counts", psi=1 - pm.math.sigmoid(ap), mu=pt.exp(al), observed=[0, 0, 1, 3]
        )
        pm.Mixture("other", w=[0.25, 0.75], comp_dists=[pm.DiracDelta.dist(1), pm.Poisson.dist(2)])
    report = payload(export_html(model, tmp_path / "counts.html").read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    counts = nodes["counts"]
    assert counts["summary"]["stats"]["count"] == 4
    assert {edge["source"] for edge in report["edges"] if edge["target"] == counts["id"]} == {
        nodes["al"]["id"],
        nodes["ap"]["id"],
    }
    distribution = counts["distribution"]
    assert distribution["family"] == "ZeroInflatedPoisson"
    structural_zero, weight, rate = distribution["parameters"]
    probability = {"op": "sigmoid", "args": [{"op": "ref", "id": nodes["ap"]["id"]}]}
    assert structural_zero["tree"] == probability
    assert weight["tree"] == {"op": "sub", "args": [{"op": "literal", "text": "1"}, probability]}
    assert rate["tree"] == {"op": "exp", "args": [{"op": "ref", "id": nodes["al"]["id"]}]}
    assert "Mixture" in nodes["other"]["distribution"]["family"]


def test_zero_inflated_poisson_model_mass_and_observed_zeros(tmp_path):
    with pm.Model() as model:
        pm.ZeroInflatedPoisson("counts", psi=0.75, mu=2, observed=[0, 0, 1])
    report = payload(export_html(model, tmp_path / "counts.html").read_text())
    (counts,) = report["nodes"]
    mass = counts["chart"]
    assert mass["kind"] == "mass"
    assert mass["y"][mass["x"].index(0)] == pytest.approx(0.25 + 0.75 * np.exp(-2))
    histogram = counts["summary"]["histogram"]
    assert histogram["y"][histogram["x"].index(0)] == 2


def test_censored_normal_describes_bounds_and_counts_recorded_values(tmp_path):
    with pm.Model() as model:
        mu = pm.Normal("mu")
        sigma = pm.HalfNormal("sigma")
        pm.Censored("obs", pm.Normal.dist(mu, sigma), lower=-1, upper=1, observed=[-1, -1, 0.3, 1])
        limits = pm.Data("limits", [0.0, 1.0, 2.0])
        pm.Censored("one_sided", pm.Normal.dist(), upper=limits, observed=[-1, 1, 2])
        pm.Censored("fixed", pm.Normal.dist(), lower=-1, upper=1, observed=[-1, 0, 1])
    report = payload(export_html(model, tmp_path / "censored.html").read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    obs = nodes["obs"]
    assert {edge["source"] for edge in report["edges"] if edge["target"] == obs["id"]} == {
        nodes["mu"]["id"],
        nodes["sigma"]["id"],
    }
    assert obs["summary"]["stats"]["count"] == 4
    assert obs["summary"]["censoring"] == {"lower": 2, "upper": 1}
    distribution = obs["distribution"]
    assert distribution["family"] == "Censored"
    base, lower, upper = distribution["parameters"]
    assert base["expression"] == "Normal(mu=mu, sigma=sigma)"
    assert (lower["name"], lower["expression"]) == ("Lower bound", "-1")
    assert (upper["name"], upper["expression"]) == ("Upper bound", "1")
    assert nodes["one_sided"]["summary"]["censoring"] == {"upper": 2}
    assert nodes["one_sided"]["distribution"]["parameters"][-1]["expression"] == "limits"
    assert nodes["fixed"]["chart"] is None

    hidden = payload(export_html(model, tmp_path / "hidden.html", max_values=0).read_text())
    hidden_obs = next(node for node in hidden["nodes"] if node["name"] == "obs")
    assert hidden_obs["summary"] is None
    assert hidden_obs["distribution"] == distribution


def test_random_walk_distributions_before_sampling(tmp_path):
    with pm.Model(coords={"time": range(6)}) as model:
        step_size = pm.Exponential("step_size", 10)
        pm.GaussianRandomWalk(
            "volatility", sigma=step_size, dims="time", init_dist=pm.Normal.dist(1, 100)
        )
        pm.MvGaussianRandomWalk(
            "bivariate",
            mu=[0.5, 1.5],
            cov=np.eye(2),
            init_dist=pm.MvNormal.dist(mu=[1.0, -2.0], cov=np.diag([2.0, 3.0])),
            shape=(7, 2),
        )
        pm.RandomWalk(
            "exponential",
            init_dist=pm.Normal.dist(0, 1),
            innovation_dist=pm.Exponential.dist(lam=4.0),
            steps=6,
        )
        pm.RandomWalk(
            "laplace",
            init_dist=pm.Normal.dist(0, 1),
            innovation_dist=pm.Laplace.dist(0, 2),
            steps=6,
        )

    report = export_html(model, tmp_path / "model.html")
    description = payload(report.read_text(encoding="utf-8"))
    nodes = {node["name"]: node for node in description["nodes"]}
    walk = nodes["volatility"]
    assert walk["distribution"]["family"] == "RandomWalk"
    initial, increment, length = walk["distribution"]["parameters"]
    assert initial["expression"] == "Normal(mu=1, sigma=100)"
    assert increment["expression"] == "Normal(mu=0.0, sigma=step_size)"
    assert increment["distribution"]["parameters"][1]["tree"] == {
        "op": "ref",
        "id": nodes["step_size"]["id"],
    }
    assert length["expression"] == "6"
    assert walk["chart"] is None
    assert "draws" not in description
    initial, increment, length = nodes["bivariate"]["distribution"]["parameters"]
    assert initial["expression"] == (
        "MvNormal(mu=array([1.0, -2.0]), cov=array([[2.0, 0.0], [0.0, 3.0]]))"
    )
    assert increment["expression"] == (
        "MvNormal(mu=array([0.5, 1.5]), cov=array([[1.0, 0.0], [0.0, 1.0]]))"
    )
    assert all("note" not in parameter for parameter in (initial, increment, length))
    assert length["expression"] == "7"
    exponential = nodes["exponential"]["distribution"]["parameters"][1]
    assert exponential["expression"] == "Exponential(scale=1 / 4.0)"
    assert "note" not in exponential
    laplace = nodes["laplace"]["distribution"]["parameters"][1]
    assert laplace["expression"] == "Laplace(Operator parameter 1=0, Operator parameter 2=2)"


@pytest.mark.parametrize(
    ("family", "value", "signature", "dist", "builtin_names"),
    [
        (
            "Exponential",
            4.0,
            "()->()",
            lambda rate, size: pm.Exponential.dist(lam=rate, size=size),
            ["scale"],
        ),
        (
            "MvNormal",
            [1.0, -2.0],
            "(n)->(n)",
            lambda mean, size: pm.MvNormal.dist(mu=mean, cov=np.eye(2), size=size),
            ["mu", "cov"],
        ),
    ],
    ids=["rate-versus-scale", "fixed-covariance"],
)
def test_random_walk_custom_component_named_like_builtin(
    tmp_path, family, value, signature, dist, builtin_names
):
    with pm.Model() as model:
        argument = pm.Data("argument", value)
        custom = pm.CustomDist.dist(argument, class_name=family, signature=signature, dist=dist)
        pm.RandomWalk("walk", init_dist=dist(argument, None), innovation_dist=custom, steps=4)

    report = export_html(model, tmp_path / "model.html")
    nodes = payload(report.read_text(encoding="utf-8"))["nodes"]
    walk = next(node for node in nodes if node["name"] == "walk")
    initial, increment, _ = walk["distribution"]["parameters"]
    assert initial["distribution"]["family"] == increment["distribution"]["family"] == family
    assert [p["name"] for p in initial["distribution"]["parameters"]] == builtin_names
    (parameter,) = increment["distribution"]["parameters"]
    assert (parameter["name"], parameter["expression"]) == ("Operator parameter 1", "argument")
    assert "Operator parameter 1=argument" in increment["expression"]


def test_random_walk_length_uses_unlabeled_dimensions_and_symbolic_steps(tmp_path):
    with pm.Model() as model:
        model.add_coord("time", length=28)
        steps = pm.Data("n_steps", np.int64(4))
        pm.GaussianRandomWalk("unlabeled", dims="time", init_dist=pm.Normal.dist(0, 1))
        pm.GaussianRandomWalk("symbolic", steps=steps, init_dist=pm.Normal.dist(0, 1))
        pm.MvGaussianRandomWalk(
            "bivariate",
            steps=steps,
            mu=np.zeros(2),
            cov=np.eye(2),
            init_dist=pm.MvNormal.dist(mu=np.zeros(2), cov=np.eye(2)),
        )

    report = export_html(model, tmp_path / "model.html")
    nodes = {node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]}
    assert nodes["unlabeled"]["distribution"]["parameters"][-1]["expression"] == "28"
    for name, shape in (("symbolic", [5]), ("bivariate", [5, 2])):
        assert nodes[name]["shape"] == shape
        assert nodes[name]["distribution"]["parameters"][-1] == {
            "name": "Length",
            "expression": "n_steps + 1",
            "tree": {
                "op": "add",
                "args": [
                    {"op": "ref", "id": nodes["n_steps"]["id"]},
                    {"op": "literal", "text": "1"},
                ],
            },
        }


def test_random_walk_rejects_draws_for_a_different_declared_length(tmp_path):
    with pm.Model() as model:
        model.add_coord("time", length=28)
        pm.GaussianRandomWalk("walk", dims="time", init_dist=pm.Normal.dist(0, 1))

    idata = az.from_dict(
        {"prior": {"walk": np.zeros((1, 2, 28))}, "posterior": {"walk": np.zeros((1, 2, 7))}},
        dims={"walk": ["time"]},
    )
    report = export_html(model, tmp_path / "model.html", idata=idata)
    description = payload(report.read_text(encoding="utf-8"))
    (walk,) = description["nodes"]
    assert walk["shape"] == [28]
    assert walk["distribution"]["parameters"][-1]["expression"] == "28"
    assert set(description["draws"][walk["id"]]) == {"prior"}


@pytest.mark.parametrize(
    ("series_source", "wrong_shape"),
    [("declared", (7, 28)), ("data_shape", (2, 7)), ("computed", (7, 28))],
)
def test_walk_and_deterministic_validate_all_named_axes(tmp_path, series_source, wrong_shape):
    with pm.Model() as model:
        if series_source == "data_shape":
            pm.Data("series_index", np.arange(2), dims="series")
        elif series_source == "computed":
            extra_series = pm.Data("extra_series", np.int64(1))
            model.add_coord("series", length=extra_series + 1)
        else:
            model.add_coord("series", length=2)
        model.add_coord("time", length=28)
        walk = pm.GaussianRandomWalk(
            "walk", dims=("series", "time"), init_dist=pm.Normal.dist(0, 1)
        )
        pm.Deterministic("exp_walk", pt.exp(walk), dims=("series", "time"))

    names = ("walk", "exp_walk")
    idata = az.from_dict(
        {
            "prior": {name: np.zeros((1, 2, 2, 28)) for name in names},
            "posterior": {name: np.zeros((1, 2, *wrong_shape)) for name in names},
        },
        dims={name: ["series", "time"] for name in names},
    )
    report = export_html(model, tmp_path / "model.html", idata=idata)
    description = payload(report.read_text(encoding="utf-8"))
    nodes = {node["name"]: node for node in description["nodes"]}
    for name in names:
        node = nodes[name]
        assert node["shape"] == [2, 28]
        assert set(description["draws"][node["id"]]) == {"prior"}


@pytest.mark.parametrize(
    ("step_expression", "formula", "lengths"),
    [
        (lambda n: n + 1, "(n_steps + 1) + 1", (6, 9)),
        (lambda n: 2 * (n - 1), "2 * (n_steps - 1) + 1", (7, 13)),
    ],
)
def test_random_walk_validates_draws_against_computed_steps(
    tmp_path, step_expression, formula, lengths
):
    with pm.Model() as model:
        steps = pm.Data("n_steps", np.int64(4))
        pm.GaussianRandomWalk("walk", steps=step_expression(steps), init_dist=pm.Normal.dist(0, 1))

    idata = az.from_dict(
        {
            "prior": {"walk": np.zeros((1, 2, lengths[0]))},
            "posterior": {"walk": np.zeros((1, 2, lengths[1]))},
        },
    )
    for count, length, source in zip((4, 7), lengths, ("prior", "posterior"), strict=True):
        model.set_data("n_steps", np.int64(count))
        report = export_html(model, tmp_path / "model.html", idata=idata)
        description = payload(report.read_text(encoding="utf-8"))
        _, walk = description["nodes"]
        assert walk["shape"] == [length]
        assert walk["distribution"]["parameters"][-1]["expression"] == formula
        assert set(description["draws"][walk["id"]]) == {source}


def test_random_walk_validates_draws_against_indexed_steps(tmp_path):
    with pm.Model() as model:
        counts = pm.Data("counts", np.array([4, 8]))
        pm.GaussianRandomWalk("walk", steps=counts[0], init_dist=pm.Normal.dist(0, 1))

    idata = az.from_dict(
        {"prior": {"walk": np.zeros((1, 2, 5))}, "posterior": {"walk": np.zeros((1, 2, 9))}},
    )
    for values, length, source in (([4, 8], 5, "prior"), ([8], 9, "posterior")):
        model.set_data("counts", np.array(values))
        report = export_html(model, tmp_path / "model.html", idata=idata)
        description = payload(report.read_text(encoding="utf-8"))
        walk = next(node for node in description["nodes"] if node["name"] == "walk")
        assert walk["shape"] == [length]
        assert walk["distribution"]["parameters"][-1]["expression"] == "counts[0] + 1"
        assert set(description["draws"][walk["id"]]) == {source}


@pytest.mark.parametrize(
    "select_count",
    [
        lambda counts, row: counts[row, 1],
        lambda counts, row: counts[row][1],
        lambda counts, row: counts[:, 1][row],
    ],
    ids=["tuple-index", "row-then-column", "column-then-row"],
)
def test_random_walk_length_from_same_stored_matrix_entry(tmp_path, select_count):
    with pm.Model() as model:
        counts = pm.Data("counts", np.array([[2, 8], [5, 0]]))
        row = pm.Data("row", np.int64(0))
        walk = pm.GaussianRandomWalk(
            "walk", steps=select_count(counts, row), init_dist=pm.Normal.dist(0, 1)
        )

    idata = az.from_dict(
        {"prior": {"walk": np.zeros((1, 2, 9))}, "posterior": {"walk": np.zeros((1, 2, 1))}}
    )
    for index, source in ((0, "prior"), (-1, "posterior")):
        model.set_data("row", np.int64(index))
        model_shape = walk.shape.eval().tolist()
        report = export_html(model, tmp_path / "model.html", idata=idata)
        description = payload(report.read_text(encoding="utf-8"))
        node = next(node for node in description["nodes"] if node["name"] == "walk")
        assert set(description["draws"][node["id"]]) == {source}
        assert node["shape"] == model_shape


def test_random_walk_length_with_a_latent_index_stays_symbolic(tmp_path):
    draws_requested = []

    def draw_row(*, rng, size):
        draws_requested.append(size)
        return rng.integers(2, size=size, dtype=np.int64)

    with pm.Model() as model:
        counts = pm.Data("counts", np.array([4, 8]))
        row = pm.CustomDist(
            "row",
            random=draw_row,
            logp=lambda value: pm.logp(pm.Bernoulli.dist(0.5), value),
            dtype="int64",
        )
        pm.GaussianRandomWalk("walk", steps=counts[row], init_dist=pm.Normal.dist(0, 1))

    # Each group has a valid length conditional on its own draws of row.
    idata = az.from_dict(
        {
            "prior": {"row": np.array([[0, 0]]), "walk": np.zeros((1, 2, 5))},
            "posterior": {"row": np.array([[1, 1]]), "walk": np.zeros((1, 2, 9))},
        },
    )
    report = export_html(model, tmp_path / "model.html", idata=idata)
    description = payload(report.read_text(encoding="utf-8"))
    walk = next(node for node in description["nodes"] if node["name"] == "walk")
    assert draws_requested == []
    assert walk["shape"] == [None]
    assert walk["distribution"]["parameters"][-1]["expression"] == "counts[row] + 1"
    assert set(description["draws"][walk["id"]]) == {"prior", "posterior"}


@pytest.mark.parametrize("resized_shape", [(3, 5), (2, 9)], ids=["batch", "time"])
def test_random_walk_and_pointwise_transform_validate_shape_without_dims(tmp_path, resized_shape):
    with pm.Model() as model:
        sigma = pm.Data("sigma", np.array([0.3, 0.7]))
        steps = pm.Data("steps", np.int64(4))
        walk = pm.GaussianRandomWalk("walk", sigma=sigma, steps=steps, init_dist=pm.Normal.dist())
        pm.Deterministic("scale", pt.exp(walk))

    initial_shape = walk.shape.eval().tolist()
    initial = np.zeros((1, 2, *initial_shape))
    resized = np.zeros((1, 2, *resized_shape))
    idata = az.from_dict(
        {
            "prior": {"walk": initial, "scale": np.exp(initial)},
            "posterior": {"walk": resized, "scale": np.exp(resized)},
        },
    )
    for (series, length), source in ((initial_shape, "prior"), (resized_shape, "posterior")):
        model.set_data("sigma", np.linspace(0.3, 0.7, series))
        model.set_data("steps", np.int64(length - 1))
        report = export_html(model, tmp_path / "model.html", idata=idata)
        description = payload(report.read_text(encoding="utf-8"))
        nodes = {node["name"]: node for node in description["nodes"]}
        sources = {name: set(description["draws"][nodes[name]["id"]]) for name in ("walk", "scale")}
        assert sources == {"walk": {source}, "scale": {source}}
        assert nodes["walk"]["shape"] == nodes["scale"]["shape"] == walk.shape.eval().tolist()


def test_random_walk_explicit_batch_size_and_broadcast_offsets(tmp_path):
    def component():
        return pm.CustomDist.dist(0.0, dist=lambda mu, size: pm.Normal.dist(mu, 1, size=size))

    with pm.Model() as model:
        series = pm.Data("series", np.int64(2))
        offsets = pm.Data("offsets", [-1.0, 0.0, 1.0])
        walk = pm.RandomWalk(
            "walk", init_dist=component(), innovation_dist=component(), size=series, steps=4
        )
        shifted = pm.Deterministic("shifted", offsets[:, None, None] + walk)

    for batch in (2, 1):
        model.set_data("series", np.int64(batch))
        report = export_html(model, tmp_path / "model.html")
        nodes = {
            node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]
        }
        assert nodes["walk"]["shape"] == walk.shape.eval().tolist() == [batch, 5]
        assert nodes["shifted"]["shape"] == shifted.shape.eval().tolist() == [3, batch, 5]


def test_random_walk_length_follows_resized_data(tmp_path):
    with pm.Model() as model:
        returns = pm.Data("returns", np.zeros((2, 12)), dims=("series", "time"))
        pm.GaussianRandomWalk("named", dims="time", init_dist=pm.Normal.dist(0, 1))
        pm.GaussianRandomWalk("shaped", shape=(returns.shape[-1],), init_dist=pm.Normal.dist(0, 1))

    for length in (12, 9):
        model.set_data("returns", np.zeros((2, length)))
        report = export_html(model, tmp_path / "model.html", max_values=0)
        nodes = {
            node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]
        }
        for name in ("named", "shaped"):
            walk = nodes[name]
            assert walk["shape"] == [length]
            assert walk["distribution"]["parameters"][-1]["expression"] == str(length)


def test_random_walk_keeps_explicit_singleton_batch_axes(tmp_path):
    with pm.Model() as model:
        beta = pm.Normal("beta", shape=3)
        pm.GaussianRandomWalk("row", mu=beta[None, :], steps=4, init_dist=pm.Normal.dist(0, 1))
        pm.GaussianRandomWalk("vector", mu=beta, steps=4, init_dist=pm.Normal.dist(0, 1))

    report = export_html(model, tmp_path / "model.html")
    nodes = {node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]}
    row, vector = (nodes[name] for name in ("row", "vector"))
    assert row["shape"] == [1, 3, 5]
    assert vector["shape"] == [3, 5]
    assert row["distribution"]["parameters"][1]["expression"] == (
        "Normal(mu=dimshuffle(beta, order=('x', 0)), sigma=1.0)"
    )
    assert vector["distribution"]["parameters"][1]["expression"] == "Normal(mu=beta, sigma=1.0)"


def test_unnamed_predictor_skips_nonbinary_expressions(tmp_path):
    with pm.Model() as model:
        a = pm.Normal("a")
        b = pm.Normal("b")
        c = pm.Normal("c")
        x = np.arange(12.0)
        pm.Normal("sum", mu=pt.add(a, b * x, c), observed=x)
        pm.Normal("product", mu=a + pt.mul(b, c, x), observed=x)

    report = export_html(model, tmp_path / "model.html", include_observed_points=True)
    description = payload(report.read_text(encoding="utf-8"))
    nodes = {node["name"]: node for node in description["nodes"]}
    assert nodes["sum"]["distribution"]["parameters"][0]["expression"] == (
        "a + b * fixed array (shape 12) + c"
    )
    assert nodes["product"]["distribution"]["parameters"][0]["expression"] == (
        "a + b * c * fixed array (shape 12)"
    )
    assert not description.get("relationships", {}).get("targets")


def test_failed_expression_does_not_supply_an_unnamed_predictor(tmp_path):
    with pm.Model() as model:
        a = pm.Normal("a")
        b = pm.Normal("b")
        c = pm.Normal("c")
        x = np.arange(10.0, 22.0)
        unsupported = pm.Deterministic("unsupported", x + pt.cosh(a))
        pm.Normal("scalar", mu=a + b * c, observed=x)
        pm.Normal("regression", mu=a + b * x, observed=x)

    constants = {}
    leaf, note = inspect_expression(pt.as_tensor_variable(x), {}, constants)
    assert note is None
    before = set(constants)
    failed, note = inspect_expression(unsupported, {a: "a"}, constants)
    assert failed is None
    assert note.startswith("Unsupported operation:")
    assert set(constants) == before
    np.testing.assert_array_equal(array_constant(leaf, constants), x)

    idata = az.from_dict(
        {"posterior": {"a": np.array([[1.0]]), "b": np.array([[2.0]]), "c": np.array([[3.0]])}}
    )
    report = export_html(model, tmp_path / "model.html", idata=idata)
    description = payload(report.read_text(encoding="utf-8"))
    nodes = {node["name"]: node for node in description["nodes"]}
    relationships = description["relationships"]
    scalar = nodes["scalar"]
    assert scalar["distribution"]["parameters"][0]["expression"] == "a + b * c"
    assert scalar["id"] not in relationships["targets"]
    (target,) = relationships["targets"][nodes["regression"]["id"]]
    plot = relationships["plots"][target["plot"]]
    assert plot["axes"][0]["label"] == "Predictor"
    assert plot["axes"][0]["values"][::80] == [10.0, 21.0]
    assert plot["sources"]["posterior"]["values"][0][0][::80] == [21.0, 43.0]


def test_binomial_probability_overlay_uses_aligned_trial_counts(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [0.0, 1.0, 2.0])
        trials = pm.Data("trials", np.array([4, 0, 8]))
        unknown = pm.Poisson("unknown", 10)
        p = pm.math.sigmoid(x)
        pm.Binomial("scalar", 10, p, observed=[5, 7, 9])
        pm.Binomial("varying", trials, p, observed=[2, 0, 6])
        pm.Binomial("latent", unknown, p, observed=[2, 0, 6])

    report = export_html(model, tmp_path / "model.html", include_observed_points=True)
    description = payload(report.read_text(encoding="utf-8"))
    ids = {node["name"]: node["id"] for node in description["nodes"]}
    targets = description["relationships"]["targets"]
    scalar, varying, latent = (targets[ids[name]][0] for name in ("scalar", "varying", "latent"))
    assert scalar["observed_points"] == [{"x": [0.0, 1.0, 2.0], "y": [0.5, 0.7, 0.9]}]
    assert varying["observed_points"] == [{"x": [0.0, 2.0], "y": [0.5, 0.75]}]
    assert (
        scalar["observed_points_label"]
        == varying["observed_points_label"]
        == ("Observed proportions")
    )
    assert "observed_points" not in latent


@pytest.mark.parametrize("shared_axis", [True, False])
def test_group_summaries_discover_indexed_parameters_independently(tmp_path, shared_axis):
    with pm.Model(
        coords={"county": ["north", "south", "west"], "other": ["one", "two", "three"]}
    ) as model:
        county = pm.Data("county_idx", [0, 0, 1])
        alpha = pm.Normal("alpha", dims="county")
        scale = pm.HalfNormal("scale", dims="county" if shared_axis else "other")
        pm.Normal("y", mu=alpha[county], sigma=scale[county], observed=[1.0, 2.0, 3.0])

    idata = az.from_dict(
        {"posterior": {"alpha": np.array([[[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]]])}},
        coords={"county": ["north", "south", "west"]},
        dims={"alpha": ["county"]},
    )
    for max_values in (50, 0):
        report = export_html(model, tmp_path / "model.html", idata=idata, max_values=max_values)
        description = payload(report.read_text(encoding="utf-8"))
        ids = {node["name"]: node["id"] for node in description["nodes"]}
        relationships = description["relationships"]
        assert relationships["plots"] == {}
        group = relationships["group_summaries"][ids["county_idx"]]
        assert group["labels"] == ["north", "south", "west"]
        assert group["coefficients"] == (
            [ids["alpha"], ids["scale"]] if shared_axis else [ids["alpha"]]
        )
        assert group.get("counts") == ([2, 1, 0] if max_values else None)
        assert description["draws"][ids["alpha"]]["posterior"]["values"][1] == [2.0, 2.5]


def test_switchpoint_subset_omits_unsurveyed_years(tmp_path):
    with pm.Model() as model:
        year = np.arange(2000, 2012)
        switch = pm.DiscreteUniform("switch", lower=year[0], upper=year[-1])
        early = pm.Exponential("early", 1)
        late = pm.Exponential("late", 1)
        rate = pm.math.switch(switch >= year, early, late)
        surveyed = year % 2 == 0
        pm.Poisson("counts_observed", mu=rate[surveyed], observed=np.arange(6))
        pm.Poisson("counts_unobserved", mu=rate[~surveyed])

    report = export_html(model, tmp_path / "model.html", include_observed_points=True)
    description = payload(report.read_text(encoding="utf-8"))
    node = next(node for node in description["nodes"] if node["name"] == "counts_observed")
    assert node["ordered_observations"] == {"x": year[surveyed].tolist(), "y": list(range(6))}


@pytest.mark.parametrize(
    ("include_rows", "max_values", "elementwise_copy"),
    [(False, 50, False), (True, 50, False), (True, 0, False), (True, 50, True)],
)
def test_observation_rows_require_opt_in(
    tmp_path, include_rows, max_values, elementwise_copy, monkeypatch
):
    if elementwise_copy:
        # PyMC 5.23 creates a Deterministic with an elementwise Identity copy.
        monkeypatch.setattr(
            pm.model.core, "view_op", pt.elemwise.Elemwise(ps.identity), raising=False
        )
    with pm.Model() as model:
        intercept = pm.Normal("intercept")
        slope = pm.Normal("slope")
        x = np.arange(10, dtype=float)
        pm.Normal("y", mu=intercept + slope * x, observed=x[::-1])
        pm.Normal("two_vectors", mu=intercept + slope * x + x**2, observed=x)
        switch = pm.DiscreteUniform("switch", lower=0, upper=9)
        early = pm.Exponential("early", 1)
        late = pm.Exponential("late", 1)
        counts = np.ma.array([9, 3, 70, 5, 6, 8, 2, 1, 80, 4], mask=(x == 2) | (x == 8))
        with pytest.warns(pm.exceptions.ImputationWarning):
            pm.Poisson(
                "counts", mu=pm.math.switch(switch >= x.astype(int), early, late), observed=counts
            )

    report = export_html(
        model, tmp_path / "model.html", include_observed_points=include_rows, max_values=max_values
    )
    description = payload(report.read_text(encoding="utf-8"))
    nodes = {node["name"]: node for node in description["nodes"]}
    relationships = description.get("relationships", {})
    assert nodes["two_vectors"]["id"] not in relationships.get("targets", {})
    measured = nodes["counts_observed"]
    combined = nodes["counts"]
    assert combined["formula"] == "restore_row_order(counts_observed, counts_unobserved)"
    assert "fill their original positions" in combined["formula_note"]
    mean = measured["distribution"]["parameters"][0]
    assert mean["expression"] == "(early if switch >= row coordinate else late)[observed rows]"
    if max_values:
        (target,) = relationships["targets"][nodes["y"]["id"]]
        assert relationships["plots"][target["plot"]]["axes"][0]["label"] == "Predictor"
        if include_rows:
            assert target["observed_points"] == [{"x": x.tolist(), "y": x[::-1].tolist()}]
        else:
            assert "observed_points" not in target
    else:
        assert nodes["y"]["id"] not in relationships.get("targets", {})
    if include_rows and max_values:
        assert measured["ordered_observations"] == {
            "x": x.tolist(),
            "y": [9, 3, None, 5, 6, 8, 2, 1, None, 4],
        }
    else:
        assert "ordered_observations" not in measured
    if not max_values:
        assert measured["summary"] is None


def test_inference_draws_keep_coordinates_and_graph(tmp_path):
    with pm.Model(coords={"feature": ["width", "<length>"], "site": ["a", "b"]}) as model:
        pm.Normal("beta", dims=("site", "feature"))
        pm.Normal("scalar")

    # Store dimensions in a different order than the model declares them.
    beta = np.arange(24, dtype=float).reshape((2, 3, 2, 2))
    beta[0, 0, 1, 0] = np.nan
    posterior = xr.Dataset(
        {
            "beta": (("chain", "draw", "feature", "site"), beta),
            "scalar": (("chain", "draw", "unknown"), [[[3.0]] * 3] * 2),
        },
        coords={"feature": ["width", "<length>"], "site": ["a", "b"]},
    )
    prior = xr.Dataset({"scalar": (("chain", "draw"), [[1.0, 2.0]])})
    idata = xr.DataTree.from_dict({"posterior": posterior, "prior": prior})

    plain = payload(export_html(model, tmp_path / "plain.html").read_text(encoding="utf-8"))
    html = export_html(model, tmp_path / "fit.html", idata=idata, max_draws=3).read_text(
        encoding="utf-8"
    )
    assert "<length>" not in html
    fitted = payload(html)
    draws = fitted.pop("draws")
    assert fitted["edges"] == plain["edges"]
    assert [
        {key: value for key, value in node.items() if key not in {"has_posterior", "fitted_card"}}
        for node in fitted["nodes"]
    ] == plain["nodes"]
    assert [node["name"] for node in fitted["nodes"] if node.get("has_posterior")] == ["beta"]
    card = next(node["fitted_card"] for node in fitted["nodes"] if node["name"] == "beta")
    assert card["draw_row"] == 0
    assert card["lines"][-1] == "site=a, feature=width"
    ids = {node["name"]: node["id"] for node in fitted["nodes"]}
    assert draws[ids["beta"]]["posterior"] == {
        "total": 6,
        "axes": [
            {"position": 0, "name": "site", "labels": ["a", "b"]},
            {"position": 1, "name": "feature", "labels": ["width", "<length>"]},
        ],
        "values": [[0.0, 8.0, 20.0], [None, 10.0, 22.0], [1.0, 9.0, 21.0], [3.0, 11.0, 23.0]],
    }
    assert draws[ids["scalar"]] == {"prior": {"total": 2, "axes": [], "values": [[1.0, 2.0]]}}

    omitted = export_html(model, tmp_path / "omit.html", idata=idata, max_draws=0)
    assert payload(omitted.read_text(encoding="utf-8")) == plain
    with pytest.raises(ValueError, match="max_draws must be nonnegative"):
        export_html(model, tmp_path / "invalid.html", idata=idata, max_draws=-1)


def test_forest_intervals_use_full_posterior_and_follow_model_group_order(tmp_path):
    with pm.Model(coords={"school": ["A", "B", "C"], "feature": ["age", "income"]}) as model:
        group = pm.Data("group", [0, 1, 2])
        effect = pm.Normal("effect", dims="school")
        pm.Normal("coefficient", dims="feature")
        pm.Normal("base")
        pm.Normal("y", mu=effect[group], observed=[0.0, 0.0, 0.0])

    skewed = np.r_[np.arange(19), 100.0]
    samples = np.stack([skewed + 10, skewed, np.full(20, np.nan)], axis=-1).reshape(2, 10, 3)
    posterior = xr.Dataset(
        {
            "effect": (("chain", "draw", "school"), samples),
            "coefficient": (("chain", "draw", "feature"), samples[..., :2]),
            "base": (("chain", "draw"), samples[..., 0]),
        },
        coords={"school": ["B", "A", "C"], "feature": ["age", "income"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    def report(limit, inference=idata):
        return payload(
            export_html(
                model, tmp_path / "forest.html", idata=inference, max_draws=limit
            ).read_text(encoding="utf-8")
        )

    thin = report(1)
    full = report(20)
    ids = {node["name"]: node["id"] for node in thin["nodes"]}
    grouped = thin["draws"][ids["effect"]]["posterior"]
    assert len(grouped["values"][0]) == 1
    expected = [
        {"index": 1, "lower": 0.0, "median": 9.5, "upper": 18.0},
        {"index": 0, "lower": 10.0, "median": 19.5, "upper": 28.0},
    ]
    assert grouped["forest"] == {"probability": 0.94, "group": ids["group"], "rows": expected}
    assert grouped["forest"] == full["draws"][ids["effect"]]["posterior"]["forest"]
    assert thin["draws"][ids["coefficient"]]["posterior"]["forest"]["group"] is None
    assert "forest" not in thin["draws"][ids["base"]]["posterior"]
    assert (
        "forest"
        not in report(1, xr.DataTree.from_dict({"prior": posterior}))["draws"][ids["effect"]][
            "prior"
        ]
    )
    assert "draws" not in report(0)
    assert "draws" not in report(20, None)


def test_export_unsampled_regression(tmp_path):
    with pm.Model(coords={"row": ["a", "b", "c"]}) as model:
        x = pm.Data("x", [0.0, 1.0, 2.0], dims="row")
        alpha = pm.Normal("alpha", 0, 1)
        beta = pm.Normal("beta", 0, 1)
        sigma = pm.HalfNormal("sigma", 1)
        mu = pm.Deterministic("mu", alpha + beta * x, dims="row")
        pm.Normal("y", mu=mu, sigma=sigma, observed=[0.1, 0.8, 2.0], dims="row")

    path = tmp_path / "model.html"
    assert export_html(model, path, max_values=2) == path
    report = path.read_text(encoding="utf-8")
    data = payload(report)
    nodes = {node["name"]: node for node in data["nodes"]}
    names = {node["id"]: node["name"] for node in data["nodes"]}
    assert {(names[edge["source"]], names[edge["target"]]) for edge in data["edges"]} == {
        ("x", "mu"),
        ("alpha", "mu"),
        ("beta", "mu"),
        ("mu", "y"),
        ("sigma", "y"),
    }
    assert nodes["mu"]["formula"] == "alpha + beta * x"
    assert nodes["beta"]["chart"]["kind"] == "density"
    assert "preview" not in nodes["y"]
    assert "preview" not in nodes["x"]
    assert nodes["mu"]["card"]["lines"] == ["alpha + beta * x", "row × 3"]
    assert nodes["beta"]["card"]["source"] == "Model prior · density"
    assert nodes["y"]["card"]["source"] == "Observed · n=3"
    data_summary = nodes["x"]["summary"]
    assert data_summary["stats"] == {
        "count": 3,
        "excluded": 0,
        "mean": 1.0,
        "median": 1.0,
        "std": 1.0,
        "min": 0.0,
        "max": 2.0,
    }
    assert sum(data_summary["histogram"]["y"]) == 3
    observed = nodes["y"]["summary"]
    assert observed["stats"] == pytest.approx(
        {
            "count": 3,
            "excluded": 0,
            "mean": 2.9 / 3,
            "median": 0.8,
            "std": np.std([0.1, 0.8, 2.0], ddof=1),
            "min": 0.1,
            "max": 2.0,
        }
    )
    assert sum(observed["histogram"]["y"]) == 3
    assert nodes["y"]["dims"] == ["row"]
    assert nodes["y"]["shape"] == [3]
    assert nodes["y"]["distribution"] == {
        "family": "Normal",
        "parameters": [
            {"name": "mu", "expression": "mu", "tree": {"op": "ref", "id": nodes["mu"]["id"]}},
            {
                "name": "sigma",
                "expression": "sigma",
                "tree": {"op": "ref", "id": nodes["sigma"]["id"]},
            },
        ],
    }
    assert nodes["y"]["chart"] is None
    assert not re.search(r"<script[^>]+src=", report[: report.index('<script id="model-data"')])


def test_export_handles_literal_labels_and_unsupported_formulas(tmp_path):
    unusual = "<img src=x>"
    with pm.Model() as model:
        x = pm.Data(unusual, [1.0, 2.0, 3.0])
        first = pm.Deterministic("a:b", x.reshape((3, 1)))
        pm.Deterministic("a&b", first + 1)

    report = export_html(model, tmp_path / "model.html", max_values=0).read_text(encoding="utf-8")
    assert unusual not in report
    data = payload(report)
    nodes = {node["name"]: node for node in data["nodes"]}
    assert nodes[unusual]["summary"] is None
    assert nodes[unusual]["card"]["kind"] is None
    assert nodes["a:b"]["id"] != nodes["a&b"]["id"]
    assert nodes["a:b"]["formula"] is None
    assert len(data["edges"]) == 2
    with pytest.raises(ValueError, match="nonnegative"):
        export_html(model, tmp_path / "invalid.html", max_values=-1)


def test_observed_summary_reads_the_current_data_container(tmp_path):
    with pm.Model() as model:
        response = pm.Data("response", [1, 2, 3])
        pm.Normal("y", observed=response)
    model.set_data("response", [4, 5])

    report = export_html(model, tmp_path / "model.html").read_text(encoding="utf-8")
    data = payload(report)
    observed = next(node for node in data["nodes"] if node["name"] == "y")
    assert observed["shape"] == [2]
    assert observed["summary"]["stats"]["count"] == 2
    assert observed["summary"]["stats"]["mean"] == 4.5

    hidden = export_html(model, tmp_path / "hidden.html", max_values=0)
    hidden_nodes = payload(hidden.read_text(encoding="utf-8"))["nodes"]
    assert all(node["summary"] is None for node in hidden_nodes)


def test_observed_summary_bins_discrete_data_and_counts_nonfinite_values(tmp_path):
    with pm.Model() as model:
        pm.Bernoulli("binary", p=0.5, observed=[0, 1, 1, 1])
        values = pm.Data("values", [1.0, 2.0, 3.0])
        pm.Normal("y", observed=values)
    model.set_data("values", [4.0, np.inf, -np.inf])

    report = export_html(model, tmp_path / "model.html").read_text(encoding="utf-8")
    nodes = {node["name"]: node for node in payload(report)["nodes"]}
    assert nodes["binary"]["summary"]["histogram"] == {
        "x": [0.0, 1.0],
        "y": [1, 3],
        "width": [1.0, 1.0],
    }
    summary = nodes["y"]["summary"]
    assert nodes["values"]["summary"] == summary
    assert summary["histogram"] == {"x": [4.0], "y": [1]}
    assert summary["stats"]["excluded"] == 2
    assert summary["stats"]["std"] is None


def test_summary_retains_small_differences_and_small_medians(tmp_path):
    with pm.Model() as model:
        pm.Data("outlier", [1e-100, 1e-100, 1e308])
        pm.Data("offset", [1e16, 1e16 + 2.0])

    report = export_html(model, tmp_path / "model.html").read_text(encoding="utf-8")
    stats = {node["name"]: node["summary"]["stats"] for node in payload(report)["nodes"]}
    assert stats["outlier"]["median"] == 1e-100
    assert stats["offset"]["std"] == pytest.approx(np.sqrt(2))


def test_observation_used_as_predictor_and_name_ending_in_underscores(tmp_path):
    with pm.Model() as model:
        response = pm.Data("response", [1.0, 2.0])
        beta = pm.Normal("my_beta__")
        mu = pm.Deterministic("mu", response * beta)
        pm.Normal("y", mu, 1, observed=response)

    data = payload(export_html(model, tmp_path / "model.html").read_text(encoding="utf-8"))
    names = {node["id"]: node["name"] for node in data["nodes"]}
    assert {(names[edge["source"]], names[edge["target"]]) for edge in data["edges"]} == {
        ("my_beta__", "mu"),
        ("response", "mu"),
        ("mu", "y"),
        ("response", "y"),
    }


def test_large_array_shape_preserves_likelihood_expression(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", np.linspace(0, 1, 200))
        intercept = pm.Normal("intercept")
        slope = pm.Normal("slope")
        predictor = np.linspace(1_000, 2_000, 200)
        pm.Normal("y", mu=intercept + slope * predictor, observed=np.zeros(200))
        pm.Deterministic("adjusted", x + predictor)

    report = export_html(model, tmp_path / "arrays.html")
    data = payload(report.read_text(encoding="utf-8"))
    nodes = {node["name"]: node for node in data["nodes"]}
    mean = nodes["y"]["distribution"]["parameters"][0]
    assert mean["expression"] == "intercept + slope * fixed array (shape 200)"
    assert mean["tree"]["args"][1]["args"][1] == {"op": "array_shape", "shape": [200]}
    targets = data["relationships"]["targets"]
    (relationship,) = targets[nodes["y"]["id"]]
    plot = data["relationships"]["plots"][relationship["plot"]]
    assert plot["axes"][0]["label"] == "Predictor"
    assert plot["axes"][0]["values"][::80] == [1000, 2000]
    assert "observed_points" not in relationship
    (adjusted,) = targets[nodes["adjusted"]["id"]]
    assert "fixed array" in adjusted["note"]


def test_discrete_uniform_prior_includes_both_bounds(tmp_path):
    with pm.Model() as model:
        pm.DiscreteUniform("year", lower=1851, upper=1961)
        pm.DiscreteUniform("singleton", lower=4, upper=4)
    report = export_html(model, tmp_path / "discrete-uniform.html")
    year, singleton = payload(report.read_text())["nodes"]
    assert [(p["name"], p["expression"]) for p in year["distribution"]["parameters"]] == [
        ("lower", "1851"),
        ("upper", "1961"),
    ]
    assert year["chart"]["kind"] == "mass"
    np.testing.assert_array_equal(year["chart"]["x"], np.arange(1851, 1962))
    np.testing.assert_allclose(year["chart"]["y"], 1 / 111)
    assert singleton["chart"] == {"kind": "mass", "x": [4], "y": [1.0]}


@pytest.mark.parametrize("family", ["Exponential", "Gamma"])
def test_distribution_equation_names_the_scale(tmp_path, family):
    with pm.Model() as model:
        if family == "Exponential":
            pm.Exponential("parameter", lam=4)
        else:
            pm.Gamma("parameter", alpha=2, beta=4)
    report = payload(export_html(model, tmp_path / "parameter.html").read_text())
    params = report["nodes"][0]["distribution"]["parameters"]
    assert [param["name"] for param in params] == (
        ["scale"] if family == "Exponential" else ["shape", "scale"]
    )
    numerator, _, denominator = params[-1]["expression"].partition("/")
    assert float(numerator) / float(denominator or 1) == 0.25


def test_truncated_normal_prior_respects_coordinate_bounds(tmp_path):
    means = [0.55, -2.0, 3.0]
    sigmas = [0.1, 0.5, 0.125]
    lower = [0.0, 1.0, -np.inf]
    upper = [np.inf, 4.0, 2.0]
    labels = ["lower", "both", "upper"]
    with pm.Model(coords={"bound": labels}) as model:
        pm.TruncatedNormal("rate", means, sigmas, lower=lower, upper=upper, dims="bound")

    report = payload(export_html(model, tmp_path / "truncated-normal.html").read_text())
    assert "draws" not in report
    (node,) = report["nodes"]
    chart = node["chart"]
    assert chart["axes"][0]["labels"] == labels
    for row, (mu, sigma, lo, hi) in enumerate(zip(means, sigmas, lower, upper, strict=True)):
        curve = chart["curves"][chart["indices"][row]]
        assert curve["kind"] == "density"
        x = np.asarray(curve["x"])
        assert np.all((lo < x) & (x < hi))
        expected = truncnorm((lo - mu) / sigma, (hi - mu) / sigma, loc=mu, scale=sigma)
        np.testing.assert_allclose(x, expected.ppf(np.linspace(0.005, 0.995, 161)), atol=1e-6)
        np.testing.assert_allclose(curve["y"], expected.pdf(x), rtol=2e-6)


@pytest.mark.parametrize("dtype", ["timedelta64", "timedelta64[D]"])
def test_unsampled_prior_preserves_duration_labels(tmp_path, dtype):
    lags = np.array([1, 2], dtype=dtype)
    with pm.Model(coords={"lag": lags}) as model:
        pm.Normal("coefficient", mu=[1.0, 9.0], sigma=0.1, dims="lag")

    report = export_html(model, tmp_path / "lags.html")
    (node,) = payload(report.read_text())["nodes"]
    assert node["chart"]["axes"][0]["labels"] == list(map(str, lags))


def test_root_distributions_before_and_after_fitting(tmp_path):
    with pm.Model(coords={"feature": ["length", "width"]}) as model:
        pm.Normal("beta", 0, 1, dims="feature")
        pm.Normal("scaled", [0.0, 4.0], [1.0, 2.0], dims="feature")
        pm.Normal("scalar", 0, 1)
        pm.MvNormal("correlated", [0, 4], cov=[[1, 0.6], [0.6, 4]], dims="feature")
        pm.Beta("fraction", 2, 1)
        pm.Poisson("count", mu=2, observed=[0, 1, 3])
        pm.Bernoulli("binary", p=[0.1, 0.9], dims="feature")
        pm.Normal("hidden_parent", mu=pm.Normal.dist(), sigma=1)
        pm.Flat("improper")
        pm.CustomDist("custom", logp=lambda value: pm.logp(pm.Normal.dist(), value))
    prior = az.from_dict({"prior": {"beta": np.zeros((1, 3, 2))}}, dims={"beta": ["feature"]})
    plain = payload(export_html(model, tmp_path / "plain.html").read_text())
    fitted = payload(export_html(model, tmp_path / "fit.html", idata=prior).read_text())
    nodes = {node["name"]: node for node in plain["nodes"]}
    assert fitted["nodes"] == plain["nodes"]
    assert fitted["draws"][nodes["beta"]["id"]]["prior"]["total"] == 3
    assert nodes["beta"]["card"]["source"] == "Shared prior · density"
    assert nodes["binary"]["card"]["source"] == "Model prior · mass"
    assert nodes["binary"]["card"]["lines"][-1] == "feature=length (1 of 2)"
    normal = nodes["beta"]["chart"]
    assert normal == nodes["scalar"]["chart"]
    assert normal["kind"] == "density"
    np.testing.assert_allclose(
        normal["y"], np.exp(-np.square(normal["x"]) / 2) / np.sqrt(2 * np.pi)
    )
    for name in ("scaled", "correlated"):
        chart = nodes[name]["chart"]
        assert chart["axes"] == [{"position": 0, "name": "feature", "labels": ["length", "width"]}]
        assert chart["indices"] == [0, 1]
        assert chart["curves"][0] == normal
        second = chart["curves"][1]
        np.testing.assert_allclose(second["x"], 4 + 2 * np.array(normal["x"]))
        np.testing.assert_allclose(second["y"], np.array(normal["y"]) / 2)
    fraction = nodes["fraction"]["chart"]
    np.testing.assert_allclose(fraction["y"], 2 * np.array(fraction["x"]))
    count = nodes["count"]["chart"]
    assert count["kind"] == "mass"
    assert count["x"][:3] == [0, 1, 2]
    assert count["y"][:3] == pytest.approx(np.exp(-2) * np.array([1, 2, 2]))
    assert nodes["count"]["summary"]["stats"]["count"] == 3
    binary = nodes["binary"]["chart"]
    assert binary["curves"][1]["x"] == [0, 1]
    assert binary["curves"][1]["y"] == pytest.approx([0.1, 0.9])
    assert nodes["hidden_parent"]["chart"] is None
    assert nodes["improper"]["chart"] is None
    custom = nodes["custom"]["chart"]
    np.testing.assert_allclose(
        custom["y"], np.exp(-np.square(custom["x"]) / 2) / np.sqrt(2 * np.pi)
    )


def test_hierarchical_graph_and_formula_coverage(tmp_path, hierarchical_model, probability_name):
    model = hierarchical_model()
    path = export_html(model, tmp_path / "hierarchical.html")
    report = path.read_text(encoding="utf-8")
    graph = payload(report)
    nodes = {node["name"]: node for node in graph["nodes"]}
    names_by_id = {node["id"]: node["name"] for node in graph["nodes"]}
    assert len(names_by_id) == len(nodes) == len(model.named_vars)
    assert {(names_by_id[e["source"]], names_by_id[e["target"]]) for e in graph["edges"]} == {
        ("center", "offset"),
        ("scale", "offset"),
        ("offset", probability_name),
        ("group_index", probability_name),
        (probability_name, "p"),
        (probability_name, "observed"),
        ("offset", "regularizer"),
        ("offset", "reshaped"),
        ("offset", "custom"),
    }
    assert nodes["offset"]["dims"] == ["group"]
    assert nodes["offset"]["shape"] == [2]
    assert nodes["offset"]["chart"] is None
    assert nodes[probability_name]["formula"] == "sigmoid(offset[group_index])"
    assert nodes["p"]["formula"] == f"{probability_name}[:2]"
    assert nodes["regularizer"]["role"] == "Potential"
    assert nodes["regularizer"]["formula"] == "-0.5 * sum(offset ** 2)"
    assert nodes["reshaped"]["formula"] is None
    assert nodes["reshaped"]["formula_note"] == "Unsupported operation: Reshape."
    assert nodes["custom"]["distribution"]["parameters"] == [
        {
            "name": "Parameter 1",
            "expression": "offset",
            "tree": {"op": "ref", "id": nodes["offset"]["id"]},
        },
    ]
    assert probability_name not in report
    observed = nodes["observed"]
    assert observed["distribution"] == {
        "family": "Bernoulli",
        "parameters": [
            {
                "name": "p",
                "expression": probability_name,
                "tree": {"op": "ref", "id": nodes[probability_name]["id"]},
            }
        ],
    }
    assert observed["summary"]["histogram"]["y"] == [2, 3]


def test_index_formulas_preserve_axes_and_slices(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [[1, 2, 3], [4, 5, 6]])
        rows = pm.Data("rows", [0, 1])
        pm.Deterministic("reversed", x[None, rows, ::-1])
        pm.Deterministic("column", x[rows, 0])
        pm.Deterministic("empty_tuple", x[()])
        pm.Deterministic("total", x.sum(axis=0))
    report = export_html(model, tmp_path / "indices.html")
    nodes = {node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]}
    assert nodes["reversed"]["formula"] == "x[None, rows, ::-1]"
    assert nodes["column"]["formula"] == "x[rows, 0]"
    assert nodes["empty_tuple"]["formula"] == "x[()]"
    assert nodes["total"]["formula"] == "sum(x, axis=(0,))"


def test_sum_formulas_preserve_dtype_overrides(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [0.75, 0.75])
        counts = pm.Data("counts", [1, 2])
        pm.Deterministic("total", x.sum())
        pm.Deterministic("integer_total", x.sum(dtype="int64"))
        pm.Deterministic("count_total", counts.sum())
        pm.Deterministic(
            "float_count_total", counts.sum(axis=0, dtype="float64", acc_dtype="float64")
        )
    report = export_html(model, tmp_path / "sums.html")
    nodes = {node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]}
    assert nodes["total"]["formula"] == "sum(x)"
    assert nodes["integer_total"]["formula"] == "sum(x, dtype='int64')"
    assert nodes["count_total"]["formula"] == "sum(counts)"
    assert nodes["float_count_total"]["formula"] == (
        "sum(counts, axis=(0,), dtype='float64', acc_dtype='float64')"
    )
    assert nodes["float_count_total"]["formula_tree"]["options"] == {
        "axis": [0],
        "dtype": "float64",
        "acc_dtype": "float64",
    }


def test_matrix_expression_preserves_order_and_shape(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [[1, 2], [3, 4], [5, 6]])
        beta = pm.Normal("beta", shape=2)
        column = pm.Normal("column", shape=(2, 1))
        pm.Deterministic("mu", x @ beta)
        pm.Deterministic("row", beta[None, :])
        pm.Deterministic("transposed", x.dimshuffle(tuple(np.argsort([1, 0]))))
        pm.Deterministic("squeezed", (x @ column.dimshuffle(0, "x")).squeeze(axis=1))
    report = export_html(model, tmp_path / "matrix.html")
    nodes = {node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]}
    assert nodes["mu"]["formula"] == "x @ beta"
    assert nodes["mu"]["formula_tree"] == {
        "op": "matmul",
        "args": [{"op": "ref", "id": nodes[name]["id"]} for name in ("x", "beta")],
    }
    assert nodes["row"]["formula_tree"]["options"] == {"order": ["x", 0]}
    assert nodes["transposed"]["formula"] == "dimshuffle(x, order=(1, 0))"
    assert nodes["transposed"]["formula_tree"]["options"] == {"order": [1, 0]}
    assert nodes["squeezed"]["formula"] == (
        "dimshuffle(x @ dimshuffle(column, order=(0, 'x')), order=(0,))"
    )


def test_student_t_scale_from_symbolic_precision(tmp_path):
    log_volatility = np.array([-1.0, 0.0, 1.0])
    with pm.Model() as model:
        volatility = pm.Data("volatility", log_volatility)
        returns = pm.StudentT("returns", nu=8, lam=pt.exp(-2 * volatility), observed=np.zeros(3))

    report = export_html(model, tmp_path / "distributions.html")
    nodes = {node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]}
    _, _, scale = nodes["returns"]["distribution"]["parameters"]
    assert scale["name"] == "sigma"
    assert scale["expression"] == "abs(exp(-2 * volatility)) ** (-0.5) * sign(exp(-2 * volatility))"
    assert "note" not in scale
    np.testing.assert_allclose(returns.owner.inputs[-1].eval(), np.exp(log_volatility))


def test_distribution_equations_preserve_singleton_batch_axes(tmp_path):
    with pm.Model() as model:
        beta = pm.Normal("beta", shape=3)
        pm.Normal("vector", mu=beta, sigma=1)
        pm.Normal("row", mu=beta[None, :], sigma=1)
        pm.Normal("observed_row", mu=beta[None, :], sigma=1, observed=[[1.0, 2.0, 3.0]])
        observations = pm.Data("observations", [[1.0, 2.0, 3.0]])
        pm.Normal("shared_row", mu=beta[None, :], sigma=1, observed=observations)

    report = export_html(model, tmp_path / "distributions.html")
    nodes = {node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]}
    vector_mean, vector_scale = nodes["vector"]["distribution"]["parameters"]
    assert vector_mean["expression"] == "beta"
    for name in ("row", "observed_row", "shared_row"):
        assert nodes[name]["shape"] == [1, 3]
        mean, scale = nodes[name]["distribution"]["parameters"]
        assert mean["expression"] == "dimshuffle(beta, order=('x', 0))"
        assert mean["tree"] == {
            "op": "dimshuffle",
            "args": [vector_mean["tree"]],
            "options": {"order": ["x", 0]},
        }
        assert scale == vector_scale


def test_distribution_equations_preserve_expanded_parameters_when_ranks_tie(tmp_path):
    with pm.Model() as model:
        beta = pm.Normal("beta", shape=3)
        scale = pm.HalfNormal("scale", shape=3)
        pm.Normal("row_scale", mu=beta, sigma=scale[None, :])
        pm.Normal("row_mean", mu=beta[None, :], sigma=scale)

    report = export_html(model, tmp_path / "distributions.html")
    nodes = {node["name"]: node for node in payload(report.read_text(encoding="utf-8"))["nodes"]}
    for name in ("row_scale", "row_mean"):
        assert nodes[name]["shape"] == [1, 3]
        for parameter, label, source in zip(
            nodes[name]["distribution"]["parameters"],
            ("mu", "sigma"),
            ("beta", "scale"),
            strict=True,
        ):
            assert parameter == {
                "name": label,
                "expression": f"dimshuffle({source}, order=('x', 0))",
                "tree": {
                    "op": "dimshuffle",
                    "args": [{"op": "ref", "id": nodes[source]["id"]}],
                    "options": {"order": ["x", 0]},
                },
            }


def test_data_clock_follows_typed_row_labels_and_export_limits(tmp_path):
    visits = ["third", "first", "second"]
    sites = ["North", "South", "West"]
    readings = np.arange(9, dtype=float).reshape(3, 3)
    with pm.Model(coords={"visit": visits, "site": sites}) as model:
        pm.Data("yearfraction", [0.75, 0.0, 0.125], dims="visit")
        level = pm.Normal("level", dims=("visit", "site"))
        pm.Normal("reading", level, 1, observed=readings, dims=("visit", "site"))
    draws = xr.Dataset(
        {"level": (("chain", "draw", "visit", "site"), readings[None, None])},
        coords={"visit": visits, "site": sites},
    )
    posterior = draws.isel(visit=[2, 0, 1], site=[2, 0, 1]).transpose(
        "chain", "site", "draw", "visit"
    )
    idata = xr.DataTree.from_dict({"prior": draws, "posterior": posterior})
    declarations = {"visit": {"data": "yearfraction", "label": "Follow-up", "unit": "years"}}

    def export(include=True, **kwargs):
        path = export_html(
            model,
            tmp_path / "clock.html",
            idata=idata,
            time_axes=declarations,
            include_observed_points=include,
            **kwargs,
        )
        report = payload(path.read_text())
        return report, {node["name"]: node for node in report["nodes"]}

    report, nodes = export()
    observed = nodes["reading"]["time_values"]
    for group in [observed, *report["draws"][nodes["level"]["id"]].values()]:
        time = group["time"]
        clock = time["choices"][time["default"]]
        assert clock["x"] == [0, 0.125, 0.75]
        assert clock["label"] == "Follow-up (years)"
        site = group["axes"][1]["labels"].index("South")
        values = [group["values"][row * 3 + site][0] for row in clock["rows"]]
        assert values == [4, 7, 1]

    bad = posterior.assign_coords(yearfraction=("visit", [0.125, 0.75, 100.0]))
    for saved in [bad, posterior.assign_coords(visit=["second", "unknown", "first"])]:
        idata["posterior"] = saved
        report, nodes = export()
        assert "time" not in report["draws"][nodes["level"]["id"]]["posterior"]

    for options in ({"include": False}, {"max_values": 0}):
        report, nodes = export(**options)
        assert all("time_values" not in node for node in nodes.values())
        assert all("time" not in group for group in report["draws"][nodes["level"]["id"]].values())
    report, nodes = export(max_draws=0)
    assert "draws" not in report
    assert "time_values" in nodes["reading"]


@pytest.mark.parametrize(
    ("clock", "settings", "error"),
    [
        ([0, 0, 1], {"visit": {"data": "clock"}}, "unique"),
        ([0, 1, np.inf], {"visit": {"data": "clock"}}, "finite"),
        ([0, 1, 2], {"other": {"data": "clock"}}, "data vector"),
        ([0, 1, 2], {"typo": {}}, "unknown"),
    ],
)
def test_invalid_time_axis_declarations(tmp_path, clock, settings, error):
    with pm.Model(coords={"visit": range(3), "other": range(3)}) as model:
        pm.Data("clock", clock, dims="visit")
    with pytest.raises(ValueError, match=rf"time_axes.*{error}"):
        export_html(model, tmp_path / "invalid.html", time_axes=settings)


def test_time_axis_priority_and_saved_metadata(tmp_path):
    dates = ["2026-03-01", "2026-02-01"]
    with pm.Model(coords={"date": dates, "year": [2026, 2027], "visit": [0.125, 0.75]}) as model:
        pm.Data("table", [[1, np.inf], [3, 4]], dims=("date", "year"))
        pm.Normal("level", dims="visit")
    dataset = xr.Dataset(
        {"level": (("chain", "draw", "visit"), [[[6, 9]]])},
        coords={"yearfraction": ("visit", [0.125, 0.75], {"axis": "T", "units": "years"})},
    )
    idata = xr.DataTree.from_dict({"posterior": dataset})

    def report(time_axes=None):
        path = export_html(
            model,
            tmp_path / "axes.html",
            include_observed_points=True,
            time_axes=time_axes,
            idata=idata,
        )
        data = payload(path.read_text())
        nodes = {node["name"]: node for node in data["nodes"]}
        table = nodes["table"]["time_values"]
        assert table["values"] == [[1], [None], [3], [4]]
        return table["time"], data["draws"][nodes["level"]["id"]]["posterior"]["time"]

    table, saved = report()
    assert table["default"] is None
    assert [(choice["axis"], choice["rows"]) for choice in table["choices"]] == [
        ("date", [1, 0]),
        ("year", [0, 1]),
    ]
    assert saved["choices"][saved["default"]]["label"] == "yearfraction (years)"
    for option in ({"date": False}, {"year": {}}):
        table, _ = report(option)
        assert table["choices"][table["default"]]["axis"] == "year"


def test_calendar_duplicates_and_unlabeled_random_walk_steps(tmp_path):
    dates = ["2026-01-01T01:00+01:00", "2026-01-01T00:00Z"]
    with pm.Model(coords={"stamp": dates}) as model:
        pm.Data("observed_data", [2, 3], dims="stamp")
        pm.GaussianRandomWalk("walk", steps=2, init_dist=pm.Normal.dist())
    idata = az.from_dict({"prior": {"walk": np.array([[[4, 5, 6]]])}})
    report = payload(
        export_html(
            model,
            tmp_path / "walk.html",
            idata=idata,
            include_observed_points=True,
        ).read_text()
    )
    nodes = {node["name"]: node for node in report["nodes"]}
    assert "time_values" not in nodes["observed_data"]
    time = report["draws"][nodes["walk"]["id"]]["prior"]["time"]
    assert time["choices"][time["default"]]["label"] == "Time step"
    assert time["choices"][time["default"]]["x"] == [0, 1, 2]


def test_time_export_preserves_finite_draws_when_some_are_missing(tmp_path):
    with pm.Model(coords={"time": [0.0, 0.5]}) as model:
        pm.Normal("level", dims="time")
    idata = az.from_dict(
        {"posterior": {"level": np.array([[[1.0, 2.0], [3.0, np.nan], [5.0, 7.0]]])}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"level": ["time"]},
    )
    report = payload(export_html(model, tmp_path / "forest.html", idata=idata).read_text())
    posterior = report["draws"][report["nodes"][0]["id"]]["posterior"]
    assert posterior["values"] == [[1, 3, 5], [2, None, 7]]
    time = posterior["time"]
    assert time["choices"][time["default"]]["x"] == [0.0, 0.5]


@pytest.mark.parametrize(
    "include,limit,changed,expected",
    [
        (False, 50, False, False),
        (True, 0, False, False),
        (True, 50, False, True),
        (True, 50, True, False),
    ],
)
def test_marked_data_clock_requires_permitted_aligned_rows(
    tmp_path, include, limit, changed, expected
):
    rows = ["a", "b", "c"]
    times = [10.25, 10.75, 11.0]
    with pm.Model(coords={"row": rows}) as model:
        pm.Data("measured_time", times, dims="row")
        pm.Normal("level", dims="row")
    saved = xr.Dataset(
        {"level": (("chain", "draw", "row"), [[[1.0, 2.0, 3.0]]])},
        coords={"row": rows, "measured_time": ("row", times, {"axis": "T"})},
    )
    idata = xr.DataTree.from_dict(
        {
            "posterior": saved,
            "constant_data": xr.Dataset({"measured_time": ("row", times)}, coords={"row": rows}),
        },
    )
    if changed:
        model.set_data("measured_time", [20.0, 30.0, 40.0])
    path = export_html(
        model,
        tmp_path / "private-clock.html",
        idata=idata,
        include_observed_points=include,
        max_values=limit,
    )
    report = payload(path.read_text())
    node = next(node for node in report["nodes"] if node["name"] == "level")
    posterior = report["draws"][node["id"]]["posterior"]
    choices = posterior.get("time", {}).get("choices", [])
    assert any(choice["x"] == times for choice in choices) is expected


def test_marked_timezone_coordinate_preserves_calendar_time(tmp_path):
    rows = ["a", "b"]
    stamps = pd.date_range("2026-01-01", periods=2, tz="Europe/Madrid").as_unit("ns")
    with pm.Model(coords={"row": rows}) as model:
        pm.Normal("level", dims="row")
    saved = xr.Dataset(
        {"level": (("chain", "draw", "row"), [[[1.0, 2.0]]])},
        coords={"row": rows, "timestamp": ("row", stamps, {"axis": "T"})},
    )
    path = export_html(
        model, tmp_path / "calendar.html", idata=xr.DataTree.from_dict({"posterior": saved})
    )
    report = payload(path.read_text())
    axes = report["draws"][report["nodes"][0]["id"]]["posterior"]["time"]
    choice = axes["choices"][axes["default"]]
    assert choice["scale"] == "date"
    assert choice["x"] == [stamp.value // 1_000_000 for stamp in stamps]
    assert choice["utc"]
    assert choice["labels"] == [str(stamp) for stamp in stamps]


def test_observed_walk_without_named_dimensions_opens_on_steps(tmp_path):
    with pm.Model() as model:
        pm.GaussianRandomWalk("reading", observed=[2.0, 5.0, 4.0], init_dist=pm.Normal.dist())
    path = export_html(model, tmp_path / "observed-walk.html", include_observed_points=True)
    recorded = payload(path.read_text())["nodes"][0]["time_values"]
    axes = recorded["time"]
    choice = axes["choices"][axes["default"]]
    assert choice["x"] == [0, 1, 2]
    assert choice["label"] == "Time step"
    assert recorded["values"] == [[2], [5], [4]]


@pytest.mark.parametrize(
    "values,dims,expected",
    [
        ([2.0, np.nan, 3.0], ("time",), [2, None, 3]),
        ([[2.0, 1.0], [np.nan, 4.0], [3.0, np.nan]], ("time", "site"), [2, 1, None, 4, 3, None]),
    ],
)
def test_time_plot_keeps_gap_in_imputed_observations(tmp_path, values, dims, expected):
    with pm.Model(
        name="survey", coords={"time": [0.0, 0.125, 0.75], "site": ["North", "South"]}
    ) as model:
        pm.Normal("reading", observed=values, dims=dims)
    path = export_html(model, tmp_path / "missing-reading.html", include_observed_points=True)
    report = payload(path.read_text())
    observed = next(node for node in report["nodes"] if node["role"] == "Observed")
    recorded = observed["time_values"]
    axes = recorded["time"]
    assert axes["choices"][axes["default"]]["x"] == [0.0, 0.125, 0.75]
    assert recorded["values"] == [[value] for value in expected]
    combined = next(node for node in report["nodes"] if node["name"] == "survey::reading")
    # Each time after the first has one observed and one missing cell in the 2D case.
    operation, parts = (
        ("restore_cell_positions", "cells") if len(dims) == 2 else ("restore_row_order", "rows")
    )
    assert combined["formula"] == (
        f"{operation}(survey::reading_observed, survey::reading_unobserved)"
    )
    assert f"Recorded {parts} come from survey::reading_observed" in combined["formula_note"]
    assert f"Missing {parts} come from survey::reading_unobserved" in combined["formula_note"]


def test_solver_grid_requires_matching_declared_state_labels(tmp_path):
    visits = ["baseline", "early", "late"]
    solver = DifferentialEquation(
        lambda y, t, p: p[0] * y, [0.0, 0.125, 0.75], n_states=2, n_theta=1
    )
    with pm.Model(coords={"visit": visits, "species": ["Hare", "Lynx"]}) as model:
        rate = pm.Normal("rate")
        pm.Deterministic("trajectory", solver([1.0, 2.0], [rate]), dims=("visit", "species"))
    draws = az.from_dict(
        {"posterior": {"trajectory": np.array([[[[2, 4], [3, 5], [4, 6]]]])}},
        coords={"visit": visits, "species": ["Lynx", "Otter"]},
        dims={"trajectory": ["visit", "species"]},
    )
    path = export_html(model, tmp_path / "mismatched-states.html", idata=draws)
    report = payload(path.read_text())
    node = next(node for node in report["nodes"] if node["name"] == "trajectory")
    posterior = report["draws"][node["id"]]["posterior"]
    assert posterior["axes"][1]["labels"] == ["Lynx", "Otter"]
    assert "time" not in posterior


@pytest.mark.parametrize(
    ("base", "reading_name", "forecast_name"),
    [
        (pt.zeros, "reading", "forecast"),
        (pt.empty, "reading", "forecast"),
        (pt.empty, "projection_observed", "projection_unobserved"),
    ],
    ids=["zero-filled", "empty", "manual-component-names"],
)
def test_observed_times_survive_use_in_an_unrelated_masked_deterministic(
    tmp_path, base, reading_name, forecast_name
):
    with pm.Model(coords={"time": [4, 8], "year": [1900, 1910, 1920]}) as model:
        reading = pm.Normal(reading_name, observed=[12.0, 14.0], dims="time")
        forecast = pm.Normal(forecast_name, shape=1)
        measured = np.array([True, False, True])
        combined = pt.set_subtensor(base((3,))[~measured], forecast)
        pm.Deterministic("projection", pt.set_subtensor(combined[measured], reading), dims="year")
    path = export_html(model, tmp_path / "projection.html", include_observed_points=True)
    nodes = {node["name"]: node for node in payload(path.read_text())["nodes"]}
    assert nodes["projection"]["formula"] is None
    assert "AdvancedIncSubtensor" in nodes["projection"]["formula_note"]
    node = nodes[reading_name]
    recorded = node["time_values"]
    time = recorded["time"]
    assert time["choices"][time["default"]]["x"] == [4, 8]
    assert recorded["values"] == [[12], [14]]


@pytest.mark.parametrize("kind", ["overlapping_masks", "increment"])
def test_indexed_writes_do_not_claim_imputation_without_exact_reconstruction(tmp_path, kind):
    with pm.Model() as model:
        present = np.array([True, False, True, False])
        missing = np.roll(~present, 1) if kind == "overlapping_masks" else ~present
        recorded = pm.Normal("recorded", observed=[8.0, 4.0])
        withheld = pm.Normal("withheld", shape=2)
        partial = pt.set_subtensor(pt.empty((4,))[missing], withheld)
        write = pt.inc_subtensor if kind == "increment" else pt.set_subtensor
        pm.Deterministic("result", write(partial[present], recorded))
    report = payload(export_html(model, tmp_path / "result.html").read_text())
    result = next(node for node in report["nodes"] if node["name"] == "result")
    assert result["formula"] is None
    assert "AdvancedIncSubtensor" in result["formula_note"]


@pytest.mark.parametrize(
    ("time_axes", "axis_label"),
    [(None, "followup (years)"), ({"step": {"label": "Follow-up"}}, "Follow-up (years)")],
)
def test_walk_uses_marked_saved_times_before_ordinal_fallback(tmp_path, time_axes, axis_label):
    with pm.Model() as model:
        model.add_coord("step", length=3)
        pm.GaussianRandomWalk("level", dims="step", init_dist=pm.Normal.dist())
    saved = xr.Dataset(
        {"level": (("chain", "draw", "step"), [[[4.0, 2.0, 3.0]]])},
        coords={"followup": ("step", [0.75, 0.0, 0.125], {"axis": "T", "units": "years"})},
    )
    path = export_html(
        model,
        tmp_path / "walk-clock.html",
        idata=xr.DataTree.from_dict({"prior": saved}),
        time_axes=time_axes,
    )
    report = payload(path.read_text())
    group = report["draws"][report["nodes"][0]["id"]]["prior"]
    time = group["time"]
    choice = time["choices"][time["default"]]
    assert choice["x"] == [0.0, 0.125, 0.75]
    assert choice["label"] == axis_label
    assert [group["values"][row][0] for row in choice["rows"]] == [2.0, 3.0, 4.0]
