import json
import re

import arviz as az
import numpy as np
import pymc as pm
import pytest
import xarray as xr

from pymc_visualizer import export_html


def report_data(model, tmp_path, **options):
    path = export_html(model, tmp_path / "model.html", **options)
    report = path.read_text(encoding="utf-8")
    payload = re.search(r'<script id="model-data" type="application/json">(.*?)</script>', report)
    data = json.loads(payload[1])
    ids = {node["name"]: node["id"] for node in data["nodes"]}
    return report, data["relationships"], ids


def target(relationships, ids, name):
    return relationships["targets"][ids[name]][0]


def plot(relationships, ids, name):
    return relationships["plots"][target(relationships, ids, name)["plot"]]


def test_scalar_functions_use_joint_draws_recompute_dependencies_and_share_grids(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [0.0, 1.0, 2.0])
        a = pm.Normal("a")
        b = pm.Normal("b")
        slope = pm.Deterministic("slope", b * x)
        mu = pm.Deterministic("mu", a + slope)
        pm.Normal("named", mu=mu, observed=[0.0, 1.0, 2.0])
        pm.Normal("inline", mu=a + b * x, observed=[0.0, 1.0, 2.0])
        pm.Deterministic("fixed", pm.math.log(x - 1))
        pm.Deterministic("unsupported", x.reshape((3, 1)))
        pm.Deterministic("sum_over_rows", x.sum())

    posterior = xr.Dataset(
        {
            "a": (("chain", "draw"), [[1.0, 5.0], [9.0, 13.0]]),
            "b": (("draw", "chain"), [[2.0, 6.0], [4.0, 8.0]]),
            "mu": (("chain", "draw", "mu_dim_0"), np.zeros((2, 2, 3))),
        },
        coords={"chain": [10, 4], "draw": [8, 2]},
    )
    prior = xr.Dataset({"a": (("chain", "draw"), [[20.0]]), "b": (("chain", "draw"), [[-3.0]])})
    idata = az.InferenceData(posterior=posterior, prior=prior)
    report, relationship, ids = report_data(model, tmp_path, idata=idata, max_draws=2)
    assert "plotly.js (strict" not in report
    result = plot(relationship, ids, "mu")
    assert result is plot(relationship, ids, "named")
    assert result["axes"][0]["label"] == "x"
    assert len(result["axes"][0]["values"]) == 81
    assert list(result["sources"]) == ["posterior", "prior"]
    posterior_curves = np.asarray(result["sources"]["posterior"]["values"])[:, 0]
    np.testing.assert_allclose(posterior_curves[:, [0, -1]], [[1, 5], [13, 29]])
    np.testing.assert_array_equal(
        posterior_curves,
        np.asarray(plot(relationship, ids, "inline")["sources"]["posterior"]["values"])[:, 0],
    )
    assert result["sources"]["prior"]["values"][0][0][-1] == 14
    fixed = plot(relationship, ids, "fixed")["sources"]["model"]["values"][0][0]
    assert fixed[40] is None
    assert fixed[-1] == 0
    assert "sum" in target(relationship, ids, "sum_over_rows")["note"]

    _, omitted, ids = report_data(model, tmp_path, idata=idata, max_draws=0)
    assert plot(omitted, ids, "mu")["note"] == (
        "This report was exported without samples. To see the plot, "
        "export again with samples and set max_draws above 0."
    )
    assert plot(omitted, ids, "fixed")["sources"]["model"]["values"][0][0] == fixed
    _, missing, ids = report_data(model, tmp_path, idata=az.InferenceData(prior=prior[["a"]]))
    assert plot(missing, ids, "mu")["note"] == (
        "This plot needs sampled values for b. "
        "Export the report again with samples from the prior or from a fitted model."
    )


def test_matrix_surfaces_align_feature_coordinates_and_share_override(tmp_path):
    with pm.Model(coords={"row": [10, 20, 30], "feature": ["length", "width"]}) as model:
        x = pm.Data("x", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dims=("row", "feature"))
        beta = pm.Normal("beta", dims="feature")
        alpha = pm.Normal("alpha")
        mu = pm.Deterministic("mu", alpha + x @ beta, dims="row")
        pm.Normal("y", mu, observed=[0.0, 1.0, 2.0], dims="row")
    idata = az.from_dict(
        posterior={"beta": [[[2.0, 1.0], [4.0, 3.0]]], "alpha": [[1.0, 2.0]]},
        coords={"feature": ["width", "length"]},
        dims={"beta": ["feature"]},
    )
    report, relationships, ids = report_data(model, tmp_path, idata=idata)
    assert "plotly.js (strict" in report
    result = plot(relationships, ids, "mu")
    assert result is plot(relationships, ids, "y")
    assert [axis["label"] for axis in result["axes"]] == ["length", "width"]
    assert all(len(axis["values"]) == 25 for axis in result["axes"])
    surfaces = result["sources"]["posterior"]["values"]
    assert [surface[0][0][0] for surface in surfaces] == [6.0, 13.0]
    assert [surface[0][-1][-1] for surface in surfaces] == [18.0, 41.0]

    options = {
        "mu": {
            "axes": [{"variable": "x", "feature": "width", "range": [0.0, 2.0]}],
            "fixed": {("x", "length"): 3.0, "alpha": 0.0},
        },
    }
    _, relationships, ids = report_data(
        model, tmp_path, idata=idata, max_values=0, relationships=options
    )
    result = plot(relationships, ids, "mu")
    assert result is plot(relationships, ids, "y")
    assert result["fixed"] == {"alpha": 0.0, "x[length]": 3.0}
    assert [draw[0][-1] for draw in result["sources"]["posterior"]["values"]] == [7.0, 17.0]


def test_grouped_logit_and_verified_predictive_rows(tmp_path):
    row = ["z", "a", "m"]
    x_data = [-2.0, 2.0, 2.0]
    group_data = [0, 0, 1]
    with pm.Model(coords={"row": row, "site": ["north", "south"]}) as model:
        x = pm.Data("x", x_data, dims="row")
        group = pm.Data("group", group_data, dims="row")
        intercept = pm.Normal("intercept", dims="site")
        adds_one = pm.Deterministic("offset", intercept + 1, dims="site")
        slope = pm.Normal("slope")
        eta = pm.Deterministic("log_odds", adds_one[group] + slope * x, dims="row")
        p = pm.Deterministic("p", pm.math.sigmoid(eta), dims="row")
        pm.Bernoulli("y", p=p, observed=[0, 0, 1], dims="row")
    with_coords = {"row": row, "site": ["south", "north"]}
    idata = az.from_dict(
        posterior={"intercept": [[[1.0, -1.0], [-1.0, -3.0]]], "slope": [[1.0, -1.0]]},
        posterior_predictive={"y": [[[0, 1, 0], [1, 0, 1], [1, 1, 1]]]},
        constant_data={"x": x_data, "group": group_data},
        coords=with_coords,
        dims={"x": ["row"], "group": ["row"], "y": ["row"], "intercept": ["site"]},
    )
    _, hidden, ids = report_data(model, tmp_path, idata=idata)
    assert "predictive" not in target(hidden, ids, "y")
    _, relationships, ids = report_data(
        model, tmp_path, idata=idata, max_draws=2, include_predictive=True
    )
    probabilities = plot(relationships, ids, "p")
    assert probabilities is plot(relationships, ids, "y")
    assert probabilities["groups"] == {"label": "group", "values": ["north", "south"]}
    np.testing.assert_allclose(
        [draw[1][-1] for draw in probabilities["sources"]["posterior"]["values"]],
        [1 / (1 + np.exp(-4)), 1 / (1 + np.exp(2))],
    )
    layer = target(relationships, ids, "y")["predictive"]["posterior"]
    assert (layer["retained"], layer["total"]) == (2, 3)
    assert layer["rows"] == [
        {"x": [-2.0], "group": 0, "value": 0.5},
        {"x": [2.0], "group": 0, "value": 1.0},
        {"x": [2.0], "group": 1, "value": 0.5},
    ]
    pm.set_data({"x": [0.0, 1.0, 2.0]}, model=model)
    _, changed, ids = report_data(model, tmp_path, idata=idata, include_predictive=True)
    assert "predictive" not in target(changed, ids, "y")

    _, private, ids = report_data(
        model,
        tmp_path,
        idata=idata,
        max_values=0,
        include_predictive=True,
        relationships={"p": {"axes": [{"variable": "x", "range": [-1, 1]}]}},
    )
    assert "predictive" not in target(private, ids, "y")
    assert plot(private, ids, "y")["axes"][0]["values"][0] == -1


def test_relationship_overrides_validate_domains_and_slice_inputs(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [0.0, 1.0, 2.0])
        z = pm.Data("z", [2.0, 3.0, 4.0])
        w = pm.Data("w", [5.0, 6.0, 7.0])
        parameter = pm.Normal("parameter")
        pm.Deterministic("f", x * z + w)
        pm.Deterministic("g", parameter**2)
    _, relationships, ids = report_data(model, tmp_path)
    assert "one or two predictor axes" in target(relationships, ids, "f")["note"]
    _, private, ids = report_data(model, tmp_path, max_values=0)
    assert "one or two predictor axes" in target(private, ids, "f")["note"]
    options = {
        "f": {
            "axes": [{"variable": "x", "range": [-2, 2]}],
            "fixed": {"z": 3, "w": 5},
        },
        "g": {"axes": [{"variable": "parameter", "range": [-2, 2]}]},
    }
    _, relationships, ids = report_data(model, tmp_path, max_values=0, relationships=options)
    for name, lo, hi in (("f", -1, 11), ("g", 4, 4)):
        curve = plot(relationships, ids, name)["sources"]["model"]["values"][0][0]
        np.testing.assert_allclose([curve[0], curve[-1]], [lo, hi])
    with pytest.raises(ValueError, match="finite"):
        options["g"]["axes"][0]["range"] = [0, np.inf]
        report_data(model, tmp_path, relationships=options)


def test_predictive_intervals_require_matching_observation_labels(tmp_path):
    with pm.Model(coords={"row": ["a", "b"]}) as model:
        x = pm.Data("x", [0.0, 1.0], dims="row")
        pm.Normal("y", mu=x**2, sigma=1, observed=[0.0, 1.0], dims="row")
    idata = az.from_dict(
        prior_predictive={"y": [[[0.0, 2.0], [1.0, 3.0], [4.0, 6.0]]]},
        constant_data={"x": [0.0, 1.0]},
        coords={"row": ["a", "b"]},
        dims={"x": ["row"], "y": ["row"]},
    )
    _, relationships, ids = report_data(
        model, tmp_path, idata=idata, max_draws=2, include_predictive=True
    )
    layer = target(relationships, ids, "y")["predictive"]["prior"]
    assert layer["retained"] == 2
    assert layer["rows"][0] == {
        "x": [0.0],
        "group": 0,
        "value": 2.0,
        "lower": 0.2,
        "upper": 3.8,
    }
    idata.prior_predictive = idata.prior_predictive.isel(row=[1, 0])
    _, relationships, ids = report_data(model, tmp_path, idata=idata, include_predictive=True)
    assert "predictive" not in target(relationships, ids, "y")


def test_predictive_intervals_match_likelihood_data_and_fixed_inputs(tmp_path):
    with pm.Model(coords={"row": ["a", "b"]}) as model:
        x = pm.Data("x", [0.0, 1.0], dims="row")
        sd = pm.Data("sd", [1.0, 1.0], dims="row")
        offset = pm.Data("offset", 1.0)
        b = pm.Normal("b")
        scale = pm.Deterministic("scale", sd * 2, dims="row")
        pm.Normal("y", mu=x + b + offset, sigma=scale, observed=[0.0, 1.0], dims="row")
    idata = az.from_dict(
        posterior={"b": [[100.0, 0.0]]},
        posterior_predictive={"y": [[[1.0, 3.0]]]},
        constant_data={"x": [0.0, 1.0], "sd": [1.0, 1.0], "offset": 1.0},
        coords={"row": ["a", "b"]},
        dims={"x": ["row"], "sd": ["row"], "y": ["row"]},
    )
    idata.posterior = idata.posterior.assign_coords(draw=[3, 5])
    idata.posterior_predictive = idata.posterior_predictive.assign_coords(draw=[5])
    settings = {("y", "mu"): {"fixed": {"b": 0.0}}}
    _, relationships, ids = report_data(
        model, tmp_path, idata=idata, include_predictive=True, relationships=settings
    )
    assert "predictive" in target(relationships, ids, "y")

    settings[("y", "mu")]["fixed"]["b"] = 100.0
    _, relationships, ids = report_data(
        model, tmp_path, idata=idata, include_predictive=True, relationships=settings
    )
    assert "predictive" not in target(relationships, ids, "y")

    settings[("y", "mu")]["fixed"] = {"b": 0.0, "offset": 2.0}
    _, relationships, ids = report_data(
        model, tmp_path, idata=idata, include_predictive=True, relationships=settings
    )
    assert "predictive" not in target(relationships, ids, "y")

    pm.set_data({"sd": [100.0, 100.0]}, model=model)
    _, relationships, ids = report_data(model, tmp_path, idata=idata, include_predictive=True)
    assert "predictive" not in target(relationships, ids, "y")


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_nonfinite_scalar_data_keeps_the_rest_of_the_report(tmp_path, value):
    with pm.Model() as model:
        x = pm.Data("x", [0.0, 1.0])
        offset = pm.Data("offset", value)
        pm.Deterministic("mu", x + offset)
        pm.Deterministic("squared", x**2)
    _, relationships, ids = report_data(model, tmp_path)
    assert target(relationships, ids, "mu")["note"] == (
        "offset needs a finite value to draw this plot."
    )
    assert plot(relationships, ids, "squared")["sources"]["model"]["values"][0][0][-1] == 1
    _, relationships, ids = report_data(
        model, tmp_path, relationships={"mu": {"axes": [{"variable": "x"}]}}
    )
    assert target(relationships, ids, "mu")["note"] == (
        "offset needs a finite value to draw this plot."
    )


def test_two_predictors_can_form_a_probability_surface(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [-2.0, 0.0, 2.0])
        z = pm.Data("z", [-1.0, 0.0, 1.0])
        pm.Deterministic("p", pm.math.sigmoid(x * z))
    _, relationships, ids = report_data(model, tmp_path)
    result = plot(relationships, ids, "p")
    values = result["sources"]["model"]["values"][0][0]
    np.testing.assert_allclose(values[0][::24], [1 / (1 + np.exp(-2)), 1 / (1 + np.exp(2))])
    np.testing.assert_array_equal(values[12], [0.5] * 25)
