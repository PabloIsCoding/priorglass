import json
import re

import arviz as az
import numpy as np
import pymc as pm
import pytest
import xarray as xr

from pymc_visualizer import export_html


def payload(report):
    match = re.search(
        r'<script id="model-data" type="application/json">(.*?)</script>', report, re.S
    )
    return json.loads(match[1])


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
    idata = az.InferenceData(posterior=posterior, prior=prior)

    plain = payload(export_html(model, tmp_path / "plain.html").read_text(encoding="utf-8"))
    html = export_html(model, tmp_path / "fit.html", idata=idata, max_draws=3).read_text(
        encoding="utf-8"
    )
    assert "<length>" not in html
    fitted = payload(html)
    draws = fitted.pop("draws")
    assert fitted == plain
    ids = {node["name"]: node["id"] for node in fitted["nodes"]}
    assert draws[ids["beta"]]["posterior"] == {
        "total": 6,
        "axes": [
            {"name": "site", "labels": ["a", "b"]},
            {"name": "feature", "labels": ["width", "<length>"]},
        ],
        "values": [[0.0, 8.0, 20.0], [None, 10.0, 22.0], [1.0, 9.0, 21.0], [3.0, 11.0, 23.0]],
    }
    assert draws[ids["scalar"]] == {"prior": {"total": 2, "axes": [], "values": [[1.0, 2.0]]}}

    omitted = export_html(model, tmp_path / "omit.html", idata=idata, max_draws=0)
    assert payload(omitted.read_text(encoding="utf-8")) == plain
    with pytest.raises(ValueError, match="max_draws must be nonnegative"):
        export_html(model, tmp_path / "invalid.html", idata=idata, max_draws=-1)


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
            {"name": "mu", "expression": "mu"},
            {"name": "sigma", "expression": "sigma"},
        ],
    }
    assert nodes["y"]["chart"] is None
    assert not re.search(r"<script[^>]+src=", report[: report.index('<script id="model-data"')])


def test_export_handles_literal_labels_and_unsupported_formulas(tmp_path):
    unusual = "<img src=x>"
    with pm.Model() as model:
        x = pm.Data(unusual, [1.0, 2.0, 3.0])
        first = pm.Deterministic("a:b", x.sum())
        pm.Deterministic("a&b", first + 1)

    report = export_html(model, tmp_path / "model.html", max_values=0).read_text(encoding="utf-8")
    assert unusual not in report
    data = payload(report)
    nodes = {node["name"]: node for node in data["nodes"]}
    assert nodes[unusual]["summary"] is None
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
    prior = az.from_dict(prior={"beta": np.zeros((1, 3, 2))}, dims={"beta": ["feature"]})
    plain = payload(export_html(model, tmp_path / "plain.html").read_text())
    fitted = payload(export_html(model, tmp_path / "fit.html", idata=prior).read_text())
    nodes = {node["name"]: node for node in plain["nodes"]}
    assert fitted["nodes"] == plain["nodes"]
    assert fitted["draws"][nodes["beta"]["id"]]["prior"]["total"] == 3
    normal = nodes["beta"]["chart"]
    assert normal == nodes["scalar"]["chart"]
    assert normal["kind"] == "density"
    np.testing.assert_allclose(
        normal["y"], np.exp(-np.square(normal["x"]) / 2) / np.sqrt(2 * np.pi)
    )
    for name in ("scaled", "correlated"):
        chart = nodes[name]["chart"]
        assert chart["axes"] == [{"name": "feature", "labels": ["length", "width"]}]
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
