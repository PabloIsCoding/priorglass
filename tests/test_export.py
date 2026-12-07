import json
import re

import pymc as pm
import pytest

from pymc_visualizer import export_html


def payload(report):
    match = re.search(
        r'<script id="model-data" type="application/json">(.*?)</script>', report, re.S
    )
    return json.loads(match[1])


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
    assert nodes["y"]["preview"] == [0.1, 0.8]
    assert nodes["y"]["value_count"] == 3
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
    assert nodes[unusual]["preview"] == []
    assert nodes["a:b"]["id"] != nodes["a&b"]["id"]
    assert nodes["a:b"]["formula"] is None
    assert len(data["edges"]) == 2
    with pytest.raises(ValueError, match="nonnegative"):
        export_html(model, tmp_path / "invalid.html", max_values=-1)


def test_observed_preview_reads_the_current_data_container(tmp_path):
    with pm.Model() as model:
        response = pm.Data("response", [1, 2, 3])
        pm.Normal("y", observed=response)
    model.set_data("response", [4, 5])

    report = export_html(model, tmp_path / "model.html").read_text(encoding="utf-8")
    data = payload(report)
    observed = next(node for node in data["nodes"] if node["name"] == "y")
    assert observed["preview"] == [4.0, 5.0]
    assert observed["shape"] == [2]
    assert observed["value_count"] == 2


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
