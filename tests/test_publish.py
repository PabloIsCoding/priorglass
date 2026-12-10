"""Public sharing controls protect both direct values and copies used by other views."""

import json

import arviz as az
import numpy as np
import pymc as pm
import pytest

import pymc_visualizer
from tests.test_export import payload


def test_structure_only_keeps_graph_without_literal_inputs(tmp_path):
    locations = np.array([970012.125, 870013.375])
    with pm.Model(coords={"row": ["secret-first-row", "secret-second-row"]}) as model:
        baseline = pm.Data("baseline", [730012.25, 830012.75], dims="row")
        pm.Normal("root", 0, 1)
        level = pm.Normal("level", locations, 1, dims="row")
        pm.Deterministic("adjusted", baseline + level, dims="row")
    path = pymc_visualizer.export_html(model, tmp_path / "structure.html", publish={})
    report = payload(path.read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    assert set(nodes) == {"baseline", "root", "level", "adjusted"}
    assert nodes["adjusted"]["shape"] == [2]
    assert "baseline" in nodes["adjusted"]["formula"]
    assert nodes["root"]["chart"]
    assert not nodes["level"].get("chart")
    assert all(not node.get("summary") for node in nodes.values())
    serialized = json.dumps(report)
    for private in [*locations, 730012.25, 830012.75, "secret-first-row", "secret-second-row"]:
        assert str(private) not in serialized


def test_selected_saved_deterministic_needs_no_coefficient_draws(tmp_path):
    dates = np.array(["2041-07-12", "2044-08-19"], dtype="datetime64[D]")
    with pm.Model(coords={"time": dates}) as model:
        x = pm.Data("x", [3.0, 5.0], dims="time")
        slope = pm.Normal("slope")
        pm.Deterministic("mu", slope * x, dims="time")
    idata = az.from_dict(
        {"posterior": {"slope": np.array([[713213.625]]), "mu": np.array([[[5.0, 3.0]]])}},
        coords={"time": dates[::-1]},
        dims={"mu": ["time"]},
    )
    path = pymc_visualizer.export_html(
        model, tmp_path / "selected.html", idata=idata, publish={"rows": ["x"], "posterior": ["mu"]}
    )
    report = payload(path.read_text())
    ids = {node["name"]: node["id"] for node in report["nodes"]}
    assert set(report["draws"]) == {ids["mu"]}
    values = report["draws"][ids["mu"]]["posterior"]["values"]
    assert sorted(values) == [[3.0], [5.0]]
    plots = report.get("relationships", {}).get("plots", {})
    assert all("posterior" not in plot["sources"] for plot in plots.values())
    serialized = json.dumps(report)
    for private in ["2041-07-12", "2044-08-19", "713213.625"]:
        assert private not in serialized


@pytest.mark.parametrize("with_locations", [False, True])
def test_predictive_overlay_requires_the_recorded_predictor_locations(tmp_path, with_locations):
    locations = np.array([62418.375, 83527.125])
    with pm.Model(coords={"row": ["private-west", "private-east"]}) as model:
        x = pm.Data("x", locations, dims="row")
        pm.Normal("y", mu=x**2, sigma=1, observed=[789123.25, 678912.75], dims="row")
    idata = az.from_dict(
        {
            "prior_predictive": {"y": np.array([[[12345.25, 23456.75]]])},
            "constant_data": {"x": locations},
        },
        coords={"row": list(model.coords["row"])},
        dims={"x": ["row"], "y": ["row"]},
    )
    selection = {"prior_predictive": ["y"], "rows": ["x"] if with_locations else []}
    path = pymc_visualizer.export_html(
        model, tmp_path / "overlay.html", idata=idata, publish=selection
    )
    report = payload(path.read_text())
    serialized = json.dumps(report)
    for private in ["private-west", "private-east", "789123.25", "678912.75"]:
        assert private not in serialized
    y = next(node for node in report["nodes"] if node["name"] == "y")
    targets = report.get("relationships", {}).get("targets", {}).get(y["id"], [])
    layers = [entry["predictive"]["prior"] for entry in targets if entry.get("predictive")]
    if with_locations:
        assert len(layers) == 1
        assert [(row["x"], row["value"]) for row in layers[0]["rows"]] == [
            ([locations[0]], 12345.25),
            ([locations[1]], 23456.75),
        ]
    else:
        assert not layers
        for private in [*locations, 12345.25, 23456.75]:
            assert str(private) not in serialized


@pytest.mark.parametrize(
    "options",
    [
        {"publish": {"summaries": ["intercept"]}},
        {"publish": {"rows": ["study::intercept"]}},
        {"publish": {"typo": []}},
        {"publish": {"coordinate_labels": ["missing"]}},
        {"publish": {}, "include_observed_points": True},
        {"publish": {}, "include_predictive": True},
    ],
)
def test_invalid_publication_keeps_existing_destination(tmp_path, options):
    with pm.Model(name="study") as model:
        pm.Normal("intercept")
    path = tmp_path / "existing.html"
    path.write_bytes(b"previous contents")
    with pytest.raises(ValueError) as error:
        pymc_visualizer.export_html(model, path, **options)
    if "include_observed_points" in options:
        assert "rows" in str(error.value)
    if "include_predictive" in options:
        assert "predictive" in str(error.value)
    assert path.read_bytes() == b"previous contents"


def test_preview_is_available_without_a_destination(tmp_path, monkeypatch):
    with pm.Model() as model:
        pm.Normal("alpha")
    monkeypatch.chdir(tmp_path)
    assert pymc_visualizer.preview_export(model, publish={})
    assert not list(tmp_path.iterdir())


def test_publication_preview_matches_large_draw_payload_and_exact_bytes(tmp_path):
    size = 2000
    with pm.Model(coords={"county": [f"private-{i}" for i in range(size)]}) as model:
        pm.Normal("wide", dims="county")
        pm.Normal("scalar")
    idata = az.from_dict(
        {
            "posterior": {
                "wide": np.arange(600_000, 610_000).reshape(1, 5, size),
                "scalar": np.array([[0.5, 0.125, -0.5, 0.25, 0.375]]),
            }
        },
        coords={"county": list(model.coords["county"])},
        dims={"wide": ["county"]},
    )
    outcomes = []
    for names in (["wide", "scalar"], ["scalar"]):
        selection = {"posterior": names}
        inventory = pymc_visualizer.preview_export(
            model, idata=idata, publish=selection, max_draws=3
        )
        path = pymc_visualizer.export_html(
            model, tmp_path / f"{len(names)}.html", idata=idata, publish=selection, max_draws=3
        )
        assert inventory["html_bytes"] == path.stat().st_size
        report = payload(path.read_text())
        nodes = {node["name"]: node["id"] for node in report["nodes"]}
        outcomes.append(
            (path.stat().st_size, report["draws"][nodes["scalar"]]["posterior"]["values"])
        )
        if "wide" in names:
            matrix = report["draws"][nodes["wide"]]["posterior"]["values"]
            assert len(matrix) == size
            assert (
                inventory["variables"]["wide"]["draws"]["posterior"]["sample_entries"]
                == sum(len(row) for row in matrix)
                == size * 3
            )
        else:
            assert nodes["wide"] not in report["draws"]
            assert "draws" not in inventory["variables"]["wide"]
            assert "600000" not in json.dumps(report)
    (wide_bytes, wide_scalar), (only_scalar_bytes, only_scalar) = outcomes
    print(f"2,000-coordinate comparison: {wide_bytes:,} bytes vs {only_scalar_bytes:,} bytes")
    assert wide_bytes > only_scalar_bytes
    assert wide_scalar == only_scalar == [[0.5, -0.5, 0.375]]


def test_selective_recorded_values_and_global_zero_limits(tmp_path):
    with pm.Model(coords={"time": ["2041-07-12", "2044-08-19", "2044-08-21"]}) as model:
        x = pm.Data("x", [7.0, 9.0, 1234.125], dims="time")
        level = pm.Normal("level")
        pm.Normal("y", level + x, observed=[765.125, 15.0, 10.0], dims="time")
    idata = az.from_dict({"posterior": {"level": np.array([[123.75, 567.25]])}})
    selection = {"rows": ["x"], "summaries": ["y"], "posterior": ["level"]}
    path = pymc_visualizer.export_html(
        model, tmp_path / "short.html", idata=idata, publish=selection, max_values=2, max_draws=1
    )
    report = payload(path.read_text())
    nodes = {node["name"]: node for node in report["nodes"]}
    assert nodes["x"]["recorded_values"] == {"values": [7.0, 9.0], "total": 3}
    assert "time_values" not in nodes["x"]
    assert nodes["y"]["summary"]["stats"]["count"] == 3
    assert "recorded_values" not in nodes["y"]
    assert not report.get("relationships")
    assert "1234.125" not in json.dumps(report)

    options = dict(idata=idata, publish=selection, max_values=0, max_draws=0)
    path = pymc_visualizer.export_html(model, tmp_path / "zero.html", **options)
    report = payload(path.read_text())
    assert not report.get("draws")
    assert not report.get("relationships")
    assert all(not node["summary"] and "recorded_values" not in node for node in report["nodes"])
    preview = pymc_visualizer.preview_export(model, **options)
    for name, layer in (("x", "rows"), ("y", "summaries"), ("level", "posterior")):
        assert preview["variables"][name]["unavailable"] == [layer]


def test_custom_prior_cannot_embed_a_withheld_input_captured_by_its_callbacks(tmp_path):
    with pm.Model() as model:
        private = pm.Data("private", [75123.125, 7.625])
        center = private[0]
        pm.CustomDist(
            "custom",
            logp=lambda value: pm.logp(pm.Normal.dist(center, 1), value),
            support_point=lambda rv, size: center,
        )
    for selection in ({}, {"summaries": ["private"]}):
        report = payload(
            pymc_visualizer.export_html(
                model, tmp_path / "custom.html", publish=selection
            ).read_text()
        )
        custom = next(node for node in report["nodes"] if node["name"] == "custom")
        assert custom["distribution"]
        assert not custom.get("chart")
        if not selection:
            assert "75123.125" not in json.dumps(report)


def test_group_links_use_the_original_coordinates_before_concealing_labels(tmp_path):
    coords = {"county": ["North", "South"], "zone": ["South", "North"], "term": ["a", "b"]}
    with pm.Model(coords=coords) as model:
        index = pm.Data("group_index", [1, 0, 1])
        x = pm.Data("x", [0.0, 1.0, 2.0])
        baseline = pm.Normal("baseline", dims="county")
        adjustments = pm.Normal("adjustments", dims=("zone", "term"))
        pm.Deterministic("county_curve", baseline[index] + x)
        pm.Deterministic("zone_curve", adjustments[index, 0] + x)
    idata = az.from_dict(
        {
            "posterior": {
                "baseline": np.arange(4).reshape(1, 2, 2),
                "adjustments": np.arange(8).reshape(1, 2, 2, 2),
            }
        },
        dims={"baseline": ["county"], "adjustments": ["zone", "term"]},
        coords=coords,
    )
    selection = {
        "rows": ["group_index", "x"],
        "summaries": ["group_index"],
        "posterior": ["baseline", "adjustments"],
    }
    report = payload(
        pymc_visualizer.export_html(
            model, tmp_path / "groups.html", idata=idata, publish=selection
        ).read_text()
    )
    ids = {node["name"]: node["id"] for node in report["nodes"]}
    relationships = report["relationships"]
    for name in ("county_curve", "zone_curve"):
        target = relationships["targets"][ids[name]][0]
        plot = relationships["plots"][target["plot"]]
        assert plot["sources"]["posterior"]
        if name == "county_curve":
            assert plot["group_input"] == ids["group_index"]
        else:
            assert "group_input" not in plot


def test_default_preview_inventories_model_only_category_labels(tmp_path):
    labels = ["private-oak", "private-ash"]
    with pm.Model(coords={"species": labels}) as model:
        pm.Multinomial("counts", n=5, p=[0.6, 0.4], observed=[3, 2], dims="species")
    report = payload(pymc_visualizer.export_html(model, tmp_path / "counts.html").read_text())
    assert report["nodes"][0]["summary"]["category_totals"]["labels"] == labels
    inventory = pymc_visualizer.preview_export(model)
    assert inventory["coordinate_labels"] == {"species": 2}
    assert inventory["variables"]["counts"]["coordinate_labels"] == {"species": 2}


def test_default_preview_inventories_model_probability_axes_without_draws(tmp_path):
    with pm.Model(coords={"group": ["Aster", "Birch"]}) as model:
        pm.Normal("location", mu=[0.0, 5.0], dims="group")
    report = payload(pymc_visualizer.export_html(model, tmp_path / "model.html").read_text())
    assert report["nodes"][0]["chart"]["axes"][0]["labels"] == ["Aster", "Birch"]
    inventory = pymc_visualizer.preview_export(model)
    assert inventory["variables"]["location"]["model_prior"] == {"curves": 2}
    assert inventory["variables"]["location"]["coordinate_labels"] == {"group": 2}
    assert inventory["coordinate_labels"] == {"group": 2}
