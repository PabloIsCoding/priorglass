import json
import re
from datetime import date, datetime

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

from pymc_visualizer import export_html


def report_payload(report):
    payload = re.search(r'<script id="model-data" type="application/json">(.*?)</script>', report)
    return json.loads(payload[1])


def report_data(model, tmp_path, **options):
    path = export_html(model, tmp_path / "model.html", **options)
    report = path.read_text(encoding="utf-8")
    data = report_payload(report)
    ids = {node["name"]: node["id"] for node in data["nodes"]}
    return report, data["relationships"], ids


def target(relationships, ids, name):
    return relationships["targets"][ids[name]][0]


def plot(relationships, ids, name):
    return relationships["plots"][target(relationships, ids, name)["plot"]]


def test_sampled_datatree_matches_coordinate_curves_and_predictive_intervals(tmp_path):
    sites = ["West", "East"]
    row_sites = [1, 0, 0, 1]
    x_values = [1.0, -1.0, 1.0, -1.0]
    readings = [3.0, -2.0, 1.0, -1.0]
    with pm.Model(coords={"site": sites, "row": ["C", "A", "B", "D"]}) as model:
        group = pm.Data("group", row_sites, dims="row")
        x = pm.Data("x", x_values, dims="row")
        effect = pm.Normal("effect", dims="site")
        slope = pm.Normal("slope")
        pm.Normal("reading", effect[group] + slope * x, 1, observed=readings, dims="row")

    plain, _, ids = report_data(model, tmp_path)
    unsampled = report_payload(plain)
    assert "draws" not in unsampled
    nodes = {node["name"]: node for node in unsampled["nodes"]}
    assert nodes["effect"]["chart"]["kind"] == "density"
    assert nodes["reading"]["summary"]["stats"]["mean"] == pytest.approx(np.mean(readings))

    with model:
        idata = pm.sample(
            draws=20,
            tune=20,
            chains=2,
            cores=1,
            random_seed=42,
            progressbar=False,
            compute_convergence_checks=False,
        )
        assert isinstance(idata, xr.DataTree)
        pm.sample_posterior_predictive(
            idata, extend_inferencedata=True, random_seed=13, progressbar=False
        )
        prior = pm.sample_prior_predictive(draws=11, random_seed=7)
    for group_name in ("prior", "prior_predictive"):
        idata[group_name] = prior[group_name]

    report, relationships, fitted_ids = report_data(
        model, tmp_path, idata=idata, max_draws=5, include_predictive=True
    )
    assert fitted_ids == ids
    curve = plot(relationships, ids, "reading")
    layers = target(relationships, ids, "reading")["predictive"]
    draws = report_payload(report)["draws"][ids["effect"]]
    grid = np.asarray(curve["axes"][0]["values"])
    for source in ("prior", "posterior"):
        saved = idata[source]
        retained = np.linspace(0, saved.sizes["chain"] * saved.sizes["draw"] - 1, 5, dtype=int)
        assert draws[source]["axes"][0]["labels"] == sites
        for i, site in enumerate(sites):
            intercept = saved["effect"].sel(site=site).values.reshape(-1)[retained]
            np.testing.assert_allclose(draws[source]["values"][i], intercept)
            slope_draws = saved["slope"].values.reshape(-1)[retained]
            group_index = curve["groups"]["values"].index(site)
            np.testing.assert_allclose(
                np.asarray(curve["sources"][source]["values"])[:, group_index],
                intercept[:, None] + slope_draws[:, None] * grid,
            )
        rows = layers[source]["rows"]
        assert len(rows) == len(readings)
        for i, row_label in enumerate(model.coords["row"]):
            group_index = curve["groups"]["values"].index(sites[row_sites[i]])
            point = next(p for p in rows if p["group"] == group_index and p["x"] == [x_values[i]])
            outcomes = idata[source + "_predictive"]["reading"].sel(row=row_label)
            np.testing.assert_allclose(
                [point["lower"], point["value"], point["upper"]],
                np.quantile(outcomes.values.reshape(-1)[retained], [0.05, 0.5, 0.95]),
            )


def test_grouped_matrix_indexes_both_columns_in_model_order(tmp_path):
    with pm.Model(coords={"site": ["East", "West"], "coefficient": ["a", "b"]}) as model:
        site = pm.Data("site_idx", [0, 1, 0, 1])
        afternoon = pm.Data("afternoon", [0, 0, 1, 1])
        effects = pm.Normal("effects", dims=("site", "coefficient"))
        pm.Normal("y", effects[site, 0] + effects[:, -1][site] * afternoon, observed=[2, 3, 1, 7])
    idata = az.from_dict(
        {"posterior": {"effects": np.array([[[[2, -1], [3, 4]]]])}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"effects": ["site", "coefficient"]},
    )
    idata["posterior"] = idata.posterior.dataset.sel(
        site=["West", "East"], coefficient=["b", "a"]
    ).transpose("chain", "draw", "coefficient", "site")
    _, relationships, ids = report_data(model, tmp_path, idata=idata)
    means = plot(relationships, ids, "y")
    group = relationships["group_summaries"][ids["site_idx"]]
    assert group["labels"] == ["East", "West"]
    assert group["counts"] == [2, 2]
    assert means["groups"]["values"] == ["East", "West"]
    assert means["sources"]["posterior"]["values"] == [[[2, 1], [3, 7]]]

    _, relationships, ids = report_data(model, tmp_path, max_values=0)
    group = relationships["group_summaries"][ids["site_idx"]]
    assert group["labels"] == ["East", "West"]
    assert "counts" not in group

    idata["posterior"] = idata.posterior.dataset.assign_coords(coefficient=["b", "b"])
    _, relationships, ids = report_data(model, tmp_path, idata=idata)
    assert not plot(relationships, ids, "y")["sources"]


@pytest.mark.parametrize("max_values", [50, 0])
def test_group_only_relationship_explains_where_to_read_counts(
    tmp_path, hierarchical_model, probability_name, max_values
):
    _, relationships, ids = report_data(hierarchical_model(), tmp_path, max_values=max_values)
    for name in (probability_name, "observed"):
        entry = target(relationships, ids, name)
        assert "plot" not in entry
        assert "no independent predictor" in entry["note"]
        assert ("Open group_index for observations by group" in entry["note"]) == bool(max_values)


def test_unnamed_matrix_lookup_preserves_existing_labeled_group(tmp_path):
    with pm.Model(coords={"site": ["East", "West"]}) as model:
        site = pm.Data("site_idx", [1, 0, 1])
        afternoon = pm.Data("afternoon", [0, 0, 1])
        baseline = pm.Normal("baseline", dims="site")
        adjustments = pm.Normal("adjustments", shape=(2, 2))
        pm.Deterministic("site_baseline", baseline[site])
        pm.Deterministic("other_adjustment", adjustments[site, 0])
        pm.Deterministic("site_wait", baseline[site] + afternoon)
        pm.Deterministic("other_wait", adjustments[site, 0] + afternoon)
    _, relationships, ids = report_data(model, tmp_path)
    group = relationships["group_summaries"][ids["site_idx"]]
    assert group["labels"] == ["East", "West"]
    assert group["counts"] == [1, 2]
    assert group["coefficients"] == [ids["baseline"]]
    assert "Open site_idx" in target(relationships, ids, "site_baseline")["note"]
    assert "Open site_idx" not in target(relationships, ids, "other_adjustment")["note"]
    site_plot = plot(relationships, ids, "site_wait")
    assert site_plot["groups"]["values"] == ["East", "West"]
    assert site_plot["group_input"] == ids["site_idx"]
    other_plot = plot(relationships, ids, "other_wait")
    assert other_plot["groups"]["values"] == ["0", "1"]
    assert "group_input" not in other_plot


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
    idata = xr.DataTree.from_dict({"posterior": posterior, "prior": prior})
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
    _, missing, ids = report_data(
        model, tmp_path, idata=xr.DataTree.from_dict({"prior": prior[["a"]]})
    )
    assert plot(missing, ids, "mu")["note"] == (
        "This plot needs matched draws for b. Supply prior or posterior draws "
        "whose dimensions and coordinates identify the model inputs."
    )


@pytest.mark.parametrize("with_prior", [False, True])
def test_nonfinite_relationship_curves_distinguish_invalid_draws_from_missing_draws(
    tmp_path, with_prior
):
    with pm.Model() as model:
        x = pm.Data("x", [1.0, 2.0, 3.0])
        a = pm.Normal("a")
        pm.Deterministic("z", pm.math.sqrt(a * x))
    groups = {"posterior": {"a": np.array([[-2.0, -3.0]])}}
    if with_prior:
        groups["prior"] = {"a": np.array([[4.0]])}
    idata = az.from_dict(groups)
    _, relationships, ids = report_data(model, tmp_path, idata=idata)
    result = plot(relationships, ids, "z")
    assert result["nonfinite_sources"] == ["posterior"]
    assert "note" not in result
    assert "posterior" not in result["sources"]
    if with_prior:
        assert result["sources"]["prior"]["values"][0][0][0] == 2.0
    else:
        assert not result["sources"]


def test_matrix_surfaces_align_feature_coordinates_and_share_override(tmp_path):
    with pm.Model(coords={"row": [10, 20, 30], "feature": ["length", "width"]}) as model:
        x = pm.Data("x", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dims=("row", "feature"))
        beta = pm.Normal("beta", dims="feature")
        alpha = pm.Normal("alpha")
        mu = pm.Deterministic("mu", alpha + x @ beta, dims="row")
        pm.Normal("y", mu, observed=[0.0, 1.0, 2.0], dims="row")
    idata = az.from_dict(
        {
            "posterior": {
                "beta": np.array([[[2.0, 1.0], [4.0, 3.0]]]),
                "alpha": np.array([[1.0, 2.0]]),
            }
        },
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


@pytest.mark.parametrize(
    ("features", "saved_dim"),
    [
        pytest.param([1, 0], "feature", id="reversed-zero-based-labels"),
        pytest.param([2, 1], "feature", id="reversed-one-based-labels"),
        pytest.param(["width", "length"], "component", id="feature-labels-on-another-axis"),
    ],
)
def test_equivalent_relationships_agree_on_feature_coordinates(tmp_path, features, saved_dim):
    with pm.Model(coords={"feature": features}) as model:
        x = pm.Data("x", [-1.0, 1.0])
        design = pm.Data("design", [[-1.0, 0.0], [1.0, 0.0]], dims=(None, "feature"))
        weights = pm.Normal("weights", shape=2)
        pm.Deterministic("product", design @ weights)
        pm.Deterministic("indexed", x * weights[0])

    idata = az.from_dict(
        {"posterior": {"weights": np.array([[[10.0, 90.0], [11.0, 91.0]]])}},
        coords={saved_dim: features},
        dims={"weights": [saved_dim]},
    )
    idata["posterior"] = idata.posterior.dataset.isel({saved_dim: [1, 0]})
    report, relationships, ids = report_data(model, tmp_path, idata=idata)
    expected = idata.posterior.weights.sel({saved_dim: features[0]}).values.ravel()
    draws = report_payload(report)["draws"][ids["weights"]]["posterior"]
    assert draws["axes"][0]["labels"] == [str(label) for label in reversed(features)]
    assert draws["axes"][0]["keys"] == ["number:1/1", "number:0/1"]
    assert draws["values"][1] == expected.tolist()
    # At x=1 the design row is [1, 0], so both expressions use the first coefficient.
    for name in ("product", "indexed"):
        source = plot(relationships, ids, name)["sources"]["posterior"]
        np.testing.assert_array_equal([draw[0][-1] for draw in source["values"]], expected)


@pytest.mark.parametrize(
    ("saved_dim", "named_coefficient"),
    [
        pytest.param("feature", False, id="scaled-coefficient"),
        pytest.param("feature", True, id="named-scaled-coefficient"),
        pytest.param(None, False, id="generated-ordinals"),
        pytest.param("component", False, id="renamed-dimension"),
    ],
)
def test_numeric_feature_curve_agrees_with_sampled_deterministic(
    tmp_path, saved_dim, named_coefficient
):
    coefficients = ["weights", "scaled"] if named_coefficient else ["weights"]
    idata_kwargs = {"dims": {name: ["feature"] for name in coefficients}} if saved_dim else None
    with pm.Model(coords={"feature": [1, 0]}) as model:
        design = pm.Data("design", [[-1.0, 0.0], [1.0, 0.0]], dims=(None, "feature"))
        weights = pm.Normal("weights", mu=[1.0, 9.0], sigma=0.1)
        coefficient = 2 * weights
        if named_coefficient:
            coefficient = pm.Deterministic("scaled", coefficient)
        pm.Deterministic("line", design @ coefficient)
        idata = pm.sample_prior_predictive(draws=2, random_seed=42, idata_kwargs=idata_kwargs)
    if saved_dim == "component":
        idata["prior"] = idata.prior.dataset.rename({"feature": saved_dim})
    dim = idata.prior.weights.dims[-1]
    idata["prior"] = idata.prior.dataset.isel({dim: [1, 0]})

    report, relationships, ids = report_data(model, tmp_path, idata=idata)
    draws = report_payload(report)["draws"]
    for name in coefficients:
        saved = draws[ids[name]]["prior"]
        np.testing.assert_allclose(saved["values"], idata.prior[name].values[0].T)
        if saved_dim == "component":
            assert saved["axes"][0]["saved_coordinates"]
        else:
            assert saved["axes"][0]["keys"] == ["number:1/1", "number:0/1"]
    line = plot(relationships, ids, "line")
    if saved_dim == "component":
        assert "prior" not in line["sources"]
        assert "matched draws for weights" in line["note"]
    else:
        curves = np.asarray(line["sources"]["prior"]["values"])[:, 0]
        # Both endpoints of the grid coincide with the two sampled design rows.
        np.testing.assert_allclose(curves[:, [0, -1]], idata.prior.line.values[0])


def test_reordered_draws_do_not_collapse_design_columns_with_duplicate_labels(tmp_path):
    with pm.Model(coords={"feature": ["same", "same"]}) as model:
        design = pm.Data(
            "design", [[1.0, 4.0], [2.0, 4.0], [1.0, 6.0], [2.0, 6.0]], dims=(None, "feature")
        )
        weights = pm.Normal("weights", mu=[10.0, 1.0], sigma=0.01, shape=2)
        pm.Deterministic("line", design @ weights)
        idata = pm.sample_prior_predictive(draws=2, random_seed=321)
    idata["prior"] = idata.prior.dataset.isel(weights_dim_0=[1, 0])
    report, relationships, ids = report_data(model, tmp_path, idata=idata)
    saved = report_payload(report)["draws"][ids["weights"]]["prior"]
    np.testing.assert_allclose(saved["values"], idata.prior.weights.values[0].T)

    relationship = plot(relationships, ids, "line")
    assert [axis["label"] for axis in relationship["axes"]] == [
        "Column 1 · same",
        "Column 2 · same",
    ]
    surfaces = np.asarray(relationship["sources"]["prior"]["values"])[:, 0]
    corners = surfaces[:, [0, 0, -1, -1], [0, -1, 0, -1]]
    np.testing.assert_allclose(corners, idata.prior.line.values[0])


@pytest.mark.parametrize(
    "settings",
    [{"axes": [{"variable": "design", "feature": "same"}]}, {"fixed": {("design", "same"): 1.0}}],
    ids=["axis", "fixed"],
)
def test_design_feature_override_requires_a_unique_column(tmp_path, settings):
    with pm.Model(coords={"feature": ["same", "same"]}) as model:
        design = pm.Data("design", np.eye(2), dims=(None, "feature"))
        weights = pm.Normal("weights", shape=2)
        pm.Deterministic("line", design @ weights)
    with pytest.raises(ValueError, match="matches multiple design columns"):
        report_data(model, tmp_path, relationships={"line": settings})


@pytest.mark.parametrize("explicit", [False, True], ids=["automatic", "explicit"])
def test_model_surface_accepts_unitless_duration_feature_labels(tmp_path, explicit):
    lags = np.array([1, 2], dtype="timedelta64")
    with pm.Model(coords={"lag": lags}) as model:
        design = pm.Data("design", [[1.0, 5.0], [2.0, 8.0]], dims=(None, "lag"))
        pm.Deterministic("line", design @ np.array([3.0, 7.0]))

    options = None
    if explicit:
        options = {"line": {"axes": [{"variable": "design", "feature": lag} for lag in lags]}}
    _, relationships, ids = report_data(model, tmp_path, relationships=options)
    entry = target(relationships, ids, "line")
    assert "plot" in entry, entry.get("note")
    relationship = relationships["plots"][entry["plot"]]
    assert [axis["label"] for axis in relationship["axes"]] == list(map(str, lags))
    surface = np.asarray(relationship["sources"]["model"]["values"][0][0])
    np.testing.assert_allclose(surface[np.ix_([0, -1], [0, -1])], [[38, 41], [59, 62]])


def test_design_slice_distinguishes_boolean_and_numeric_feature_labels(tmp_path):
    with pm.Model(coords={"feature": [True, 1]}) as model:
        design = pm.Data("design", [[1.0, 5.0], [2.0, 8.0]], dims=(None, "feature"))
        pm.Deterministic("line", design @ np.array([3.0, 7.0]))

    settings = {"axes": [{"variable": "design", "feature": True}], "fixed": {("design", 1): 6}}
    _, relationships, ids = report_data(model, tmp_path, relationships={"line": settings})
    relationship = plot(relationships, ids, "line")
    assert relationship["axes"][0]["label"] == "True"
    assert relationship["fixed"] == {"design[1]": 6}
    curve = relationship["sources"]["model"]["values"][0][0]
    np.testing.assert_allclose([curve[0], curve[-1]], [45, 48])


def test_surface_labels_identify_matrices_with_the_same_feature_name(tmp_path):
    with pm.Model(coords={"feature": ["temperature"]}) as model:
        sensor_a = pm.Data("sensor_a", [[1.0], [2.0]], dims=(None, "feature"))
        sensor_b = pm.Data("sensor_b", [[3.0], [4.0]], dims=(None, "feature"))
        alpha = pm.Normal("alpha", shape=1)
        beta = pm.Normal("beta", shape=1)
        pm.Deterministic("signal", sensor_a @ alpha + sensor_b @ beta)
    idata = az.from_dict(
        {"posterior": {"alpha": np.array([[[10.0]]]), "beta": np.array([[[1.0]]])}}
    )

    _, relationships, ids = report_data(model, tmp_path, idata=idata)
    axes = plot(relationships, ids, "signal")["axes"]
    labels = {axis["values"][0]: axis["label"] for axis in axes}
    for start, sensor in [(1.0, "sensor_a"), (3.0, "sensor_b")]:
        assert sensor in labels[start]
        assert "temperature" in labels[start]
    assert labels[1.0] != labels[3.0]


@pytest.mark.parametrize("use", ["output-columns", "scalar-index"])
@pytest.mark.parametrize("rename", [False, True], ids=["generated-ordinals", "clashing-name"])
def test_coefficients_outside_the_contracted_axis_keep_their_own_order(tmp_path, use, rename):
    with pm.Model(coords={"feature": [1, 0]}) as model:
        design = pm.Data("design", np.eye(2), dims=(None, "feature"))
        weights = pm.Normal("weights", mu=[1.0, 9.0], sigma=0.1)
        if use == "output-columns":
            # Broadcasting weights along the last axis scales the output columns.
            coefficient = pm.Normal("matrix", shape=(2, 2)) * weights
        else:
            coefficient = pm.Normal("vector", shape=2) * weights[0]
        pm.Deterministic("product", design @ coefficient)
        x = pm.Data("x", [-1.0, 1.0])
        pm.Deterministic("line", x * weights[0])
        idata = pm.sample_prior_predictive(draws=2, random_seed=42)
    idata["prior"] = idata.prior.dataset.isel(weights_dim_0=[1, 0])
    if rename:
        # A name collision can make these ordinals indistinguishable from feature labels.
        idata["prior"] = idata.prior.dataset.rename({"weights_dim_0": "feature"})

    report, relationships, ids = report_data(model, tmp_path, idata=idata)
    saved = report_payload(report)["draws"][ids["weights"]]["prior"]
    np.testing.assert_allclose(saved["values"], idata.prior.weights.values[0].T)
    axis = saved["axes"][0]
    ordinal_keys = ["number:1/1", "number:0/1"]
    assert (rename and axis.get("saved_coordinates")) or axis["keys"] == ordinal_keys
    line = plot(relationships, ids, "line")
    if rename and "prior" not in line["sources"]:
        assert "matched draws for weights" in line["note"]
    else:
        values = line["sources"]["prior"]["values"]
        np.testing.assert_allclose(np.asarray(values)[:, 0, [0, -1]], idata.prior.line.values[0])


@pytest.mark.parametrize("declared", [True, False], ids=["coordinate-removed", "named-at-sampling"])
def test_indexed_coefficient_agrees_with_sampled_line_without_a_design_matrix(tmp_path, declared):
    with pm.Model(coords={"feature": [1, 0]}) as model:
        weights = pm.Normal(
            "weights", mu=[1.0, 9.0], sigma=0.1, dims="feature" if declared else None
        )
        x = pm.Data("x", [-1.0, 1.0])
        pm.Deterministic("line", weights[0] * x)
        idata = pm.sample_prior_predictive(
            draws=2, random_seed=42, idata_kwargs={"dims": {"weights": ["feature"]}}
        )
    if declared:
        # xarray still exposes [0, 1] for the dimension after its coordinate is removed.
        idata["prior"] = idata.prior.dataset.drop_vars("feature")
    report, relationships, ids = report_data(model, tmp_path, idata=idata)
    payload = report_payload(report)
    saved = payload["draws"][ids["weights"]]["prior"]
    np.testing.assert_allclose(saved["values"], idata.prior.weights.values[0].T)
    line = plot(relationships, ids, "line")
    if "prior" in line["sources"]:
        curves = np.asarray(line["sources"]["prior"]["values"])[:, 0]
        np.testing.assert_allclose(curves[:, [0, -1]], idata.prior.line.values[0])
    else:
        assert "matched draws for weights" in line["note"]
    axis = saved["axes"][0]
    weight_node = next(node for node in payload["nodes"] if node["id"] == ids["weights"])
    assert axis.get("saved_coordinates") or axis["keys"] == weight_node["chart"]["axes"][0]["keys"]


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
        {
            "posterior": {
                "intercept": np.array([[[1.0, -1.0], [-1.0, -3.0]]]),
                "slope": np.array([[1.0, -1.0]]),
            },
            "posterior_predictive": {"y": np.array([[[0, 1, 0], [1, 0, 1], [1, 1, 1]]])},
            "constant_data": {"x": np.array(x_data), "group": np.array(group_data)},
        },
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


@pytest.mark.parametrize(
    ("dim", "coords", "index_origin"),
    [
        pytest.param("row", {"row": ["a", "b"]}, 0, id="declared"),
        pytest.param(None, {}, 1, id="one-based"),
    ],
)
def test_predictive_intervals_require_matching_observation_labels(
    tmp_path, dim, coords, index_origin
):
    with pm.Model(coords=coords) as model:
        x = pm.Data("x", [0.0, 1.0], dims=dim)
        pm.Normal("y", mu=x**2, sigma=1, observed=[0.0, 1.0], dims=dim)
    idata = az.from_dict(
        {
            "prior_predictive": {"y": np.array([[[0.0, 2.0], [1.0, 3.0], [4.0, 6.0]]])},
            "constant_data": {"x": np.array([0.0, 1.0])},
        },
        coords=coords,
        dims={"x": [dim], "y": [dim]} if dim else None,
        index_origin=index_origin,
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
    idata["prior_predictive"] = idata.prior_predictive.dataset.isel({dim or "y_dim_0": [1, 0]})
    _, relationships, ids = report_data(model, tmp_path, idata=idata, include_predictive=True)
    assert "predictive" not in target(relationships, ids, "y")


@pytest.mark.parametrize("outcome_dim", ["row", None], ids=["missing-labels", "generated-ordinals"])
def test_predictive_outcomes_use_verified_model_rows(tmp_path, outcome_dim):
    labels = [0, 1] if outcome_dim else [1, 0]
    with pm.Model(coords={"row": labels}) as model:
        x = pm.Data("x", [-1.0, 1.0], dims="row")
        pm.Normal("y", mu=x**2, sigma=1, observed=[0.0, 1.0], dims=outcome_dim)
    idata = az.from_dict(
        {
            "prior_predictive": {"y": np.array([[[10.0, 90.0]]])},
            "constant_data": {"x": np.array([-1.0, 1.0])},
        },
        coords={"row": labels},
        dims={"x": ["row"], "y": [outcome_dim]},
    )
    _, relationships, ids = report_data(model, tmp_path, idata=idata, include_predictive=True)
    rows = target(relationships, ids, "y")["predictive"]["prior"]["rows"]
    assert [(row["x"], row["value"]) for row in rows] == [([-1.0], 10.0), ([1.0], 90.0)]

    dim = idata.prior_predictive.y.dims[-1]
    reversed_rows = idata.prior_predictive.dataset.isel({dim: [1, 0]})
    idata["prior_predictive"] = reversed_rows.drop_vars(dim) if outcome_dim else reversed_rows
    _, relationships, ids = report_data(model, tmp_path, idata=idata, include_predictive=True)
    assert "predictive" not in target(relationships, ids, "y")


def test_transposed_inference_dims_match_rectangular_model_axes(tmp_path):
    with pm.Model() as model:
        matrix = pm.Flat("matrix", shape=(2, 3))
        x = pm.Data("x", [-1.0, 1.0])
        pm.Deterministic("mu", matrix[1][0] * x)
    values = np.arange(6).reshape(1, 1, 2, 3)
    prior = xr.Dataset({"matrix": (("chain", "draw", "origin", "destination"), values)})
    posterior = (prior + 100).transpose("chain", "draw", "destination", "origin")
    _, relationships, ids = report_data(
        model, tmp_path, idata=xr.DataTree.from_dict({"prior": prior, "posterior": posterior})
    )
    sources = plot(relationships, ids, "mu")["sources"]
    assert sources["prior"]["values"][0][0][::80] == [-3, 3]
    assert sources["posterior"]["values"][0][0][::80] == [-103, 103]


@pytest.mark.parametrize(
    ("dims", "reorder", "index_origin"),
    [
        pytest.param(None, "transpose", 0, id="generated-transpose"),
        pytest.param(None, "reverse-rows", 0, id="generated-reverse-rows"),
        pytest.param(None, "reverse-rows", 1, id="one-based-reverse-rows"),
        pytest.param(["origin", "destination"], "transpose", 0, id="declared-transpose"),
        pytest.param(["origin", "destination"], "reverse-rows", 1, id="one-based-declared-axes"),
    ],
)
def test_model_indexed_relationship_preserves_arviz_matrix_cell(
    tmp_path, dims, reorder, index_origin
):
    with pm.Model() as model:
        for dim in dims or ():
            model.add_coord(dim, length=2)
        matrix = pm.Flat("matrix", shape=(2, 2), dims=dims)
        x = pm.Data("x", [-1.0, 1.0])
        pm.Deterministic("line", matrix[1][0] * x)
    draws = np.array([[[[1, 2], [3, 4]], [[11, 12], [13, 14]]]])
    idata = az.from_dict(
        {"prior": {"matrix": draws}, "posterior": {"matrix": draws + 100}},
        dims={"matrix": dims},
        index_origin=index_origin,
    )
    row, col = idata.prior.matrix.dims[-2:]
    if reorder == "transpose":
        idata["posterior"] = idata.posterior.dataset.transpose("chain", "draw", col, row)
    else:
        idata["posterior"] = idata.posterior.dataset.isel({row: [1, 0]})
    _, relationships, ids = report_data(model, tmp_path, idata=idata)
    sources = plot(relationships, ids, "line")["sources"]
    for source in ("prior", "posterior"):
        cell = {row: index_origin + 1, col: index_origin}
        expected = getattr(idata, source).matrix.sel(cell).values.ravel()
        slopes = [sample[0][-1] for sample in sources[source]["values"]]  # line at x = 1
        np.testing.assert_array_equal(slopes, expected)


def test_indexed_relationship_omits_draws_missing_the_referenced_model_element(tmp_path):
    with pm.Model() as model:
        weight = pm.Flat("weight", shape=2)
        x = pm.Data("x", [-1.0, 1.0])
        pm.Deterministic("line", weight[0] * x)
    weights = np.array([[[1.0, 10.0], [2.0, 20.0]]])
    idata = az.from_dict({"prior": {"weight": weights}, "posterior": {"weight": weights + 100}})
    idata["posterior"] = idata.posterior.dataset.isel(weight_dim_0=[1, 1])

    _, relationships, ids = report_data(model, tmp_path, idata=idata)
    sources = plot(relationships, ids, "line")["sources"]
    assert [sample[0][-1] for sample in sources["prior"]["values"]] == [1, 2]
    assert "posterior" not in sources


def test_adding_a_transposed_prior_cannot_change_a_posterior_matrix_cell(tmp_path):
    with pm.Model() as model:
        matrix = pm.Flat("matrix", shape=(2, 2))
        x = pm.Data("x", [-1.0, 1.0])
        pm.Deterministic("line", matrix[1][0] * x)
    matrix_values = np.array([[[[1.0, 2.0], [3.0, 4.0]]]])
    idata = az.from_dict(
        {"prior": {"matrix": matrix_values}, "posterior": {"matrix": matrix_values + 100}},
        dims={"matrix": ["origin", "destination"]},
    )
    idata["prior"] = idata.prior.dataset.transpose("chain", "draw", "destination", "origin")
    for inference in (xr.DataTree.from_dict({"posterior": idata.posterior}), idata):
        report, relationships, ids = report_data(model, tmp_path, idata=inference)
        saved = report_payload(report)["draws"][ids["matrix"]]["posterior"]
        saved_axes = [axis["name"] for axis in saved["axes"]]
        assert set(saved_axes) == {"origin", "destination"}
        expected = inference.posterior.matrix.isel(chain=0, draw=0).transpose(*saved_axes)
        np.testing.assert_array_equal([row[0] for row in saved["values"]], expected.values.ravel())
        # Omit an unresolvable model index or evaluate its actual cell.
        relationship = plot(relationships, ids, "line")
        posterior = relationship["sources"].get("posterior")
        if posterior is not None:
            assert posterior["values"][0][0][-1] == 103
        if not relationship["sources"]:
            assert "matched draws for matrix" in relationship["note"]


@pytest.mark.parametrize(
    "bands",
    [
        pytest.param(pd.IntervalIndex.from_breaks([0, 5, 20]), id="intervals"),
        pytest.param(pd.period_range("2026-01", periods=2, freq="M"), id="periods"),
    ],
)
def test_group_relationships_match_typed_labels_after_reordering(tmp_path, bands):
    with pm.Model(coords={"band": bands}) as model:
        x = pm.Data("x", [-1.0, 1.0])
        idx = pm.Data("band_index", [0, 1])
        effect = pm.Normal("effect", dims="band")
        pm.Deterministic("line", effect[idx] * x)
    prior = np.array([[[1, 51], [2, 52]]])
    idata = az.from_dict(
        {"prior": {"effect": prior}, "posterior": {"effect": prior + 100}},
        dims={"effect": ["band"]},
        coords={"band": bands},
    )
    idata["posterior"] = idata.posterior.dataset.isel(band=[1, 0])
    _, relationships, ids = report_data(model, tmp_path, idata=idata)
    sources = plot(relationships, ids, "line")["sources"]
    assert set(sources) == {"prior", "posterior"}
    for source in sources:
        slopes = [[curve[-1] for curve in sample] for sample in sources[source]["values"]]
        expected = getattr(idata, source).effect.sel(band=bands).values[0]
        np.testing.assert_array_equal(slopes, expected)


def test_predictive_rows_do_not_swap_when_date_keys_collide(tmp_path):
    days = np.array([date(2026, 1, 1), datetime(2026, 1, 1)], dtype=object)
    with pm.Model(coords={"day": days}) as model:
        x = pm.Data("x", [-1.0, 1.0], dims="day")
        slope = pm.Normal("slope")
        pm.Normal("y", slope * x, 1, observed=[2.0, 9.0], dims="day")
    predictive = xr.Dataset(
        {"y": (("chain", "draw", "day"), [[[1.0, 100.0], [3.0, 102.0]]])},
        coords={"day": days},
    )
    constant = xr.Dataset({"x": (("day",), [-1.0, 1.0])}, coords={"day": days})
    idata = xr.DataTree.from_dict(
        {"posterior_predictive": predictive.isel(day=[1, 0]), "constant_data": constant}
    )
    _, relationships, ids = report_data(model, tmp_path, idata=idata, include_predictive=True)
    # Omitting an ambiguous overlay also preserves the report's row-alignment contract.
    layer = target(relationships, ids, "y").get("predictive", {}).get("posterior")
    if layer is not None:
        assert sorted((row["x"][0], row["value"]) for row in layer["rows"]) == [(-1, 2), (1, 101)]


@pytest.mark.parametrize(
    ("saved_dims", "same_rows"),
    [
        pytest.param(None, True, id="matching-rows"),
        pytest.param(None, False, id="different-rows"),
        pytest.param(["first", "second"], False, id="ambiguous-square-axes"),
    ],
)
def test_predictive_rows_validate_model_axes_of_transposed_constant_data(
    tmp_path, saved_dims, same_rows
):
    features = np.array([[0.0, 2.0], [5.0, 7.0]])
    with pm.Model() as model:
        x = pm.Data("x", features)
        weight = pm.Normal("weight", shape=2)
        pm.Normal("y", x @ weight, observed=[0.0, 1.0])

    saved_features = features if same_rows else features.T
    idata = az.from_dict(
        {
            "posterior_predictive": {"y": np.array([[[10.0, 90.0], [12.0, 92.0]]])},
            "constant_data": {"x": saved_features},
        },
        dims={"x": saved_dims},
    )
    # Changing storage order can make a different predictor matrix look identical.
    row_axis, feature_axis = idata.constant_data.x.dims
    idata["constant_data"] = idata.constant_data.dataset.transpose(feature_axis, row_axis)
    _, relationships, ids = report_data(model, tmp_path, idata=idata, include_predictive=True)
    layers = target(relationships, ids, "y").get("predictive", {})
    if same_rows:
        assert "posterior" in layers
        rows = layers["posterior"]["rows"]
        assert [row["x"] for row in rows] == features.tolist()
        assert [row["value"] for row in rows] == [11.0, 91.0]
    else:
        assert "posterior" not in layers


def test_predictive_intervals_match_likelihood_data_and_fixed_inputs(tmp_path):
    with pm.Model(coords={"row": ["a", "b"]}) as model:
        x = pm.Data("x", [0.0, 1.0], dims="row")
        sd = pm.Data("sd", [1.0, 1.0], dims="row")
        offset = pm.Data("offset", 1.0)
        b = pm.Normal("b")
        scale = pm.Deterministic("scale", sd * 2, dims="row")
        pm.Normal("y", mu=x + b + offset, sigma=scale, observed=[0.0, 1.0], dims="row")
    idata = az.from_dict(
        {
            "posterior": {"b": np.array([[100.0, 0.0]])},
            "posterior_predictive": {"y": np.array([[[1.0, 3.0]]])},
            "constant_data": {
                "x": np.array([0.0, 1.0]),
                "sd": np.array([1.0, 1.0]),
                "offset": np.array(1.0),
            },
        },
        coords={"row": ["a", "b"]},
        dims={"x": ["row"], "sd": ["row"], "y": ["row"]},
    )
    idata["posterior"] = idata.posterior.dataset.assign_coords(draw=[3, 5])
    idata["posterior_predictive"] = idata.posterior_predictive.dataset.assign_coords(draw=[5])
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


def test_fixed_predictive_input_needs_shared_draw_identity(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [-1.0, 1.0])
        b = pm.Normal("b")
        pm.Normal("y", mu=x + b, sigma=1, observed=[0.0, 1.0])
    idata = az.from_dict(
        {
            "posterior": {"b": np.array([[0.0, 100.0]])},
            "posterior_predictive": {"y": np.array([[[1.0, 2.0], [101.0, 102.0]]])},
            "constant_data": {"x": np.array([-1.0, 1.0])},
        },
    )
    # Its virtual draw index is now 0, even though these outcomes came from draw 1.
    idata["posterior_predictive"] = idata.posterior_predictive.dataset.isel(draw=[1]).drop_vars(
        "draw"
    )
    settings = {("y", "mu"): {"fixed": {"b": 0.0}}}
    _, relationships, ids = report_data(
        model, tmp_path, idata=idata, relationships=settings, include_predictive=True
    )
    assert "predictive" not in target(relationships, ids, "y")

    # A parameter saved alongside its outcomes shares their draw axis directly.
    idata["posterior_predictive/b"] = xr.DataArray([[100.0]], dims=("chain", "draw"))
    settings[("y", "mu")]["fixed"]["b"] = 100.0
    _, relationships, ids = report_data(
        model, tmp_path, idata=idata, relationships=settings, include_predictive=True
    )
    assert "posterior" in target(relationships, ids, "y")["predictive"]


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
