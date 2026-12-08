from datetime import date

import numpy as np
import pytest
import xarray as xr

from pymc_visualizer._coordinates import model_positions
from pymc_visualizer._draws import DrawAlignment, axis_positions


@pytest.mark.parametrize(
    ("shape", "declared", "saved", "expected"),
    [
        pytest.param((2, 2), ["r", "c"], {"c": 2, "r": 2}, {"r": 0, "c": 1}, id="declared"),
        pytest.param(
            (2, 2),
            [],
            {"w_dim_1": 2, "w_dim_0": 2},
            {"w_dim_0": 0, "w_dim_1": 1},
            id="generated",
        ),
        pytest.param((2, 3), [], {"c": 3, "r": 2}, {"r": 0, "c": 1}, id="distinct-lengths"),
        pytest.param((2, 2), [], {"r": 2, "c": 2}, {"r": None, "c": None}, id="ambiguous"),
        pytest.param(
            (2, 3, 2),
            [],
            {"a": 2, "b": 2, "c": 3},
            {"a": None, "b": None, "c": 1},
            id="one-known-position",
        ),
        pytest.param((2,), ["site"], {"other": 2}, None, id="absent-dimension"),
        pytest.param((3,), [], {"site": 2}, None, id="incompatible-length"),
    ],
)
def test_saved_dimensions_identify_model_axes(shape, declared, saved, expected):
    array = xr.DataArray(np.empty(tuple(saved.values())), dims=tuple(saved))
    assert axis_positions(array, {"name": "w", "shape": shape, "dims": declared}) == expected


@pytest.mark.parametrize(
    ("source", "labels", "expected"),
    [
        pytest.param([1, 0], None, [1, 0], id="zero-based"),
        pytest.param([3, 1, 2], None, [1, 2, 0], id="one-based"),
        pytest.param([2, 1], [2, 1], [0, 1], id="explicit-numeric-labels"),
        pytest.param([1, "1", True], [True, 1.0, "1"], [2, 0, 1], id="typed-labels"),
        pytest.param(
            [np.timedelta64(1), np.timedelta64(2), np.timedelta64(1, "as"), 1],
            [1, np.timedelta64(1, "as"), np.timedelta64(2), np.timedelta64(1)],
            [3, 2, 1, 0],
            id="unitless-durations",
        ),
        pytest.param(
            [date(2026, 1, 2), date(2026, 1, 1)],
            np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
            [1, 0],
            id="equivalent-dates",
        ),
        pytest.param([1, 1], None, None, id="duplicate-ordinal"),
        pytest.param([0, 2], None, None, id="incomplete-ordinals"),
        pytest.param(["cat", "dog"], None, None, id="no-model-labels"),
        pytest.param(["cat", "dog"], ["dog", "fox"], None, id="unknown-label"),
        pytest.param(["cat", "dog"], ["dog", "dog"], None, id="ambiguous-model-label"),
        pytest.param([None], [None], None, id="missing-label"),
    ],
)
def test_saved_coordinates_identify_model_rows(source, labels, expected):
    assert model_positions(source, labels) == expected


@pytest.mark.parametrize(("dim", "expected"), [("first", [0, 1]), ("component", None)])
def test_saved_feature_name_resolves_conflicting_label_orders(dim, expected):
    coords = {"first": ["a", "b"], "second": ["b", "a"]}
    alignment = DrawAlignment(coords, {"w": {"first", "second"}})
    node = {"id": "w", "name": "w", "shape": (2,), "dims": []}
    draws = xr.Dataset(
        {"w": (("chain", "draw", dim), [[[10.0, 90.0]]])},
        coords={dim: ["a", "b"]},
    )
    assert alignment.axes(draws, node)[dim].model_rows == expected


@pytest.mark.parametrize(
    ("features", "expected"),
    [
        pytest.param([1, 2], [1, 0], id="ordinal-and-feature-order-agree"),
        pytest.param([2, 1], None, id="ordinal-and-feature-order-conflict"),
    ],
)
@pytest.mark.parametrize("feature_dims", [{"w": {"feature"}}, {}], ids=["matrix", "unnamed-vector"])
def test_renamed_numeric_axis_considers_both_orders(features, expected, feature_dims):
    alignment = DrawAlignment({"feature": features}, feature_dims)
    node = {"id": "w", "name": "w", "shape": (2,), "dims": []}
    draws = xr.Dataset(
        {"w": (("chain", "draw", "component"), [[[10.0, 90.0]]])},
        coords={"component": [2, 1]},
    )
    assert alignment.axes(draws, node)["component"].model_rows == expected


def test_an_unrelated_set_of_model_labels_cannot_establish_a_variable_order():
    alignment = DrawAlignment({"city": ["south", "north"]}, {})
    node = {"id": "w", "name": "w", "shape": (2,), "dims": []}
    draws = xr.Dataset(
        {"w": (("chain", "draw", "city"), [[[10.0, 90.0]]])},
        coords={"city": ["north", "south"]},
    )
    assert alignment.axes(draws, node)["city"].model_rows is None


@pytest.mark.parametrize(("dims", "expected"), [([], None), (["w_dim_0"], [1, 0])])
def test_model_dimension_with_an_arviz_generated_name(dims, expected):
    dim = "w_dim_0"
    alignment = DrawAlignment({dim: [1, 0]}, {"w": {dim}})
    node = {"id": "w", "name": "w", "shape": (2,), "dims": dims}
    draws = xr.Dataset(
        {"w": (("chain", "draw", dim), [[[10.0, 90.0]]])},
        coords={dim: [0, 1]},
    )
    assert alignment.axes(draws, node)[dim].model_rows == expected


@pytest.mark.parametrize("dim", ["site", "component"])
def test_unbound_feature_labels_conflict_with_another_model_order(dim):
    alignment = DrawAlignment({"feature": ["B", "A"], "site": ["A", "B"]}, {"w": {"feature"}})
    node = {"id": "w", "name": "w", "shape": (2,), "dims": []}
    draws = xr.Dataset(
        {"w": (("chain", "draw", dim), [[[10.0, 90.0]]])},
        coords={dim: ["A", "B"]},
    )
    assert alignment.axes(draws, node)[dim].model_rows is None


def test_a_coordinate_attached_to_columns_cannot_identify_rows():
    alignment = DrawAlignment({"row": ["B", "A"]}, {})
    node = {"id": "m", "name": "m", "shape": (2, 2), "dims": ["row", "col"]}
    draws = xr.Dataset(
        {"m": (("chain", "draw", "row", "col"), np.zeros((1, 1, 2, 2)))},
        coords={"row": ("col", ["A", "B"])},
    )
    row = alignment.axes(draws, node)["row"]
    assert row.labels is None
    assert row.model_rows is None
