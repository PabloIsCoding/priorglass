"""Recover ordered observations from row-wise switchpoint models."""

import numpy as np

from ._expressions import array_constant, expression_text
from ._model import data_array


def describe_switch_views(model, nodes, constants, include_rows, masks):
    names = {node["id"]: node["name"] for node in nodes}
    scalar_ids = {node["id"] for node in nodes if node["shape"] == []}
    for node in nodes:
        distribution = node["distribution"]
        if not distribution or distribution["family"] != "Poisson":
            continue
        parameter = next((p for p in distribution["parameters"] or () if p["name"] == "mu"), {})
        tree = parameter.get("tree", {})
        if tree.get("op") != "index" or len(tree["args"]) != 2:
            continue
        rate, index = tree["args"]
        mask = array_constant(index, constants)
        if rate["op"] != "switch" or mask is None or mask.ndim != 1 or mask.dtype.kind != "b":
            continue
        condition = rate["args"][0]
        if condition["op"] not in {"lt", "le", "gt", "ge", "eq", "neq"}:
            continue
        coordinates = [
            (argument, values)
            for argument in condition["args"]
            if (values := array_constant(argument, constants)) is not None
        ]
        if len(coordinates) != 1:
            continue
        coordinate, axis = coordinates[0]
        bound = next(argument for argument in condition["args"] if argument is not coordinate)
        if (
            bound.get("id") not in scalar_ids
            or axis.shape != mask.shape
            or axis.dtype.kind not in "iu"
            or np.any(np.abs(axis.astype(float)) >= 2**53)
            or not np.all(axis[1:] > axis[:-1])
        ):
            continue
        observed = node["role"] == "Observed"
        coordinate["label"] = "row coordinate"
        index["label"] = "observed rows" if observed else "selected rows"
        parameter["expression"] = expression_text(tree, names)
        if not (include_rows and observed):
            continue
        variable = model.named_vars[node["name"]]
        values = data_array(model.rvs_to_values[variable])
        if (
            values is None
            or values.shape != (np.count_nonzero(mask),)
            or not np.isfinite(values).all()
            or np.any(np.abs(values.astype(float)) >= 2**53)
        ):
            continue
        reconstruction = masks.get(variable)
        if reconstruction is not None and np.array_equal(mask, reconstruction[2]):
            ordered = [None] * len(axis)
            for row, value in zip(np.flatnonzero(mask), values.tolist(), strict=True):
                ordered[row] = value
            node["ordered_observations"] = {"x": axis.tolist(), "y": ordered}
        else:
            node["ordered_observations"] = {"x": axis[mask].tolist(), "y": values.tolist()}
