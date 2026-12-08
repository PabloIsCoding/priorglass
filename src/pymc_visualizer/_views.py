"""Recover ordered observations from row-wise switchpoint models."""

import numpy as np
from pytensor.compile.ops import ViewOp
from pytensor.tensor.subtensor import AdvancedIncSubtensor

from ._expressions import array_constant, expression_text
from ._model import data_array


def _imputation_masks(model):
    """Find observed masks in deterministics that rejoin observed and imputed rows."""
    observed, free = set(model.observed_RVs), set(model.free_RVs)
    masks = {}
    for variable in model.deterministics:
        joined = variable.owner
        if joined and isinstance(joined.op, ViewOp):
            joined = joined.inputs[0].owner
        if not (
            joined
            and isinstance(joined.op, AdvancedIncSubtensor)
            and joined.op.set_instead_of_inc
            and len(joined.inputs) == 3
        ):
            continue
        remainder, measured, observed_index = joined.inputs
        partial = remainder.owner
        if not (
            measured in observed
            and partial
            and isinstance(partial.op, AdvancedIncSubtensor)
            and partial.op.set_instead_of_inc
            and len(partial.inputs) == 3
            and partial.inputs[1] in free
        ):
            continue
        present = data_array(observed_index)
        missing = data_array(partial.inputs[2])
        if (
            present is not None
            and missing is not None
            and present.dtype.kind == missing.dtype.kind == "b"
            and present.ndim == 1
            and np.array_equal(present, ~missing)
        ):
            masks.setdefault(measured, []).append(present)
    return masks


def describe_switch_views(model, nodes, constants, include_rows):
    names = {node["id"]: node["name"] for node in nodes}
    scalar_ids = {node["id"] for node in nodes if node["shape"] == []}
    imputation_masks = _imputation_masks(model) if include_rows else {}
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
        if any(np.array_equal(mask, present) for present in imputation_masks.get(variable, ())):
            ordered = [None] * len(axis)
            for row, value in zip(np.flatnonzero(mask), values.tolist(), strict=True):
                ordered[row] = value
            node["ordered_observations"] = {"x": axis.tolist(), "y": ordered}
        else:
            node["ordered_observations"] = {"x": axis[mask].tolist(), "y": values.tolist()}
