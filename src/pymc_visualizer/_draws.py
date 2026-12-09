"""Extract bounded numeric draws and their coordinates from InferenceData."""

import operator
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from arviz import InferenceData, hdi
from xarray import DataArray

from ._coordinates import (
    axis_coordinates,
    coordinate_keys,
    describe_time_axis,
    model_positions,
)
from ._expressions import differential_equation

_FOREST_PROBABILITY = 0.94


def generated_dim(node, position):
    return f"{node['name']}_dim_{position}"


def axis_positions(array, node, *, axes=None, shape=None):
    """Match saved dimension names to model positions, leaving ambiguous positions unset.

    Return None if the dimensions cannot have the model shape. Storage order
    can display draws but does not identify a positional index in a model expression.
    """
    axes = array.dims if axes is None else axes
    shape = node["shape"] if shape is None else shape
    declared = node["dims"]
    positions = dict.fromkeys(axes)
    if (
        shape is None
        or len(axes) != len(shape)
        or len(positions) != len(axes)
        or len(declared) > len(axes)
        or any(array.sizes[dim] == 0 for dim in axes)
    ):
        return None

    # Declared names take precedence over ArviZ's generated name for an unnamed axis.
    named = set(declared) - {None}
    pending = defaultdict(list)
    for position, size in enumerate(shape):
        dim = declared[position] if position < len(declared) else None
        if dim is None:
            generated = generated_dim(node, position)
            if generated not in positions or generated in named:
                pending[size].append(position)
                continue
            dim = generated
        if (
            dim not in positions
            or positions[dim] is not None
            or size not in (None, array.sizes[dim])
        ):
            return None
        positions[dim] = position

    available = defaultdict(list)
    for dim, position in positions.items():
        if position is None:
            available[array.sizes[dim]].append(dim)

    # Count the remaining axes of each size. A unique size match (or the only
    # axis left for an unknown size) is independent of the stored dimension order.
    unknown_sizes = pending.pop(None, [])
    for size, slots in pending.items():
        candidates = available[size]
        if len(candidates) < len(slots):
            return None
        if len(candidates) == len(slots) == 1:
            positions[candidates[0]] = slots[0]
    if len(unknown_sizes) == 1:
        candidates = [
            dim
            for size, dims in available.items()
            if len(dims) > len(pending.get(size, ()))
            for dim in dims
        ]
        if len(candidates) == 1:
            positions[candidates[0]] = unknown_sizes[0]
    return positions


def model_order(positions):
    """Return saved axes in model order only when every position is established."""
    if positions is None or None in positions.values():
        return None
    return sorted(positions, key=positions.__getitem__)


def draw_axis_positions(draws, node):
    if "chain" not in draws.dims or "draw" not in draws.dims or draws.dtype.kind not in "biuf":
        return None
    axes = [dim for dim in draws.dims if dim not in {"chain", "draw"}]
    return axis_positions(draws, node, axes=axes)


@dataclass
class _DrawAxis:
    position: int | None
    labels: Iterable | None
    model_rows: list[int] | None
    has_model_labels: bool


class DrawAlignment:
    """Resolve each saved variable once per export for previews and model calculations."""

    def __init__(self, coords, feature_dims):
        self.coords = coords
        self.feature_dims = feature_dims
        self._axes = {}

    def axes(self, dataset, node):
        key = (id(dataset), node["id"])
        if key not in self._axes:
            array = dataset[node["name"]]
            positions = draw_axis_positions(array, node)
            self._axes[key] = (
                None
                if positions is None
                else {
                    dim: self.axis(array, node, dim, positions[dim])
                    for dim in model_order(positions) or positions
                }
            )
        return self._axes[key]

    def axis(self, array, node, dim, position, *, related_dims=()):
        """Resolve a saved axis for either a draw array or a predictive input."""
        saved_labels = axis_coordinates(array, dim, allow_positions=False)
        labels = self.coords.get(dim)
        declared = dim in node["dims"]
        related = set(related_dims).union(self.feature_dims.get(node["id"], ()))
        if saved_labels is None:
            # xarray supplies virtual offsets for a dimension without a coordinate.
            # They describe storage order and cannot recover missing model labels.
            labeled = labels is not None or any(
                self.coords.get(name) is not None for name in related
            )
            rows = None if labeled else list(range(array.sizes[dim]))
            return _DrawAxis(position, saved_labels, rows, False)
        generated = generated_dim(node, position)
        if declared or (dim in related and dim != generated):
            # A declared or structurally related name establishes the label convention.
            rows = model_positions(saved_labels, labels)
        else:
            rows = self._inferred_rows(saved_labels, dim, generated, related)
        return _DrawAxis(position, saved_labels, rows, declared and labels is not None)

    def _inferred_rows(self, saved_labels, dim, generated, related):
        rows = model_positions(saved_labels)
        verified = rows is not None
        # A generated ordinal axis can only collide with its own name. An axis
        # renamed by a caller could have inherited any matching model coordinate.
        names = (dim,) if dim == generated and (verified or dim in related) else self.coords
        for name in names:
            labels = self.coords.get(name)
            if labels is None or (order := model_positions(saved_labels, labels)) is None:
                continue
            if rows is not None and rows != order:
                return None
            rows = order
            # Unrelated labels can exclude an interpretation but cannot establish it.
            if name in related:
                verified = True
        return rows if verified else None


def select_draws(draws, axes, limit):

    draws_per_chain = draws.sizes["draw"]
    total = draws.sizes["chain"] * draws_per_chain
    if total == 0:
        return None

    # Pair chain and draw indexers along the same dimension to read only selected draws.
    sample_dim = "_report_sample"
    while sample_dim in draws.dims or sample_dim in draws.coords:
        sample_dim += "_"
    indices = np.linspace(0, total - 1, num=min(total, limit), dtype=np.intp)
    selected = draws.isel(
        chain=DataArray(indices // draws_per_chain, dims=sample_dim),
        draw=DataArray(indices % draws_per_chain, dims=sample_dim),
    )
    return total, selected.transpose(sample_dim, *axes).values


def _numeric_draws(raw):
    numeric = raw.astype(np.float64, copy=False)
    valid = np.isfinite(numeric)
    if raw.dtype.kind in "iu" and raw.itemsize >= 8:
        valid &= np.abs(numeric) < 2**53
    return numeric, valid


def _solver_time(solver, axes, state_descriptor):
    time_axis, state_axis = axes.values()
    if (
        (time_axis.position, state_axis.position) != (0, 1)
        or time_axis.model_rows is None
        or solver.n_times < 2
    ):
        return None
    if state_axis.model_rows is None:
        # A path uses one saved state across all times. Without model labels,
        # distinct saved labels suffice to select that state in the report.
        if state_axis.has_model_labels or state_axis.labels is None:
            return None
        keys = set(coordinate_keys(state_descriptor))
        if None in keys or len(keys) != len(state_descriptor["labels"]):
            return None
    times = np.asarray(solver.times, dtype=float)
    if not np.isfinite(times).all() or np.unique(times).size != times.size:
        return None
    order = np.argsort(times)
    return {
        "scale": "numeric",
        "x": times[order].tolist(),
        "rows": [time_axis.model_rows[index] for index in order],
    }


def _draw_payload(draws, axes, limit, describe_axis, solver):
    if axes is None:
        return None
    selection = select_draws(draws, axes, limit)
    if selection is None:
        return None
    total, samples = selection
    numeric, valid = _numeric_draws(samples.reshape(samples.shape[0], -1).T)
    if not valid.all():
        numeric = numeric.astype(object)
        numeric[~valid] = None

    descriptors = []
    time = None
    for dim, saved in axes.items():
        labels = saved.labels if saved.labels is not None else range(draws.sizes[dim])
        axis = {"position": saved.position, "name": str(dim), **describe_axis(labels)}
        if saved.labels is None:
            axis["saved_keys"] = None
        if len(axes) == 1:
            time = describe_time_axis(axis)
        if not saved.has_model_labels:
            if saved.model_rows is None:
                # These labels can identify another saved cell but not a model ordinal.
                axis["saved_coordinates"] = True
            else:
                # Keep the saved label, with the corresponding model index as its key.
                indices = [0] * len(saved.model_rows)
                for position, row in enumerate(saved.model_rows):
                    indices[row] = position
                model_keys = coordinate_keys(describe_axis(indices))
                saved_keys = coordinate_keys(axis)
                if saved.labels is not None and model_keys != saved_keys:
                    axis["saved_keys"] = saved_keys
                axis["keys"] = model_keys
        descriptors.append(axis)
    if solver is not None and len(axes) == 2:
        time = _solver_time(solver, axes, descriptors[1])
    payload = {"total": total, "axes": descriptors, "values": numeric.tolist()}
    if time is not None:
        payload["time"] = time
    return payload


def describe_draws(model, nodes, idata, max_draws, alignment, describe_axis):
    limit = operator.index(max_draws)
    if limit < 0:
        raise ValueError("max_draws must be nonnegative")
    if idata is None or limit == 0:
        return {}
    if not isinstance(idata, InferenceData):
        raise TypeError("idata must be an ArviZ InferenceData object")

    results = {}
    for group in ("posterior", "prior"):
        dataset = getattr(idata, group, None)
        if dataset is None:
            continue
        for node in nodes:
            name = node["name"]
            if node["role"] not in {"Free", "Deterministic"} or name not in dataset.data_vars:
                continue
            payload = _draw_payload(
                dataset[name],
                alignment.axes(dataset, node),
                limit,
                describe_axis,
                differential_equation(model[name]) if node["role"] == "Deterministic" else None,
            )
            if payload is not None:
                results.setdefault(node["id"], {})[group] = payload
    return results


def describe_forests(nodes, draws, idata, group_summaries):
    """Add coordinate summaries from the full supplied posterior."""
    dataset = getattr(idata, "posterior", None)
    if not draws or dataset is None:
        return
    observed_dims = {dim for node in nodes if node["role"] == "Observed" for dim in node["dims"]}
    for node in nodes:
        posterior = draws.get(node["id"], {}).get("posterior")
        if not posterior or len(posterior["axes"]) != 1 or posterior["total"] < 2:
            continue
        axis = posterior["axes"][0]
        dim = axis["name"]
        labels = coordinate_keys(axis)
        positions = {label: index for index, label in enumerate(labels)}
        if None in positions or len(positions) != len(labels) or len(labels) < 2:
            continue
        group_id = next(
            (
                group_id
                for group_id, group in group_summaries.items()
                if not axis.get("saved_coordinates")
                and node["id"] in group["coefficients"]
                and len(group["labels"]) == len(labels)
                and set(coordinate_keys(group)) == positions.keys()
            ),
            None,
        )
        samples = dataset[node["name"]]
        if group_id is None and (axis.get("saved_keys", ()) is None or dim in observed_dims):
            continue
        group = group_summaries.get(group_id)
        order = coordinate_keys(group) if group is not None else labels
        rows = []
        for label in order:
            index = positions[label]
            raw = samples.isel({dim: index}).values.reshape(-1)
            numeric, valid = _numeric_draws(raw)
            values = numeric[valid]
            if values.size < 2:
                continue
            with np.errstate(over="ignore"):
                low, high = hdi(values, hdi_prob=_FOREST_PROBABILITY)
                median = np.median(values)
            if np.isfinite(median):
                rows.append(
                    {
                        "index": index,
                        "lower": float(low),
                        "median": float(median),
                        "upper": float(high),
                    }
                )
        if len(rows) >= 2:
            posterior["forest"] = {
                "probability": _FOREST_PROBABILITY,
                "group": group_id,
                "rows": rows,
            }
