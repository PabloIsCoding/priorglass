"""Extract bounded numeric draws and their coordinates from inference groups."""

import operator
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from arviz import hdi
from xarray import DataArray

from ._coordinates import (
    axis_coordinates,
    coordinate_keys,
    model_positions,
)
from ._time import nullable_values, numeric_values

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


def _draw_payload(
    draws, axes, limit, describe_axis, time_axes, node, publication, probability_event
):
    if axes is None:
        return None
    selection = select_draws(draws, axes, limit)
    if selection is None:
        return None
    total, samples = selection
    numeric, valid = numeric_values(samples.reshape(samples.shape[0], -1).T)
    if publication.selective and not valid.any():
        return None

    descriptors = []
    for dim, saved in axes.items():
        storage_order = list(range(draws.sizes[dim]))
        order = (
            {"model_order": saved.model_rows}
            if saved.position is not None
            and saved.model_rows is not None
            and saved.model_rows != storage_order
            else {}
        )
        labels = saved.labels if saved.labels is not None else range(draws.sizes[dim])
        if not publication.allows("coordinate_labels", dim):
            if saved.position is not None and saved.model_rows is not None:
                labels = np.argsort(saved.model_rows).tolist()
                axis = describe_axis(labels)
            else:
                axis = {"labels": list(map(str, range(len(labels)))), "keys": [None] * len(labels)}
            descriptors.append({"position": saved.position, "name": str(dim), **order, **axis})
            continue
        axis = {"position": saved.position, "name": str(dim), **order, **describe_axis(labels)}
        if saved.labels is None:
            axis["saved_keys"] = None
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
    payload = {"total": total, "axes": descriptors, "values": nullable_values(numeric, valid)}
    category = None
    if probability_event:
        category = next(
            (index for index, saved in enumerate(axes.values()) if saved.position == len(axes) - 1),
            None,
        )
        if category is not None:
            payload["probability_axis"] = category
            if all(
                saved.position is not None and saved.model_rows is not None
                for saved in axes.values()
            ):
                payload["opening"] = "probabilities"
    if (
        axes
        and valid.any()
        and (
            time := time_axes.describe(
                node,
                descriptors,
                [(saved.labels, saved.model_rows) for saved in axes.values()],
                samples.shape[1:],
                draws,
                exclude=category,
            )
        )
        is not None
    ):
        payload["time"] = time
    return payload


def describe_draws(
    nodes, inference_groups, max_draws, alignment, describe_axis, time_axes, publication, events
):
    limit = operator.index(max_draws)
    if limit < 0:
        raise ValueError("max_draws must be nonnegative")
    if limit == 0:
        return {}

    results = {}
    for group in ("posterior", "prior"):
        dataset = inference_groups.get(group)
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
                time_axes,
                node,
                publication,
                node["id"] in events,
            )
            if payload is not None:
                results.setdefault(node["id"], {})[group] = payload
    return results


def _credible_interval(raw):
    numeric, valid = numeric_values(raw)
    values = numeric[valid]
    if values.size < 2:
        return None
    with np.errstate(over="ignore"):
        low, high = hdi(values, prob=_FOREST_PROBABILITY)
        median = np.median(values)
    if np.isfinite(median):
        return {"lower": float(low), "median": float(median), "upper": float(high)}
    return None


def _describe_group_matrix(node, posterior, dataset, group_summaries, alignment):
    groups = [
        group_id
        for group_id, group in group_summaries.items()
        if node["id"] in group.get("matrices", ())
    ]
    if len(groups) != 1 or posterior.get("probability_axis") is not None:
        return
    axes = alignment.axes(dataset, node)
    if any(axis.position is None or axis.model_rows is None for axis in axes.values()):
        return
    comparison = {"group": groups[0]}
    if len(posterior["values"][0]) > 1:
        full = dataset[node["name"]].transpose("chain", "draw", *axes).values
        rows = [_credible_interval(raw) for raw in full.reshape(posterior["total"], -1).T]
        if not any(rows):
            return
        comparison.update(probability=_FOREST_PROBABILITY, rows=rows)
    posterior["group_comparison"] = comparison
    posterior["opening"] = "group_coefficients"


def describe_forests(nodes, draws, inference_groups, group_summaries, alignment):
    """Add coordinate summaries from the full supplied posterior."""
    dataset = inference_groups.get("posterior")
    if not draws or dataset is None:
        return
    observed_dims = {dim for node in nodes if node["role"] == "Observed" for dim in node["dims"]}
    for node in nodes:
        posterior = draws.get(node["id"], {}).get("posterior")
        if not posterior:
            continue
        if len(posterior["axes"]) == 2:
            _describe_group_matrix(node, posterior, dataset, group_summaries, alignment)
        if len(posterior["axes"]) != 1 or posterior["total"] < 2:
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
        order = (
            coordinate_keys(group)
            if group is not None
            else [labels[index] for index in axis.get("model_order", range(len(labels)))]
        )
        rows = []
        for label in order:
            index = positions[label]
            raw = samples.isel({dim: index}).values.reshape(-1)
            if interval := _credible_interval(raw):
                rows.append({"index": index, **interval})
        if len(rows) >= 2:
            posterior["forest"] = {
                "probability": _FOREST_PROBABILITY,
                "group": group_id,
                "rows": rows,
            }
            if posterior.get("probability_axis") is None and (
                group_id is not None or len(labels) <= 12
            ):
                posterior["opening"] = "forest"
