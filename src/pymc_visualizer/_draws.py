"""Extract bounded numeric draws and their coordinates from InferenceData."""

import operator

import numpy as np
from arviz import InferenceData, hdi
from xarray import DataArray

_FOREST_PROBABILITY = 0.94


def draw_axes(draws, node):
    if "chain" not in draws.dims or "draw" not in draws.dims or draws.dtype.kind not in "biuf":
        return None

    axes = [dim for dim in draws.dims if dim not in {"chain", "draw"}]
    shape = node["shape"]
    declared = node["dims"]
    named_axes = [dim for dim in declared if dim is not None]
    if (
        shape is None
        or len(shape) != len(axes)
        or len(declared) > len(axes)
        or len(set(axes)) != len(axes)
        or len(set(named_axes)) != len(named_axes)
        or not set(named_axes).issubset(axes)
    ):
        return None

    # Match declared axes by name and use dataset order for unnamed axes.
    unnamed = iter(dim for dim in axes if dim not in named_axes)
    declared = declared + [None] * (len(axes) - len(declared))
    axes = [dim if dim is not None else next(unnamed) for dim in declared]
    sizes = [draws.sizes[dim] for dim in axes]
    if any(
        size == 0 or expected not in (None, size)
        for expected, size in zip(shape, sizes, strict=True)
    ):
        return None
    return axes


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


def _draw_payload(draws, node, limit):
    axes = draw_axes(draws, node)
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

    return {
        "total": total,
        "axes": [
            {"name": str(dim), "labels": [str(label) for label in draws[dim].values]}
            for dim in axes
        ],
        "values": numeric.tolist(),
    }


def describe_draws(nodes, idata, max_draws):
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
            payload = _draw_payload(dataset[name], node, limit)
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
        dim, labels = axis["name"], axis["labels"]
        positions = {label: index for index, label in enumerate(labels)}
        if len(positions) != len(labels) or len(labels) < 2:
            continue
        group_id = next(
            (
                group_id
                for group_id, group in group_summaries.items()
                if node["id"] in group["coefficients"]
                and len(group["labels"]) == len(labels)
                and set(group["labels"]) == positions.keys()
            ),
            None,
        )
        samples = dataset[node["name"]]
        if group_id is None and (dim not in samples.coords or dim in observed_dims):
            continue
        order = group_summaries[group_id]["labels"] if group_id is not None else labels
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
