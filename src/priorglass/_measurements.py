"""Pair a recorded Normal measurement with its modeled value and fixed error scale."""

from pytensor.tensor.random.basic import NormalRV

from ._expressions import array_constant
from ._model import data_array
from ._time import numeric_values


def describe_measurements(
    model, nodes, draws, inference_groups, alignment, constants, describe_axis, publication
):
    by_id = {node["id"]: node for node in nodes}
    for node in nodes:
        distribution = node["distribution"]
        if (
            node["role"] != "Observed"
            or not distribution
            or not isinstance(model[node["name"]].owner.op, NormalRV)
            or len(node["dims"]) != 1
            or (publication.selective and not publication.full_rows(node))
        ):
            continue
        (dim,) = node["dims"]
        labels = model.coords.get(dim)
        if labels is None or not len(labels) or tuple(node["shape"] or ()) != (len(labels),):
            continue
        mean, sigma = distribution["parameters"]
        mean = mean.get("tree", {})
        latent = by_id.get(mean["id"]) if mean.get("op") == "ref" else None
        if (
            latent is None
            or latent["role"] not in {"Free", "Deterministic"}
            or latent["dims"] != [dim]
            or tuple(latent["shape"] or ()) != (len(labels),)
        ):
            continue
        scale = sigma.get("tree", {})
        if scale.get("op") == "ref":
            fixed = by_id[scale["id"]]
            # Unlabeled data follow the likelihood's positional order.
            if (
                fixed["role"] != "Data"
                or fixed["dims"] not in ([], [None], [dim])
                or (publication.selective and not publication.full_rows(fixed))
            ):
                continue
            errors = data_array(model[fixed["name"]])
        else:
            errors = array_constant(scale, constants)
        if (
            errors is None
            or errors.shape != (len(labels),)
            or errors.dtype.kind not in "iuf"
            or (errors <= 0).any()
        ):
            continue
        errors, valid = numeric_values(errors)
        if not valid.all():
            continue

        observed = data_array(model.rvs_to_values[model[node["name"]]])
        if observed is None or observed.dtype.kind not in "biuf":
            continue
        numeric, valid = numeric_values(observed)
        sources = {}
        for group, samples in draws.get(latent["id"], {}).items():
            saved = alignment.axes(inference_groups.get(group), latent)[dim]
            if saved.model_rows is not None and any(
                value is not None for series in samples["values"] for value in series
            ):
                sources[group] = saved.model_rows
        node["measurements"] = {
            "axis": {"name": dim, **describe_axis(labels, dim=dim)},
            "latent": latent["id"],
            "observed": [
                float(value) if ok else None for value, ok in zip(numeric, valid, strict=True)
            ],
            "standard_errors": errors.tolist(),
            "sources": sources,
        }
