"""Identify saved probabilities that can be read in Categorical likelihood order."""


def _has_probability_vector(values, category_count):
    # The draw payload stores a series per cell, grouped by observation row.
    for start in range(0, len(values), category_count):
        for vector in zip(*values[start : start + category_count], strict=True):
            # Use the same tolerance as the inspector's retained draw check.
            if all(value is not None and 0 <= value <= 1 for value in vector) and (
                abs(sum(vector) - 1) < 1e-6
            ):
                return True
    return False


def describe_categories(model, nodes, draws, idata, alignment, describe_axis):
    by_id = {node["id"]: node for node in nodes}
    for node in nodes:
        distribution = node["distribution"]
        if (
            node["role"] != "Observed"
            or not distribution
            or distribution["family"] != "Categorical"
        ):
            continue
        parameter = (distribution["parameters"] or [{}])[0].get("tree", {})
        probabilities = by_id.get(parameter.get("id")) if parameter.get("op") == "ref" else None
        if probabilities is None:
            continue
        dims, shape = probabilities["dims"], probabilities["shape"]
        if (
            shape is None
            or len(dims) != len(shape)
            or len(dims) not in (1, 2)
            or any(dim is None or not length for dim, length in zip(dims, shape, strict=True))
            or len(set(dims)) != len(dims)
            or (
                len(dims) == 2
                and (
                    node["dims"] not in ([], [None], dims[:-1])
                    or list(shape[:-1]) != list(node["shape"] or [])
                )
            )
        ):
            continue

        axes = []
        for dim, length in zip(dims, shape, strict=True):
            coords = model.coords.get(dim)
            labels = describe_axis(range(length) if coords is None else coords)["labels"]
            axes.append({"name": dim, "labels": labels})
        if any(len(axis["labels"]) != length for axis, length in zip(axes, shape, strict=True)):
            continue

        source_id = probabilities["id"]
        sources = {}
        for group, samples in draws.get(source_id, {}).items():
            saved_axes = alignment.axes(getattr(idata, group), probabilities)
            if all(axis.model_rows is not None for axis in saved_axes.values()) and (
                _has_probability_vector(samples["values"], shape[-1])
            ):
                sources[group] = [saved_axes[dim].model_rows for dim in dims]
        node["categories"] = {"variable": source_id, "axes": axes, "sources": sources}
