"""Choose one graph preview per model variable from the exported descriptions."""

from itertools import zip_longest
from math import prod

_GROUP_ROWS = 4


def _dimensions(node):
    shape = node["shape"]
    if not shape:
        return None
    sizes = [str(size) if size is not None else "?" for size in shape]
    dims = node["dims"][: len(shape)]
    if not any(dim is not None for dim in dims):
        return " × ".join(sizes)
    return " · ".join(
        f"{dim if dim is not None else f'Axis {i + 1}'} × {size}"
        for i, (dim, size) in enumerate(zip_longest(dims, sizes))
    )


def _distribution(node):
    distribution = node["distribution"]
    if not distribution:
        return None
    family = distribution["family"]
    parameters = distribution.get("parameters") or []
    if not parameters or any(
        p.get("note") or not p.get("expression") or p["name"].startswith("Parameter ")
        for p in parameters
    ):
        return family
    return f"{family}({', '.join(p['expression'] for p in parameters)})"


def _preview(*lines, kind=None, source=None):
    return {"lines": [line for line in lines if line], "kind": kind, "source": source}


def _free_preview(node, parents, group, draws, dims):
    distribution = _distribution(node)
    if group:
        dim = next((name for name in node["dims"] if name), None)
        name = f"{dim} ×" if dim else "Groups ×"
        dims = f"{name} {len(group['labels'])}"
    chart = node["chart"]
    if chart:
        source = "Model prior"
        if "axes" in chart:
            axes = chart["axes"]
            selection = ", ".join(f"{axis['name']}={axis['labels'][0]}" for axis in axes)
            unit = chart["curves"][chart["indices"][0]]["kind"]
            count = prod(len(axis["labels"]) for axis in axes)
            return _preview(
                distribution,
                dims,
                f"{selection} (1 of {count})",
                kind="prior",
                source=f"Model prior · {unit}",
            )
        if node["shape"]:
            source = "Shared prior"
        unit = chart["kind"]
        return _preview(distribution, dims, kind="prior", source=f"{source} · {unit}")
    details = " · ".join(filter(None, (dims, "conditional" if parents else None)))
    forest = draws.get("posterior", {}).get("forest")
    if (
        group
        and forest
        and forest["group"] is not None
        and len(forest["rows"]) == len(group["labels"]) <= _GROUP_ROWS
    ):
        probability = forest["probability"]
        return _preview(
            distribution, details, kind="forest", source=f"Posterior · {probability:.0%} HDI"
        )
    if node["shape"] == [] and not group:
        for source in ("posterior", "prior"):
            draw = draws.get(source)
            if draw and any(value is not None for value in draw["values"][0]):
                kind = "posterior" if source == "posterior" else "priorDraws"
                return _preview(distribution, details, kind=kind, source=f"{source.title()} draws")
    return _preview(distribution, details)


def describe_previews(description):
    draws = description.get("draws", {})
    groups = description.get("relationships", {}).get("group_summaries", {})
    coefficients = {
        coefficient: group
        for group in reversed(groups.values())
        for coefficient in group["coefficients"]
    }
    children = {edge["target"] for edge in description["edges"]}
    for node in description["nodes"]:
        node_id = node["id"]
        role = node["role"]
        dims = _dimensions(node)
        if role == "Free":
            sources = draws.get(node_id, {})
            forest = sources.get("posterior", {}).get("forest", {})
            group = groups.get(forest.get("group"), coefficients.get(node_id))
            preview = _free_preview(node, node_id in children, group, sources, dims)
        elif node_id in groups:
            group = groups[node_id]
            count = len(group["labels"])
            preview = _preview(f"{count} groups", dims)
            if "counts" in group and 0 < count <= _GROUP_ROWS:
                preview.update(kind="counts", source="Rows per group")
        elif role in {"Data", "Observed"}:
            observed = role == "Observed"
            label = "Observed" if observed else "Data"
            distribution = node["distribution"]
            family = f"{distribution['family']} likelihood" if observed and distribution else None
            summary = node["summary"]
            preview = _preview(family or label, dims)
            if summary and summary["histogram"]:
                preview.update(
                    kind="histogram", source=f"{label} · n={summary['stats']['count']:,}"
                )
        else:
            label = "Log probability contribution" if role == "Potential" else "Deterministic"
            preview = _preview(
                node["formula"] or label, dims or (label if role == "Potential" else None)
            )
        node["card"] = preview
