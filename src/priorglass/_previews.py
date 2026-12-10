"""Choose graph previews from the exported descriptions."""

from itertools import zip_longest
from math import prod

from ._expressions import expression_text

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
    args = [param.get("compact_expression", param["expression"]) for param in parameters]
    return f"{family}({', '.join(args)})"


def _compact_parameters(distribution, names):
    for parameter in distribution.get("parameters") or ():
        if tree := parameter.get("tree"):
            compact = expression_text(tree, names, compact=True)
        elif component := parameter.get("distribution"):
            _compact_parameters(component, names)
            params = component.get("parameters") or ()
            if not any("compact_expression" in param for param in params):
                continue
            args = [
                f"{param['name']}={param.get('compact_expression', param['expression']) or '?'}"
                for param in params
            ]
            compact = f"{component['family']}({', '.join(args)})"
        else:
            continue
        if compact != parameter["expression"]:
            parameter["compact_expression"] = compact


def _preview(*lines, kind=None, source=None):
    return {"lines": [line for line in lines if line], "kind": kind, "source": source}


def _free_preview(node, parents, group, dims):
    distribution = _distribution(node)
    if group:
        dim = next((name for name in node["dims"] if name), None)
        name = f"{dim} ×" if dim else "Groups ×"
        dims = f"{name} {len(group['labels'])}"
    if node["chart"]:
        return _preview(distribution, dims)
    details = " · ".join(filter(None, (dims, "conditional" if parents else None)))
    return _preview(distribution, details)


def _coordinate_label(axes, row):
    labels = []
    for axis in reversed(axes):
        row, index = divmod(row, len(axis["labels"]))
        labels.append(f"{axis['name']}={axis['labels'][index]}")
    return ", ".join(reversed(labels))


def _prior_preview(node, preview):
    chart = node["chart"]
    lines = preview["lines"]
    if "axes" in chart:
        axes = chart["axes"]
        count = prod(len(axis["labels"]) for axis in axes)
        lines = [*lines, f"{_coordinate_label(axes, 0)} (1 of {count})"]
        unit = chart["curves"][chart["indices"][0]]["kind"]
        source = "Model prior"
    else:
        unit = chart["kind"]
        source = "Shared prior" if node["shape"] else "Model prior"
    return _preview(*lines, kind="prior", source=f"{source} · {unit}")


def _draw_preview(node, group, draws, preview, source):
    draw = draws.get(source, {})
    forest = draw.get("forest")
    if (
        group
        and forest
        and forest["group"] is not None
        and len(forest["rows"]) == len(group["labels"]) <= _GROUP_ROWS
    ):
        probability = forest["probability"]
        return {**preview, "kind": "forest", "source": f"Posterior · {probability:.0%} HDI"}
    if not draw or (source == "prior" and node["shape"]):
        return None
    for row, values in enumerate(draw["values"]):
        if not any(value is not None for value in values):
            continue
        kind = "posterior" if source == "posterior" else "priorDraws"
        card = _preview(
            *preview["lines"],
            _coordinate_label(draw["axes"], row),
            kind=kind,
            source=f"{source.title()} draws",
        )
        return {**card, "draw_row": row}
    return None


def describe_previews(description):
    draws = description.get("draws", {})
    groups = description.get("relationships", {}).get("group_summaries", {})
    coefficients = {
        coefficient: group
        for group in reversed(groups.values())
        for coefficient in group["coefficients"]
    }
    children = {edge["target"] for edge in description["edges"]}
    names = {node["id"]: node["name"] for node in description["nodes"]}
    for node in description["nodes"]:
        node_id = node["id"]
        role = node["role"]
        if tree := node.get("formula_tree"):
            compact = expression_text(tree, names, compact=True)
            if compact != node["formula"]:
                node["compact_formula"] = compact
        if distribution := node["distribution"]:
            _compact_parameters(distribution, names)
        dims = _dimensions(node)
        sources = draws.get(node_id, {})
        group = None
        if role == "Free":
            forest = sources.get("posterior", {}).get("forest", {})
            group = groups.get(forest.get("group"), coefficients.get(node_id))
            preview = _free_preview(node, node_id in children, group, dims)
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
                node.get("compact_formula", node["formula"]) or label,
                dims or (label if role == "Potential" else None),
            )
        card = preview
        if role == "Free" and node["chart"]:
            card = _prior_preview(node, preview)
        elif not preview["kind"]:
            card = _draw_preview(node, group, sources, preview, "prior") or preview
        node["card"] = card
        fitted = _draw_preview(node, group, sources, preview, "posterior")
        if fitted:
            node["fitted_card"] = fitted
