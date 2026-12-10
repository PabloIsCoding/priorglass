"""Identify probability axes and probabilities in Categorical likelihood order."""

from pytensor.tensor.random.basic import CategoricalRV, DirichletRV, MultinomialRV


def probability_events(model, nodes):
    """Find Dirichlet variables and named category probability parameters."""
    events = set()
    for node in nodes:
        owner = model.named_vars[node["name"]].owner
        if owner is None:
            continue
        op = owner.op
        if isinstance(op, DirichletRV):
            events.add(node["id"])
        if not isinstance(op, CategoricalRV | MultinomialRV) or not node["distribution"]:
            continue
        for parameter in node["distribution"]["parameters"] or ():
            tree = parameter.get("tree", {})
            if parameter["name"] == "p" and tree.get("op") == "ref":
                events.add(tree["id"])

    return events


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


def describe_categories(
    model, nodes, draws, inference_groups, alignment, describe_axis, publication
):
    by_id = {node["id"]: node for node in nodes}
    for node in nodes:
        distribution = node["distribution"]
        if (
            node["role"] != "Observed"
            or not distribution
            or not isinstance(model[node["name"]].owner.op, CategoricalRV)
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
            labels = describe_axis(range(length) if coords is None else coords, dim=dim)["labels"]
            axes.append({"name": dim, "labels": labels})
        if any(len(axis["labels"]) != length for axis, length in zip(axes, shape, strict=True)):
            continue

        source_id = probabilities["id"]
        sources = {}
        for group, samples in draws.get(source_id, {}).items():
            saved_axes = alignment.axes(inference_groups.get(group), probabilities)
            if all(axis.model_rows is not None for axis in saved_axes.values()) and (
                _has_probability_vector(samples["values"], shape[-1])
            ):
                sources[group] = [saved_axes[dim].model_rows for dim in dims]
        if sources or publication.allows("coordinate_labels", dims[-1]):
            node["categories"] = {"variable": source_id, "axes": axes, "sources": sources}


def _cumulative_probabilities(tree, graph, rank):
    """Recognize adjacent differences along the last axis of a probability table."""
    if tree.get("op") != "sub" or len(tree["args"]) != 2:
        return None
    inputs = []
    for operand, bounds in zip(tree["args"], (("1", None), (None, "-1")), strict=True):
        if operand["op"] != "index" or len(operand["args"]) != rank + 1:
            return None
        base, *leading, category = operand["args"]
        if base["op"] != "ref" or any(
            axis != {"op": "slice", "args": [None, None, None]} for axis in leading
        ):
            return None
        expected = [None if bound is None else {"op": "literal", "text": bound} for bound in bounds]
        if category != {"op": "slice", "args": [*expected, None]}:
            return None
        inputs.append(base["id"])
    if inputs[0] == inputs[1]:
        base = graph[inputs[0]].get("formula_tree", {})
        if base.get("op") == "concatenate" and base["options"]["axis"] in (-1, rank - 1):
            return inputs[0]
    return None


def category_relationship_notes(graph):
    """Explain category-axis formulas that the scalar relationship grid cannot plot."""
    notes = {}
    for node in graph.values():
        if not (categories := node.get("categories")):
            continue
        probabilities = graph[categories["variable"]]
        if not (tree := probabilities.get("formula_tree")):
            continue
        axes = categories["axes"]
        count = len(axes[-1]["labels"])
        where = f" for a {axes[0]['name']}" if len(axes) == 2 else ""
        panel = f"Category probabilities on {node['name']}"
        if "posterior" in categories["sources"]:
            guidance = f"In After fitting, open {panel} to see all {count} probabilities{where}."
        elif "prior" in categories["sources"]:
            guidance = f"Open {panel} to see all {count} probabilities{where} from prior draws."
        else:
            guidance = f"Open {panel} for the labels and to view probabilities with aligned draws."
        note = (
            "This calculation works across a category axis. "
            f"A relationship plot needs one value per predictor setting. {guidance}"
        )
        notes.setdefault(probabilities["id"], note)
        if cumulative := _cumulative_probabilities(tree, graph, len(axes)):
            notes.setdefault(cumulative, note)
    return notes
