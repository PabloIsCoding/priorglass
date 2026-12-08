"""Extract report data without evaluating random variables."""

import math
import operator
import statistics

import numpy as np
from pymc.distributions.timeseries import RandomWalkRV
from pytensor.graph import ancestors
from pytensor.raise_op import Assert
from pytensor.scalar.basic import Cast, ScalarConstant, Second, Sub
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.random import basic as random_ops
from pytensor.tensor.random.op import RandomVariable
from pytensor.tensor.subtensor import Subtensor
from pytensor.tensor.variable import TensorConstant

from ._expressions import expression_text, inspect_expression, without_padding
from ._prior import model_chart
from ._shapes import ModelShapes, stored_array, vector_entry

_PARAMETER_NAMES = {
    random_ops.BernoulliRV: ("p",),
    random_ops.BetaRV: ("alpha", "beta"),
    random_ops.BinomialRV: ("n", "p"),
    random_ops.HalfNormalRV: ("loc", "sigma"),
    random_ops.NormalRV: ("mu", "sigma"),
    random_ops.PoissonRV: ("mu",),
    random_ops.StudentTRV: ("nu", "mu", "sigma"),
    random_ops.UniformRV: ("lower", "upper"),
}

_WALK_COMPONENT_PARAMETER_NAMES = {
    **_PARAMETER_NAMES,
    random_ops.ExponentialRV: ("scale",),
    random_ops.MvNormalRV: ("mu", "cov"),
}


def _equation_parameters(op, raw_params, refs, shape):
    core_dims = getattr(op, "ndims_params", None)
    if shape is None or not core_dims or len(core_dims) != len(raw_params):
        return raw_params

    params = [
        without_padding(param, refs, min_ndim=ndim)
        for param, ndim in zip(raw_params, core_dims, strict=True)
    ]
    batch_ndims = [param.ndim - ndim for param, ndim in zip(params, core_dims, strict=True)]
    raw_batch_ndims = [param.ndim - ndim for param, ndim in zip(raw_params, core_dims, strict=True)]
    omitted = max(raw_batch_ndims) - max(batch_ndims)
    for axis, length in enumerate(shape[:omitted]):
        if length in (1, None):
            # Keep the parameter with the most batch axes and the least padding.
            # On a tie, show the expanded inputs because the ranks cannot tell
            # us which parameter supplied the singleton axis.
            ranks = list(zip(raw_batch_ndims, batch_ndims, strict=True))
            highest_rank = max(ranks)
            if ranks.count(highest_rank) > 1:
                return raw_params
            index = ranks.index(highest_rank)
            params[index] = without_padding(
                raw_params[index], refs, min_ndim=raw_params[index].ndim - axis
            )
            break
    return params


def _dist_params(node):
    if not hasattr(node.op, "dist_params"):
        return None
    try:
        return node.op.dist_params(node)
    except (NotImplementedError, ValueError):
        return None


def _describe_parameters(op, params, refs, names, constants, *, nested=False):
    parameter_names = _WALK_COMPONENT_PARAMETER_NAMES if nested else _PARAMETER_NAMES
    labels = parameter_names.get(type(op), ())
    # An unfamiliar operator signature can still expose its inputs positionally.
    if len(labels) != len(params):
        label = "Operator parameter" if nested else "Parameter"
        labels = [f"{label} {index}" for index in range(1, len(params) + 1)]
    parameters = []
    for label, param in zip(labels, params, strict=True):
        tree, note = inspect_expression(param, refs, constants)
        parameters.append(
            {
                "name": label,
                "expression": expression_text(tree, names) if tree is not None else None,
                **({"tree": tree} if tree is not None else {"note": note}),
            }
        )
    return parameters


def _walk_component(label, var, refs, names):
    node = var.owner
    family = type(node.op).__name__.removesuffix("RV")
    component = {"name": label, "expression": family, "distribution": {"family": family}}
    if (raw_params := _dist_params(node)) is None:
        component["note"] = "Parameter expressions unavailable"
        return component

    shape = var.type.shape
    if isinstance(node.op, RandomVariable):
        # The resize adds one layer of leading padding for time and any
        # newly broadcast batch axes. Keep the pre-resize parameter shapes.
        raw_params = [
            without_padding(param, refs, min_ndim=param.owner.inputs[0].ndim)
            if param.owner and isinstance(param.owner.op, DimShuffle)
            else param
            for param in raw_params
        ]
        shape = shape[1:]
    params = _equation_parameters(node.op, raw_params, refs, shape)
    if type(node.op) is random_ops.MvNormalRV:
        mean, cov = params
        if (
            mean not in refs
            and mean.owner
            and isinstance(op := mean.owner.op, Elemwise)
            and isinstance(op.scalar_op, Second)
        ):
            # MvNormal broadcasts the mean against the covariance before it builds the RV.
            params = (mean.owner.inputs[1], cov)
    parameters = _describe_parameters(node.op, params, refs, names, None, nested=True)
    component["distribution"]["parameters"] = parameters
    args = [f"{param['name']}={param['expression'] or '?'}" for param in parameters]
    component["expression"] = f"{family}({', '.join(args)})"
    notes = [f"{param['name']}: {param['note']}" for param in parameters if "note" in param]
    if notes:
        component["note"] = " ".join(notes)
    return component


def _walk_step_count(steps, refs):
    while steps not in refs and steps.owner and steps.owner.inputs:
        op = steps.owner.op
        value, *indices = steps.owner.inputs
        if (
            isinstance(op, Assert)
            and op.msg == "support_shape does not match respective shape dimension"
        ):
            steps = value
        elif (
            isinstance(op, Elemwise)
            and isinstance(op.scalar_op, Cast)
            and np.dtype(value.dtype).kind in "iu"
            and np.dtype(steps.dtype).kind in "iu"
            and np.can_cast(value.dtype, steps.dtype)
        ):
            steps = value
        elif (
            isinstance(op, Subtensor)
            and value not in refs
            and value.owner
            and len(indices) == 1
            and isinstance(index := indices[0], ScalarConstant)
        ):
            # PyMC obtains the step count by stacking the support dimensions
            # and then indexing the time entry, sometimes twice.
            if (entry := vector_entry(value, int(index.data))) is None:
                break
            steps = entry
        else:
            break
    return steps


def _walk_length(steps, length, refs, names):
    term = _walk_step_count(steps, refs)

    offset = 1
    node = term.owner
    if (
        term not in refs
        and node
        and isinstance(node.op, Elemwise)
        and isinstance(node.op.scalar_op, Sub)
    ):
        # PyMC subtracts one when the walk is sized by a shape or dimension.
        size, decrement = node.inputs
        if (
            isinstance(decrement, TensorConstant)
            and decrement.ndim == 0
            and decrement.data.item() == 1
        ):
            term, offset = size, 0
    tree = None
    if length is None or any(var in refs for var in ancestors([term])):
        tree, _ = inspect_expression(term, refs)
        if tree is not None and offset:
            tree = {"op": "add", "args": [tree, {"op": "literal", "text": "1"}]}
    if tree is None and length is not None:
        tree = {"op": "literal", "text": str(length)}
    if tree is None:
        return {"name": "Length", "note": "Length is determined by the step count."}
    return {"name": "Length", "expression": expression_text(tree, names), "tree": tree}


def _walk_distribution(var, shape, refs, names):
    node = var.owner
    initial, increment, steps = node.inputs
    # Time precedes any component support axes, such as a multivariate event axis.
    axis = var.ndim - node.op.ndim_supp
    length_parameter = _walk_length(steps, shape[axis], refs, names)
    parameters = [
        _walk_component("Initial value", initial, refs, names),
        _walk_component("Increment", increment, refs, names),
        length_parameter,
    ]
    return {"family": "RandomWalk", "parameters": parameters}


def _distribution(var, refs, names, root, shape, dims, coords, constants, describe_axis):
    node = var.owner
    if node is None:
        return None, None
    op = node.op
    family = type(op).__name__.removesuffix("RV")
    if (raw_params := _dist_params(node)) is None:
        return {"family": family, "parameters": None}, None
    params = _equation_parameters(op, raw_params, refs, shape)
    chart = (
        model_chart(
            var, [without_padding(arg, refs) for arg in raw_params], dims, coords, describe_axis
        )
        if root
        else None
    )
    parameters = _describe_parameters(op, params, refs, names, constants)
    return {"family": family, "parameters": parameters}, chart


def _numeric_summary(values):
    if values.dtype.kind not in "biuf":
        return None

    finite = values[np.isfinite(values)].astype(np.float64, copy=False)
    stats = {"count": int(finite.size), "excluded": int(values.size - finite.size)}
    if not finite.size:
        return {"stats": stats, "histogram": None}

    low, high = float(finite.min()), float(finite.max())
    # Center one-sided data before scaling to retain small differences on a large baseline.
    origin = min(max(0.0, low), high)
    span = max(high - origin, origin - low)
    scaled = (finite - origin) / span if span else np.zeros_like(finite)
    with np.errstate(over="ignore"):
        std = float(scaled.std(ddof=1) * span) if finite.size > 1 else None
    # Select the middle entries in their original units. Only their midpoint needs averaging.
    middle = [(finite.size - 1) // 2, finite.size // 2]
    finite.partition(middle)
    stats.update(
        mean=float(origin + scaled.mean() * span),
        median=statistics.mean(map(float, finite[middle])),
        std=std if std is not None and math.isfinite(std) else None,
        min=low,
        max=high,
    )

    if low == high:
        histogram = {"x": [low], "y": [int(finite.size)]}
    else:
        bins = min(40, max(2, math.ceil(math.sqrt(finite.size))))
        if values.dtype.kind in "biu" and high - low < 40 and max(abs(low), abs(high)) < 2**52:
            edges = np.arange(low - 0.5, high + 1.5)
        else:
            fractions = np.linspace(0, 1, bins + 1)
            edges = np.unique((1 - fractions) * low + fractions * high)
        counts, _ = np.histogram(finite, bins=edges)
        centers = edges[:-1] / 2 + edges[1:] / 2
        histogram = {"x": centers.tolist(), "y": counts.tolist(), "width": np.diff(edges).tolist()}
    return {"stats": stats, "histogram": histogram}


def data_array(var):
    op = var.owner.op if var.owner else None
    cast = isinstance(op, Elemwise) and isinstance(op.scalar_op, Cast)
    values = stored_array(var.owner.inputs[0] if cast else var)
    return values.astype(var.dtype, copy=False) if cast and values is not None else values


def _data_details(var, include_summary):
    if (values := data_array(var)) is None:
        return None, None
    if not include_summary:
        return values.shape, None
    return values.shape, _numeric_summary(values)


def describe_model(model, max_values, constants, describe_axis):
    max_values = operator.index(max_values)
    if max_values < 0:
        raise ValueError("max_values must be nonnegative")

    variables = model.named_vars
    names = {var: name for name, var in variables.items()}
    named_variables = frozenset(names)
    ids = {name: f"v{index}" for index, name in enumerate(variables)}
    refs = {var: ids[name] for var, name in names.items()}
    names_by_id = {node_id: name for name, node_id in ids.items()}
    roles = {
        var: role
        for role, variables_in_role in (
            ("Free", model.free_RVs),
            ("Observed", model.observed_RVs),
            ("Deterministic", model.deterministics),
            ("Potential", model.potentials),
        )
        for var in variables_in_role
    }
    model_shapes = ModelShapes()
    dim_sizes = {}
    for dim, length in model.dim_lengths.items():
        if (size := model_shapes.size(length)) is not None and size >= 0:
            dim_sizes[dim] = size
    for dim, labels in model.coords.items():
        if labels is not None:
            dim_sizes.setdefault(dim, len(labels))
    nodes = []
    edges = []
    for name, var in variables.items():
        role = roles.get(var, "Data")
        dims = model.named_vars_to_dims.get(name, ())
        data_var = model.rvs_to_values[var] if role == "Observed" else var
        inputs = list(var.owner.inputs) if var.owner else []
        if role == "Observed":
            inputs.append(data_var)
        parents = {
            names[parent]
            for parent in ancestors(inputs, blockers=named_variables)
            if parent in names
        }
        edges.extend({"source": ids[parent], "target": ids[name]} for parent in sorted(parents))
        shape, summary = None, None
        if role in {"Observed", "Data"}:
            shape, summary = _data_details(data_var, include_summary=max_values > 0)
        if shape is None and (static_shape := getattr(var.type, "shape", None)) is not None:
            shape = list(static_shape)
            for index, dim in enumerate(dims[: len(shape)]):
                if shape[index] is None:
                    shape[index] = dim_sizes.get(dim)
            for axis, length in enumerate(shape):
                if length is None:
                    shape[axis] = model_shapes.axis(var, axis)
        if shape is not None:
            model_shapes.known[var] = shape
        tree, formula_note = None, None
        distribution = None
        chart = None
        if role in {"Deterministic", "Potential"}:
            tree, formula_note = inspect_expression(
                var, {key: node_id for key, node_id in refs.items() if key is not var}, constants
            )
        if role in {"Free", "Observed"}:
            if var.owner and isinstance(var.owner.op, RandomWalkRV):
                distribution = _walk_distribution(var, shape, refs, names_by_id)
            else:
                distribution, chart = _distribution(
                    var,
                    refs,
                    names_by_id,
                    not parents,
                    shape,
                    dims,
                    model.coords,
                    constants,
                    describe_axis,
                )
        nodes.append(
            {
                "id": ids[name],
                "name": name,
                "role": role,
                "dtype": getattr(var, "dtype", None),
                "dims": list(dims),
                "shape": shape,
                "formula": expression_text(tree, names_by_id) if tree is not None else None,
                **({"formula_tree": tree} if tree is not None else {}),
                **({"formula_note": formula_note} if formula_note else {}),
                "distribution": distribution,
                "chart": chart,
                "summary": summary,
            }
        )

    return {"title": model.name or "PyMC model", "nodes": nodes, "edges": edges}
