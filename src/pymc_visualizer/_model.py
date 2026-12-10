"""Extract report data without evaluating random variables."""

import math
import statistics

import numpy as np
from pymc.distributions.censored import CensoredRV
from pymc.distributions.continuous import FlatRV, HalfCauchy, HalfFlatRV
from pymc.distributions.custom import CustomDistRV, CustomSymbolicDistRV
from pymc.distributions.discrete import DiscreteUniformRV
from pymc.distributions.distribution import DiracDeltaRV
from pymc.distributions.mixture import MixtureRV
from pymc.distributions.multivariate import DirichletMultinomialRV, _LKJCholeskyCovRV
from pymc.distributions.timeseries import RandomWalkRV
from pymc.distributions.transforms import Ordered
from pytensor.compile.ops import ViewOp
from pytensor.graph import ancestors
from pytensor.raise_op import Assert
from pytensor.scalar.basic import Cast, Identity, ScalarConstant, ScalarInnerGraphOp, Second, Sub
from pytensor.tensor.basic import AllocEmpty, Join, MakeVector
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.random import basic as random_ops
from pytensor.tensor.random.op import RandomVariable
from pytensor.tensor.subtensor import AdvancedIncSubtensor, Subtensor
from pytensor.tensor.variable import TensorConstant

from ._expressions import (
    differential_equation,
    expression_text,
    inspect_expression,
    without_padding,
)
from ._gaussian_process import marginal_matern52
from ._prior import model_chart
from ._shapes import ModelShapes, stored_array, vector_entry

_PARAMETER_NAMES = {
    random_ops.BernoulliRV: ("p",),
    random_ops.BetaRV: ("alpha", "beta"),
    random_ops.BinomialRV: ("n", "p"),
    random_ops.CategoricalRV: ("p",),
    random_ops.DirichletRV: ("a",),
    DirichletMultinomialRV: ("n", "a"),
    DiscreteUniformRV: ("lower", "upper"),
    random_ops.ExponentialRV: ("scale",),
    random_ops.GammaRV: ("shape", "scale"),
    HalfCauchy.rv_type: ("beta",),
    random_ops.HalfNormalRV: ("loc", "sigma"),
    random_ops.LogNormalRV: ("mu", "sigma"),
    random_ops.MultinomialRV: ("n", "p"),
    random_ops.MvNormalRV: ("mu", "cov"),
    random_ops.NormalRV: ("mu", "sigma"),
    random_ops.PoissonRV: ("mu",),
    random_ops.StudentTRV: ("nu", "mu", "sigma"),
    random_ops.UniformRV: ("lower", "upper"),
}
_PUBLIC_RV_MODULES = {
    random_ops.__name__,
    "pymc.distributions.continuous",
    "pymc.distributions.discrete",
    "pymc.distributions.distribution",
}


def _public_probability_parameters(op, params):
    """Evaluate only standard distributions with a graph of scalar model constants."""
    if type(op).__module__ not in _PUBLIC_RV_MODULES:
        return False
    for arg in ancestors(params):
        if isinstance(arg, TensorConstant | ScalarConstant) and arg.ndim == 0:
            continue
        if arg.owner is None:
            return False
        parameter_op = arg.owner.op
        if type(parameter_op) is DimShuffle or (
            type(parameter_op) is Elemwise
            and type(parameter_op.scalar_op).__module__ == "pytensor.scalar.basic"
            and not isinstance(parameter_op.scalar_op, ScalarInnerGraphOp)
        ):
            continue
        return False
    return True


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


def _named_parameters(labels, params, refs, names, constants):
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


def _describe_parameters(op, params, refs, names, constants, *, nested=False):
    labels = _PARAMETER_NAMES.get(type(op), ())
    # An unfamiliar operator signature can still expose its inputs positionally.
    if len(labels) != len(params):
        label = "Operator parameter" if nested else "Parameter"
        labels = [f"{label} {index}" for index in range(1, len(params) + 1)]
    return _named_parameters(labels, params, refs, names, constants)


def _distribution_component(label, family, parameters):
    component = {"name": label, "expression": family, "distribution": {"family": family}}
    if parameters is None:
        component["note"] = "Parameter expressions unavailable"
        return component
    component["distribution"]["parameters"] = parameters
    args = [f"{param['name']}={param['expression'] or '?'}" for param in parameters]
    component["expression"] = f"{family}({', '.join(args)})"
    notes = [f"{param['name']}: {param['note']}" for param in parameters if "note" in param]
    if notes:
        component["note"] = " ".join(notes)
    return component


def _mvnormal_parameters(op, params, refs):
    if type(op) is random_ops.MvNormalRV:
        mean, cov = params
        if (
            mean not in refs
            and mean.owner
            and isinstance(mean_op := mean.owner.op, Elemwise)
            and isinstance(mean_op.scalar_op, Second)
        ):
            # PyMC broadcasts the mean against the covariance before it builds the RV.
            template, value = mean.owner.inputs
            template = without_padding(template, refs)
            if (
                template not in refs
                and template.owner
                and isinstance(template.owner.op, Subtensor)
                and without_padding(template.owner.inputs[0], refs) is cov
            ):
                return value, cov
    return params


def _describe_component(label, var, refs, names, constants):
    node = var.owner
    family = type(node.op).__name__.removesuffix("RV")
    if (raw_params := _dist_params(node)) is None:
        return _distribution_component(label, family, None)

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
    params = _mvnormal_parameters(node.op, params, refs)
    parameters = _describe_parameters(node.op, params, refs, names, constants, nested=True)
    return _distribution_component(label, family, parameters)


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


def _walk_length(steps, length, refs, names, constants):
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
        tree, _ = inspect_expression(term, refs, constants)
        if tree is not None and offset:
            tree = {"op": "add", "args": [tree, {"op": "literal", "text": "1"}]}
    if tree is None and length is not None:
        tree = {"op": "literal", "text": str(length)}
    if tree is None:
        return {"name": "Length", "note": "Length is determined by the step count."}
    return {"name": "Length", "expression": expression_text(tree, names), "tree": tree}


def _walk_distribution(var, shape, refs, names, constants):
    node = var.owner
    initial, increment, steps = node.inputs
    # Time precedes any component support axes, such as a multivariate event axis.
    axis = var.ndim - node.op.ndim_supp
    length_parameter = _walk_length(steps, shape[axis], refs, names, constants)
    parameters = [
        _describe_component("Initial value", initial, refs, names, constants),
        _describe_component("Increment", increment, refs, names, constants),
        length_parameter,
    ]
    return {"family": "RandomWalk", "parameters": parameters}


def _literal_equals(var, value):
    return isinstance(var, TensorConstant) and var.ndim == 0 and var.data.item() == value


def _one_minus_operand(var, refs):
    if var in refs or not var.owner:
        return None
    op = var.owner.op
    if isinstance(op, Elemwise) and isinstance(op.scalar_op, Sub):
        left, right = var.owner.inputs
        if _literal_equals(without_padding(left, refs), 1):
            return right
    return None


def _stacked_weights(weights, refs):
    if weights in refs or (node := weights.owner) is None:
        return None
    if isinstance(node.op, MakeVector) and len(node.inputs) == 2:
        return tuple(node.inputs)
    if isinstance(node.op, Join) and node.op.axis == weights.ndim - 1 and len(node.inputs) == 2:
        padded = node.inputs
        # Stacking batched probabilities appends a singleton mixture axis to each input.
        order = (*range(weights.ndim - 1), "x")
        if all(
            part not in refs
            and part.owner
            and isinstance(part.owner.op, DimShuffle)
            and tuple(part.owner.op.new_order) == order
            for part in padded
        ):
            return tuple(part.owner.inputs[0] for part in padded)
    return None


def _zero_inflated_poisson(params, shape, refs, names, constants):
    if len(params) != 3:
        return None
    weights, zero, poisson = params
    if (
        type(zero.owner.op) is not DiracDeltaRV
        or type(poisson.owner.op) is not random_ops.PoissonRV
    ):
        return None
    (point,) = zero.owner.op.dist_params(zero.owner)
    if not _literal_equals(without_padding(point, refs), 0):
        return None
    if (components := _stacked_weights(weights, refs)) is None:
        return None
    zero_weight, poisson_weight = components
    if _one_minus_operand(zero_weight, refs) is not poisson_weight:
        return None
    zero_probability = _one_minus_operand(poisson_weight, refs)
    if zero_probability is not None:
        zero_weight = zero_probability
    (rate,) = _equation_parameters(
        poisson.owner.op, poisson.owner.op.dist_params(poisson.owner), refs, shape
    )
    return {
        "family": "ZeroInflatedPoisson",
        "parameters": _named_parameters(
            ("Structural-zero probability", "Poisson weight", "Poisson rate"),
            (zero_weight, poisson_weight, rate),
            refs,
            names,
            constants,
        ),
        "explanation": (
            "The structural-zero component always produces 0. The Poisson component can also "
            "produce 0, with probability exp(−rate) within that component."
        ),
    }


def _censored_distribution(params, shape, refs, names, constants):
    base, lower, upper = params
    node = base.owner
    op = node.op
    family = type(op).__name__.removesuffix("RV")
    base_parameters = None
    if (raw_params := _dist_params(node)) is not None:
        base_parameters = _describe_parameters(
            op,
            _equation_parameters(op, raw_params, refs, shape),
            refs,
            names,
            constants,
            nested=True,
        )

    lower_active = not _literal_equals(lower, -np.inf)
    upper_active = not _literal_equals(upper, np.inf)
    explanation = []
    if lower_active:
        explanation.append("Values at or below the lower bound are recorded at that bound.")
    if upper_active:
        explanation.append("Values at or above the upper bound are recorded at that bound.")
    if lower_active and upper_active:
        explanation.append("Values between the bounds are recorded unchanged.")
    elif lower_active or upper_active:
        explanation.append("Other values are recorded unchanged.")
    return {
        "family": "Censored",
        "parameters": [
            _distribution_component("Base distribution", family, base_parameters),
            *_named_parameters(
                ("Lower bound", "Upper bound"), (lower, upper), refs, names, constants
            ),
        ],
        "explanation": " ".join(explanation),
    }


def _distribution(
    var, refs, names, root, shape, dims, coords, constants, describe_axis, *, observed
):
    node = var.owner
    if node is None:
        return None, None
    op = node.op
    class_name = type(op).__name__
    family = class_name.removesuffix("RV")
    distribution = {"family": family}
    if observed and isinstance(op, CustomDistRV | CustomSymbolicDistRV):
        distribution["family"] = "CustomDist"
        distribution["explanation"] = (
            "The custom log-likelihood calculation is unavailable in this report."
        )
        # PyMC builds the default class name from the variable name before model prefixing.
        local_name = var.name.rsplit("::", 1)[-1]
        default_names = {"CustomDist", f"CustomDist_{local_name}", f"CustomDist_{var.name}"}
        if class_name not in default_names:
            distribution["display_name"] = class_name
    if isinstance(op, FlatRV | HalfFlatRV):
        return {
            "family": family,
            "parameters": [],
            "probability_note": f"{family} is an improper prior. Its density cannot be normalized.",
        }, None
    if (raw_params := _dist_params(node)) is None:
        return {**distribution, "parameters": None}, None
    if isinstance(op, _LKJCholeskyCovRV):
        n, eta, sd = raw_params
        return {
            "family": "LKJCholeskyCov",
            "parameters": [
                *_named_parameters(("n", "eta"), (n, eta), refs, names, constants),
                _describe_component("sd_dist", sd, refs, names, constants),
            ],
            "explanation": (
                "The LKJ prior governs the correlation matrix. The scale distribution governs "
                "the marginal standard deviations. This variable stores the packed lower "
                "Cholesky factor of the covariance matrix."
            ),
            "probability_note": "This joint covariance prior has no scalar probability plot.",
        }, None
    if type(op) is CensoredRV and np.dtype(var.dtype).kind == "f":
        _, lower, upper = raw_params
        # A density-only chart would plot the probability at finite bounds on the wrong scale.
        root = root and _literal_equals(lower, -np.inf) and _literal_equals(upper, np.inf)
    if root and not constants.visible:
        root = _public_probability_parameters(op, raw_params)
    chart = (
        model_chart(
            var, [without_padding(arg, refs) for arg in raw_params], dims, coords, describe_axis
        )
        if root
        else None
    )
    if type(op) is CensoredRV:
        return _censored_distribution(raw_params, shape, refs, names, constants), chart
    if type(op) is MixtureRV:
        if zero_inflated := _zero_inflated_poisson(raw_params, shape, refs, names, constants):
            return zero_inflated, chart
    params = _equation_parameters(op, raw_params, refs, shape)
    params = _mvnormal_parameters(op, params, refs)
    if observed and type(op) is random_ops.MvNormalRV:
        if covariance := marginal_matern52(*params, refs, constants):
            return {
                "family": family,
                "parameters": [
                    {"name": "mu", "tree": {"op": "literal", "text": "0"}, "expression": "0"},
                    {
                        "name": "cov",
                        "tree": covariance,
                        "expression": expression_text(covariance, names),
                    },
                ],
                "explanation": (
                    "This likelihood integrates out the training function. The Matérn 5/2 "
                    "term is its covariance across training inputs, scaled by the squared "
                    "amplitude. The length scale controls how quickly covariance falls with "
                    "distance. Squared observation noise and numerical jitter add to the diagonal."
                ),
            }, chart
    distribution["parameters"] = _describe_parameters(op, params, refs, names, constants)
    return distribution, chart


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


def _masked_write(variable):
    node = variable.owner
    if (
        node
        and isinstance(node.op, AdvancedIncSubtensor)
        and node.op.set_instead_of_inc
        and node.op.idx_list == (0,)
    ):
        base, values, index = node.inputs
        if isinstance(index, TensorConstant) and index.dtype == "bool" and index.ndim:
            mask = index.data
            if values.ndim == 1 and values.type.shape[0] in (None, np.count_nonzero(mask)):
                return base, values, mask
    return None


def imputation_masks(model):
    """Find PyMC's reconstruction of a masked observed variable."""
    observed, free = set(model.observed_RVs), set(model.free_RVs)
    masks = {}
    for combined in model.deterministics:
        source = combined
        # Unwrap the named view of the reconstructed series.
        if (node := combined.owner) and (
            isinstance(op := node.op, ViewOp)
            or (isinstance(op, Elemwise) and isinstance(op.scalar_op, Identity))
        ):
            source = node.inputs[0]
        if (outer := _masked_write(source)) is None:
            continue
        partial, measured, present = outer
        # PyMC names imputation components after the original variable. Ordinary observed
        # variables carry an observations tag, which is deprecated to read directly.
        if (
            measured not in observed
            or model.named_vars.get(f"{combined.name}_observed") is not measured
            or "observations" in vars(measured.tag)
            or (inner := _masked_write(partial)) is None
        ):
            continue
        base, unobserved, missing = inner
        if (
            unobserved in free
            and model.named_vars.get(f"{combined.name}_unobserved") is unobserved
            and base.owner
            and isinstance(base.owner.op, AllocEmpty)
            and base.ndim == present.ndim
            and all(
                length in (None, size)
                for length, size in zip(base.type.shape, present.shape, strict=True)
            )
            and np.array_equal(present, ~missing)
        ):
            masks[measured] = (combined, unobserved, present)
    return masks


def _censoring_counts(values, bounds, *, publication, names):
    counts = {}
    for label, bound in zip(("lower", "upper"), bounds, strict=True):
        limit = stored_array(bound)
        if publication.selective:
            if bound in names:
                if limit is None or not publication.permits_rows(names[bound], limit.size):
                    continue
            elif not isinstance(bound, TensorConstant) or bound.ndim != 0:
                continue
        if limit is None or not np.isfinite(limit).any():
            continue
        try:
            limit = np.broadcast_to(limit, values.shape)
        except ValueError:
            continue
        counts[label] = int(np.count_nonzero(np.isfinite(limit) & (values == limit)))
    return counts


def _category_totals(values, dims, coords, describe_axis):
    dim = dims[-1] if len(dims) == values.ndim else None
    labels = coords.get(dim)
    if labels is None or len(labels) == 0 or len(labels) != values.shape[-1]:
        return None
    totals = (
        np.where(np.isfinite(values), values, 0).reshape(-1, len(labels)).sum(axis=0, dtype=object)
    )
    return {
        "name": dim,
        "labels": describe_axis(labels, dim=dim)["labels"],
        "counts": totals.tolist(),
    }


def describe_model(model, max_values, constants, describe_axis, masks, publication):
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
    reconstructions = {
        combined: (measured, missing, mask.ndim)
        for measured, (combined, missing, mask) in masks.items()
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
        if role in {"Observed", "Data"} and (values := data_array(data_var)) is not None:
            shape = values.shape
            if max_values > 0 and publication.allows("summaries", name):
                summary = _numeric_summary(values)
                if summary is not None and role == "Observed":
                    op = var.owner.op
                    if type(op) is CensoredRV:
                        _, *bounds = var.owner.inputs
                        if counts := _censoring_counts(
                            values, bounds, publication=publication, names=names
                        ):
                            summary["censoring"] = counts
                    if isinstance(op, random_ops.MultinomialRV | DirichletMultinomialRV):
                        if totals := _category_totals(values, dims, model.coords, describe_axis):
                            summary["category_totals"] = totals
        if shape is None and role == "Deterministic" and (solver := differential_equation(var)):
            shape = [solver.n_times, solver.n_states]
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
        if var in reconstructions:
            measured, missing, rank = reconstructions[var]
            part = "rows" if rank == 1 else "cells"
            tree = {
                "op": "restore_row_order" if rank == 1 else "restore_cell_positions",
                "args": [{"op": "ref", "id": refs[source]} for source in (measured, missing)],
            }
            formula_note = (
                f"Recorded {part} come from {measured.name}. "
                f"Missing {part} come from {missing.name}. "
                "The two sources fill their original positions."
            )
        elif role in {"Deterministic", "Potential"}:
            tree, formula_note = inspect_expression(
                var, {key: node_id for key, node_id in refs.items() if key is not var}, constants
            )
        if role in {"Free", "Observed"}:
            transform = model.rvs_to_transforms.get(var)
            if var.owner and isinstance(var.owner.op, RandomWalkRV):
                distribution = _walk_distribution(var, shape, refs, names_by_id, constants)
            else:
                distribution, chart = _distribution(
                    var,
                    refs,
                    names_by_id,
                    not parents and not isinstance(transform, Ordered),
                    shape,
                    dims,
                    model.coords,
                    constants,
                    describe_axis,
                    observed=role == "Observed",
                )
            if distribution and isinstance(transform, Ordered):
                order = "increasing" if transform.ascending else "decreasing"
                positive = " and positive" if transform.positive else ""
                distribution["explanation"] = (
                    f"The model constrains the values to be {order}{positive}."
                )
                if shape and len(shape) == 1 and shape[0] is not None and dims and dims[0]:
                    distribution["probability_note"] = (
                        f"The {shape[0]} values on the {dims[0]} axis are ordered. "
                        f"This report has no model density for individual {dims[0]} values."
                    )
                else:
                    distribution["probability_note"] = (
                        "The values are ordered. This report has no model density "
                        "for an individual ordered value."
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
