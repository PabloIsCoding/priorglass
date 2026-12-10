"""Recover a compact covariance expression for the standard marginal Matérn GP."""

from itertools import islice

import numpy as np
from pymc.gp import cov as gp_cov
from pymc.gp.mean import Zero
from pymc.gp.util import stabilize
from pytensor.graph import ancestors
from pytensor.graph.basic import equal_computations
from pytensor.scalar.basic import Add, Mul, Pow, Sqr, TrueDiv
from pytensor.tensor.basic import Alloc, AllocDiag
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.variable import TensorConstant

from ._expressions import inspect_expression, without_padding
from ._shapes import stored_array


def _operands(var, op, refs):
    if var in refs or not var.owner:
        return ()
    actual = var.owner.op
    if isinstance(actual, Elemwise):
        actual = actual.scalar_op
    if not isinstance(actual, op):
        return ()
    return tuple(without_padding(arg, refs) for arg in var.owner.inputs)


def _scalar_constant(var):
    return var.data.item() if isinstance(var, TensorConstant) and var.ndim == 0 else None


def _call(op, *args):
    return {"op": op, "args": list(args)}


def marginal_matern52(mean, covariance, refs, constants=None):
    """Recognize PyMC's one-input, zero-mean Matérn 5/2 with scalar white noise."""
    total = _operands(covariance, Add, refs)
    if len(total) != 2:
        return None
    combined, correction = total
    components = _operands(combined, Add, refs)
    correction_terms = _operands(correction, Mul, refs)
    if len(components) != 2 or len(correction_terms) != 2:
        return None
    signal, noise = components
    jitter, _ = correction_terms
    jitter_value = _scalar_constant(jitter)
    if (
        not isinstance(jitter_value, int | float)
        or not np.isfinite(jitter_value)
        or jitter_value < 0
    ):
        return None

    diagonal = _operands(noise, AllocDiag, refs)
    allocated = _operands(diagonal[0], Alloc, refs) if diagonal else ()
    noise_scale = _operands(allocated[0], Sqr, refs) if allocated else ()
    if not noise_scale or noise_scale[0].ndim != 0:
        return None
    (sigma,) = noise_scale
    if (noise.owner.op.offset, noise.owner.op.axis1, noise.owner.op.axis2) != (0, 0, 1):
        return None
    factors = _operands(signal, Mul, refs)
    if not factors:
        return None
    power = _operands(factors[-1], Pow, refs)
    if len(power) != 2 or power[0].ndim != 0 or _scalar_constant(power[1]) != 2:
        return None
    eta, exponent = power

    # Covariance objects leave only tensor operations in the model graph.
    # Locate the inputs and require structural equality with PyMC's construction.
    inputs = list(islice(ancestors(factors[:-1], blockers=refs), 101))
    if len(inputs) > 100:
        return None
    lengths = []
    predictors = []
    for var in inputs:
        if getattr(var, "ndim", None) == 2 and (var in refs or isinstance(var, TensorConstant)):
            if var.type.shape[1] in (None, 1):
                predictors.append(var)
        ratio = _operands(var, TrueDiv, refs)
        if len(ratio) == 2 and _scalar_constant(ratio[0]) == 1 and ratio[1].ndim == 0:
            lengths.append(ratio[1])

    for x in predictors:
        training_inputs = (x.data, x) if isinstance(x, TensorConstant) else (x,)
        for training in training_inputs:
            if not equal_computations([mean], [Zero()(training)]):
                continue
            if not equal_computations(list(diagonal), [gp_cov.WhiteNoise(sigma).diag(training)]):
                continue
            for ell in lengths:
                kernel = eta**exponent * gp_cov.Matern52(1, ell)
                # AllocDiag is an OpFromGraph in recent PyTensor versions. Reuse
                # the checked noise subgraph so equality works across versions.
                expected = stabilize(kernel(training) + noise, jitter_value)
                if equal_computations([covariance], [expected]):
                    # Matérn52(1, ...) selects the first column even when a shared
                    # matrix has more columns than its symbolic shape reveals.
                    data = stored_array(x)
                    width = x.type.shape[1] if data is None else data.shape[1]
                    active = x if width == 1 else x[:, :1]
                    values = (x, active, ell, eta, sigma, exponent, jitter)
                    trees = [inspect_expression(value, refs, constants)[0] for value in values]
                    if all(tree is not None for tree in trees):
                        predictor, active, ell, eta, sigma, two, jitter = trees
                        return _call(
                            "add",
                            _call("mul", _call("pow", eta, two), _call("Matern52", active, ell)),
                            _call(
                                "mul",
                                _call("add", _call("pow", sigma, two), jitter),
                                _call("eye", _call("rows", predictor)),
                            ),
                        )
    return None
