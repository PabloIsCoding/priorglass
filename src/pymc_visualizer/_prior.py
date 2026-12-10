"""Plot model probabilities on a deterministic grid without drawing random values."""

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from pymc.distributions.continuous import TruncatedNormalRV
from pymc.distributions.discrete import DiscreteUniformRV
from pymc.distributions.distribution import DiracDeltaRV, support_point
from pytensor.graph import ancestors
from pytensor.graph.utils import MissingInputError
from pytensor.tensor.random.basic import BernoulliRV, DirichletRV, MultinomialRV, MvNormalRV
from pytensor.tensor.random.op import RandomVariable
from pytensor.tensor.random.type import RandomType


def _compile_probability(expression, inputs=()):
    if any(isinstance(v.type, RandomType) for v in ancestors([expression])):
        raise ValueError("The probability depends on an unobserved random variable")
    return pytensor.function(
        inputs, expression, mode="FAST_COMPILE", no_default_updates=True, on_unused_input="ignore"
    )


def _quantiles(rv, probabilities, discrete):
    """Use the inverse CDF when available, otherwise invert the CDF by bisection."""
    q = probabilities.reshape((-1,) + (1,) * rv.ndim)
    # CDF inversion avoids loss of precision for tail-truncated Normal distributions.
    truncated_normal = isinstance(rv.owner.op, TruncatedNormalRV)
    if not discrete and not truncated_normal:
        try:
            return _compile_probability(pm.icdf(rv, q))()
        except NotImplementedError:
            pass

    point = pt.tensor(dtype="float64", shape=(None,) * q.ndim)
    value = pt.floor(point).astype(rv.dtype) if discrete else point
    expression = pm.logcdf(rv, value)
    if truncated_normal:
        _, _, lower, _ = rv.owner.op.dist_params(rv.owner)
        # PyMC's log-CDF can return NaN at the lower bound. Its limit there is -inf.
        expression = pt.switch(value <= lower, -np.inf, expression)
    logcdf = _compile_probability(expression, [point])
    target = np.log(q)
    shape = rv.type.shape
    if None in shape:
        shape = logcdf(np.zeros(q.shape)).shape[1:]
    hi = np.ones((q.size, *shape))
    lo = -hi
    for _ in range(128):
        left, right = logcdf(lo) >= target, logcdf(hi) < target
        if not (left.any() or right.any()):
            break
        lo, hi = np.where(left, lo * 2, lo), np.where(right, hi * 2, hi)
    else:
        raise ValueError("Could not bracket the distribution")
    for _ in range(64):
        mid = lo / 2 + hi / 2
        below = logcdf(mid) < target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.floor(hi) if discrete else hi


def _marginal_variable(var, params):
    op = var.owner.op
    if isinstance(op, MvNormalRV):
        mu, cov = params
        return pm.Normal.dist(mu, pt.sqrt(pt.diagonal(cov, axis1=-2, axis2=-1)))
    if isinstance(op, DirichletRV):
        (alpha,) = params
        return pm.Beta.dist(alpha, alpha.sum(axis=-1, keepdims=True) - alpha)
    if isinstance(op, MultinomialRV):
        n, p = params
        return pm.Binomial.dist(n[..., None], p)
    if getattr(op, "ndim_supp", None) != 0:
        raise ValueError("A one-dimensional marginal is unavailable for this joint distribution")
    if isinstance(op, RandomVariable):
        # Remove the model's replicated batch size. Parameter broadcasting still
        # defines every distinct marginal, including coordinate-specific ones.
        return op.make_node(pt.random.rng(), None, *params).outputs[-1]
    return var


def _grid(rv):
    discrete = np.dtype(rv.dtype).kind in "biu"
    if isinstance(rv.owner.op, DiracDeltaRV):
        (location,) = rv.owner.op.dist_params(rv.owner)
        x = _compile_probability(location)()[None, ...]
        return "mass", x, np.ones_like(x)
    if isinstance(rv.owner.op, BernoulliRV):
        x = np.array([0, 1]).reshape((-1,) + (1,) * rv.ndim)
    elif discrete:
        if isinstance(rv.owner.op, DiscreteUniformRV):
            # Use the inclusive support. PyMC's CDF can omit mass at the lower bound.
            bounds = rv.owner.op.dist_params(rv.owner)
            low, high = np.broadcast_arrays(*(_compile_probability(bound)() for bound in bounds))
        else:
            low, high = _quantiles(rv, np.array([0.0001, 0.9999]), True)
        if np.any(np.abs([low, high]) >= 2**53):
            raise ValueError("Integer coordinates exceed the exact plotting range")
        steps = min(241, int(np.max(high - low)) + 1)
        x = np.rint(np.linspace(low, high, steps)).astype(rv.dtype)
    else:
        x = _quantiles(rv, np.linspace(0.005, 0.995, 161), False)
    y = _compile_probability(pt.exp(pm.logp(rv, x)))()
    return ("mass" if discrete else "density"), *np.broadcast_arrays(x, y)


def _logp_grid(rv):
    """Choose a window for a logp-only distribution and check its enclosed mass."""
    center = _compile_probability(support_point(rv))()
    peak = _compile_probability(pt.exp(pm.logp(rv, center)))()
    if not np.all(np.isfinite(peak) & (peak > 0)):
        raise ValueError("No finite positive density at the support point")
    discrete = np.dtype(rv.dtype).kind in "biu"
    radius = 4 / peak
    if discrete:
        radius = np.ceil(radius)
        if np.max(radius) > 512 or np.any(np.abs(center) + radius >= 2**53):
            raise ValueError("Could not bound the discrete plotting grid")
        offsets = np.arange(-int(radius.max()), int(radius.max()) + 1)
        x = center + offsets.reshape((-1,) + (1,) * center.ndim)
    else:
        x = np.linspace(center - radius, center + radius, 321)
    y = _compile_probability(pt.exp(pm.logp(rv, x)))()
    x, y = np.broadcast_arrays(x, y)
    mass = y.sum(axis=0) if discrete else np.sum((y[:-1] + y[1:]) / 2 * np.diff(x, axis=0), axis=0)
    if not np.all(np.isclose(mass, 1, atol=0.02)):
        raise ValueError("Could not resolve the distribution's probability mass")
    return ("mass" if discrete else "density"), x, y


def model_chart(var, params, dims, coords, describe_axis):
    """Keep shared marginals once and index differing curves by model coordinate."""
    try:
        rv = _marginal_variable(var, params)
        with np.errstate(all="ignore"):
            try:
                kind, x, y = _grid(rv)
            except NotImplementedError:
                kind, x, y = _logp_grid(rv)
        curves = []
        indices = []
        by_values = {}
        for index in np.ndindex(x.shape[1:]):
            row = (slice(None), *index)
            values, first = np.unique(x[row], return_index=True)
            heights = y[row][first]
            valid = np.isfinite(values) & np.isfinite(heights)
            values, heights = values[valid], heights[valid]
            if values.size < (2 if kind == "density" else 1) or not np.any(heights > 0):
                return None
            key = (values.tobytes(), heights.tobytes())
            if key not in by_values:
                by_values[key] = len(curves)
                curves.append({"kind": kind, "x": values.tolist(), "y": heights.tolist()})
            indices.append(by_values[key])
        if len(curves) == 1:
            return curves[0]
        if not curves:
            return None
        axes = []
        for axis, size in enumerate(x.shape[1:], start=var.ndim - (x.ndim - 1)):
            if size == 1:
                continue
            dim = dims[axis] if 0 <= axis < len(dims) else None
            labels = coords.get(dim)
            if labels is None or len(labels) != size:
                labels = range(size)
            axes.append(
                {
                    "position": axis,
                    "name": dim or f"Axis {axis + 1}",
                    **describe_axis(labels, dim=dim),
                }
            )
        return {"axes": axes, "curves": curves, "indices": indices}
    except (
        NotImplementedError,
        ValueError,
        TypeError,
        ArithmeticError,
        IndexError,
        MissingInputError,
        ImportError,
    ):
        # Custom distributions can omit logp/CDF, and joint marginals need a
        # distribution-specific expression. Keep the rest of the report usable.
        return None
