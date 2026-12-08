"""Read tensor extents from stored data and graph metadata without drawing model values."""

import numpy as np
from pymc.distributions.custom import CustomSymbolicDistRV
from pymc.distributions.shape_utils import rv_size_is_none
from pymc.distributions.timeseries import RandomWalkRV
from pytensor.compile.ops import ViewOp
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.raise_op import Assert
from pytensor.scalar.basic import Add, Cast, IntDiv, Mod, Mul, Neg, Pow, ScalarConstant, Sub
from pytensor.tensor.basic import MakeVector, ScalarFromTensor, TensorFromScalar
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.random.op import RandomVariable
from pytensor.tensor.shape import Shape, Shape_i
from pytensor.tensor.subtensor import Subtensor, indices_from_subtensor
from pytensor.tensor.variable import TensorConstant

# Limit work on symbolic expressions whose extents cannot be determined.
_MAX_SHAPE_NODES = 100
_SIZE_ARITHMETIC = {
    Add: np.add,
    Sub: np.subtract,
    Mul: np.multiply,
    Neg: np.negative,
    Pow: np.power,
    IntDiv: np.floor_divide,
    Mod: np.remainder,
}


def stored_array(var):
    if isinstance(var, TensorConstant):
        return var.data
    if isinstance(var, SharedVariable):
        value = var.get_value(borrow=True)
        if isinstance(value, np.ndarray):
            return value
    return None


def vector_entry(vector, index):
    """Return the scalar used to construct this position in a symbolic vector."""
    node = vector.owner
    if node is not None:
        if isinstance(node.op, MakeVector) and -len(node.inputs) <= index < len(node.inputs):
            return node.inputs[index]
        if isinstance(node.op, DimShuffle) and node.op.new_order == ("x",) and index in (-1, 0):
            return node.inputs[0]
    return None


def _broadcast_extent(lengths):
    nonunit = {n for n in lengths if n not in (1, None)}
    if len(nonunit) == 1:
        return nonunit.pop()
    if not nonunit and None not in lengths:
        return 1
    return None


class ModelShapes:
    """Resolve extents per export, including shapes already known from observations or dims."""

    def __init__(self, outer=None, bindings=None):
        self.known = {}
        self.outer = outer
        self.bindings = {} if bindings is None else bindings

    def axis(self, var, axis, budget=None):
        if var in self.bindings:
            return self.outer.axis(self.bindings[var], axis, budget)
        shape = self.known.get(var, var.type.shape)
        if shape[axis] is not None:
            return shape[axis]
        if (values := stored_array(var)) is not None:
            return values.shape[axis]
        if budget is None:
            budget = list(range(_MAX_SHAPE_NODES))
        if not budget or (node := var.owner) is None:
            return None
        budget.pop()
        axis %= var.ndim
        op = node.op
        if isinstance(op, ViewOp | Assert):
            return self.axis(node.inputs[0], axis, budget)
        if isinstance(op, DimShuffle):
            source_axis = op.new_order[axis]
            return 1 if source_axis == "x" else self.axis(node.inputs[0], source_axis, budget)
        if type(op) is Elemwise:
            # Elemwise pads its inputs to the same rank before broadcasting.
            return _broadcast_extent([self.axis(arg, axis, budget) for arg in node.inputs])
        if isinstance(op, RandomWalkRV):
            initial, increment, steps = node.inputs
            time_axis = var.ndim - op.ndim_supp
            if axis == time_axis:
                count = self.size(steps, budget)
                return count + 1 if count is not None and count >= 0 else None
            # PyMC resizes both components to (time, *batch, *support).
            component_axis = axis + 1 if axis < time_axis else axis
            for component in (initial, increment):
                if (extent := self.axis(component, component_axis, budget)) is not None:
                    return extent
        if isinstance(op, RandomVariable):
            return self._random_variable_axis(var, axis, budget)
        if isinstance(op, CustomSymbolicDistRV):
            # Inspect the graph PyMC already built, with its inputs bound to
            # this component. Two instances may share an op and have different sizes.
            inner = ModelShapes(self, dict(zip(op.inner_inputs, node.inputs, strict=True)))
            return inner.axis(op.inner_outputs[var.index], axis, budget)
        if type(op) is Subtensor and (view := self._stored_view(var, budget)) is not None:
            return np.shape(view)[axis]
        return None

    def _random_variable_axis(self, var, axis, budget):
        node = var.owner
        op = node.op
        batch_ndim = var.ndim - op.ndim_supp
        params = op.dist_params(node)
        if axis < batch_ndim:
            size = op.size_param(node)
            if not rv_size_is_none(size):
                return self._vector_item(size, axis, budget)
            # With no size, the parameter batch axes broadcast from the right.
            lengths = []
            for param, core_ndim in zip(params, op.ndims_params, strict=True):
                i = axis - batch_ndim + param.ndim - core_ndim
                lengths.append(1 if i < 0 else self.axis(param, i, budget))
            return _broadcast_extent(lengths)

        # A matching gufunc core dimension (e.g. MvNormal's event axis)
        # has the same extent in the output as in the input parameter.
        if op.signature:
            dim = op.output_sig[axis - batch_ndim]
            for param, sig in zip(params, op.inputs_sig, strict=True):
                if dim in sig:
                    n = self.axis(param, sig.index(dim) - len(sig), budget)
                    if n is not None:
                        return n
        return None

    def _vector_item(self, vector, index, budget):
        if vector in self.bindings:
            return self.outer._vector_item(self.bindings[vector], index, budget)
        if (entry := vector_entry(vector, index)) is not None:
            return self.size(entry, budget)
        node = vector.owner
        if node and isinstance(node.op, Shape):
            (source,) = node.inputs
            if -source.ndim <= index < source.ndim:
                return self.axis(source, index, budget)
            return None
        values = self._stored_view(vector, budget)
        if values is not None and -len(values) <= index < len(values):
            item = values[index]
            return int(item) if item is not None else None
        return None

    def _integer_size_expression(self, node, budget):
        scalar_op = type(node.op.scalar_op)
        operation = _SIZE_ARITHMETIC.get(scalar_op)
        if operation is None and scalar_op is not Cast:
            return None
        operands = []
        for arg in node.inputs:
            size = self.size(arg, budget)
            if size is None:
                return None
            operands.append(np.dtype(arg.dtype).type(size))
        dtype = node.outputs[0].dtype
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                if operation is None:
                    return int(operands[0].astype(dtype))
                if len(operands) != operation.nin:
                    return int(operation.reduce(operands, dtype=dtype))
                return int(operation(*operands, dtype=dtype))
        except (ArithmeticError, TypeError, ValueError):
            return None

    def _stored_view(self, var, budget):
        """Follow basic indexing into stored arrays without evaluating the PyTensor graph."""
        if var in self.bindings:
            return self.outer._stored_view(self.bindings[var], budget)
        if (values := stored_array(var)) is not None:
            return values
        node = var.owner
        if node is None or not budget:
            return None
        budget.pop()
        if isinstance(node.op, ViewOp):
            return self._stored_view(node.inputs[0], budget)
        if isinstance(node.op, Shape_i):
            return self.axis(node.inputs[0], node.op.i, budget)
        if isinstance(node.op, Shape):
            (source,) = node.inputs
            return np.asarray([self.axis(source, i, budget) for i in range(source.ndim)])
        if type(node.op) is Subtensor:
            source, *index_vars = node.inputs
            indices = []
            for index_var in index_vars:
                index = self.size(index_var, budget)
                if index is None:
                    return None
                indices.append(index)
            # idx_list retains slice boundaries and omitted axes across chained views.
            key = indices_from_subtensor(indices, node.op.idx_list)
            if len(key) == 1 and isinstance(key[0], int) and source.ndim == 1 and var.ndim == 0:
                return self._vector_item(source, key[0], budget)
            values = self._stored_view(source, budget)
            if values is None:
                return None
            try:
                return np.asarray(values)[key]
            except (IndexError, ValueError, OverflowError):
                return None
        return None

    def size(self, var, budget=None):
        """Resolve scalar sizes from stored values, shape metadata, and integer arithmetic."""
        if var in self.bindings:
            return self.outer.size(self.bindings[var], budget)
        if budget is None:
            budget = list(range(_MAX_SHAPE_NODES))
        if not budget or var.ndim != 0 or np.dtype(var.dtype).kind not in "iu":
            return None
        budget.pop()
        if isinstance(var, ScalarConstant | TensorConstant):
            return int(var.data)
        if isinstance(var, SharedVariable):
            return int(var.get_value(borrow=True))
        node = var.owner
        if node is None:
            return None
        if isinstance(node.op, Assert | ViewOp | ScalarFromTensor | TensorFromScalar):
            # If an assertion holds its output has exactly the input value.
            return self.size(node.inputs[0], budget)
        if type(node.op) is Elemwise:
            return self._integer_size_expression(node, budget)
        value = self._stored_view(var, budget)
        return int(value) if value is not None else None
