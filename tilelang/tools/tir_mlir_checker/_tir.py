"""Execute scalar TIR on small test inputs."""

from __future__ import annotations

from contextlib import contextmanager
from math import prod

import numpy as np

from tilelang import tvm

tir = tvm.tir


class UnsupportedTIR(ValueError):
    """The checker does not cover this TIR operation or test size."""


_BINARY = {
    tir.Add: np.add,
    tir.Sub: np.subtract,
    tir.Mul: np.multiply,
    tir.FloorDiv: np.floor_divide,
    tir.FloorMod: np.remainder,
    tir.EQ: np.equal,
    tir.NE: np.not_equal,
    tir.LT: np.less,
    tir.LE: np.less_equal,
    tir.GT: np.greater,
    tir.GE: np.greater_equal,
    tir.And: np.logical_and,
    tir.Or: np.logical_or,
}
_DTYPES = {
    np.dtype(name)
    for name in (
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
    )
}


def _dtype(name):
    try:
        dtype = np.dtype(str(name))
    except TypeError as exc:
        raise UnsupportedTIR(f"Unsupported scalar type {name}") from exc
    if dtype not in _DTYPES:
        raise UnsupportedTIR(f"Unsupported scalar type {name}")
    return dtype


@contextmanager
def _bindings(env, pairs):
    saved = env.copy()
    env.update(pairs)
    try:
        yield
    finally:
        env.clear()
        env.update(saved)


class Interpreter:
    def __init__(self, func, args, max_steps):
        if len(args) != len(func.params):
            raise ValueError(f"Expected {len(func.params)} arguments, got {len(args)}")
        self.variables = {}
        self.buffers = {}
        self.initialized = {}
        self.steps_left = max_steps
        self.function = func
        for param, value in zip(func.params, args):
            if param not in func.buffer_map:
                if np.ndim(value) != 0 or isinstance(value, np.ndarray):
                    raise ValueError(f"{param.name} expects a scalar")
                self.variables[param] = _dtype(param.dtype).type(value)
        for param, value in zip(func.params, args):
            if param in func.buffer_map:
                buffer = func.buffer_map[param]
                shape, dtype = self._layout(buffer)
                if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                    raise ValueError(f"{buffer.name} expects a {dtype} array of shape {shape}")
                self.buffers[buffer] = value

    def _step(self, count=1):
        self.steps_left -= count
        if self.steps_left < 0:
            raise UnsupportedTIR("TIR evaluation exceeded the step limit")

    def _layout(self, buffer):
        shape = tuple(int(self.expr(x)) for x in buffer.shape)
        strides = tuple(int(self.expr(x)) for x in buffer.strides)
        contiguous = tuple(prod(shape[i + 1 :]) for i in range(len(shape)))
        if (strides and strides != contiguous) or len(buffer.axis_separators) or int(self.expr(buffer.elem_offset)) != 0:
            raise UnsupportedTIR(f"Unsupported layout for buffer {buffer.name}")
        return shape, _dtype(buffer.dtype)

    def _address(self, node):
        buffer = node.buffer
        if getattr(node, "predicate", None) is not None:
            raise UnsupportedTIR("Masked buffer accesses are not supported")
        if buffer not in self.buffers:
            raise UnsupportedTIR(f"No storage for buffer {buffer.name}")
        array = self.buffers[buffer]
        index = tuple(int(self.expr(i)) for i in node.indices)
        if len(index) != array.ndim or any(i < 0 or i >= n for i, n in zip(index, array.shape)):
            raise ValueError(f"Out-of-bounds TIR access to {buffer.name}{index}")
        return buffer, array, index

    def _region(self, call):
        if not isinstance(call, tir.Call) or getattr(call.op, "name", "") != "tl.tileop.region":
            raise UnsupportedTIR("Expected a TileLang buffer region")
        base, _, *extents = call.args
        if not isinstance(base, tir.BufferLoad) or base.buffer not in self.buffers:
            raise UnsupportedTIR("Expected a region of a bound buffer")
        array = self.buffers[base.buffer]
        starts = [int(self.expr(index)) for index in base.indices]
        sizes = [int(self.expr(extent)) for extent in extents]
        if len(starts) != array.ndim or len(sizes) != array.ndim:
            raise UnsupportedTIR("Region rank does not match the buffer rank")
        if any(start < 0 or size < 0 or start + size > dim for start, size, dim in zip(starts, sizes, array.shape)):
            raise UnsupportedTIR("Tile operations require in-bounds regions")
        index = tuple(slice(start, start + size) for start, size in zip(starts, sizes))
        mask = self.initialized.get(base.buffer)
        return array[index or ...], mask[index or ...] if mask is not None else None

    def _evaluate(self, value):
        if isinstance(value, tir.Call):
            op = getattr(value.op, "name", "")
            if op == "tl.tileop.copy":
                source, source_mask = self._region(value.args[0])
                dest, dest_mask = self._region(value.args[1])
                if source.shape != dest.shape or source.dtype != dest.dtype or np.shares_memory(source, dest):
                    raise UnsupportedTIR("Tile copy requires matching regions with separate storage")
                self._step(dest.size)
                if source_mask is not None and not source_mask.all():
                    raise ValueError("Tile copy reads uninitialized data")
                np.copyto(dest, source)
                if dest_mask is not None:
                    dest_mask[...] = True
                return
            if op == "tl.tileop.fill":
                dest, dest_mask = self._region(value.args[0])
                self._step(dest.size)
                dest[...] = self.expr(value.args[1])
                if dest_mask is not None:
                    dest_mask[...] = True
                return
        self.expr(value)

    def expr(self, node):
        self._step()
        if isinstance(node, (tir.IntImm, tir.FloatImm)):
            return _dtype(node.dtype).type(node.value)
        if isinstance(node, tir.Var):
            if node not in self.variables:
                raise UnsupportedTIR(f"Unbound TIR variable {node.name}")
            return self.variables[node]
        if isinstance(node, tir.BufferLoad):
            buffer, array, index = self._address(node)
            if buffer in self.initialized and not self.initialized[buffer][index]:
                raise ValueError(f"Read before write in TIR buffer {buffer.name}{index}")
            return array[index]
        if isinstance(node, tir.Cast):
            value = self.expr(node.value)
            dtype = _dtype(node.dtype)
            if value.dtype.kind == "f" and dtype.kind in "iu":
                truncated = np.trunc(value)
                limits = np.iinfo(dtype)
                if not np.isfinite(truncated) or not limits.min <= int(truncated) <= limits.max:
                    raise UnsupportedTIR("Float-to-integer cast is out of range")
            return value.astype(dtype)
        if isinstance(node, tir.Select):
            true_value = self.expr(node.true_value)
            false_value = self.expr(node.false_value)
            return true_value if self.expr(node.condition) else false_value
        if isinstance(node, tir.Let):
            with _bindings(self.variables, [(node.var, self.expr(node.value))]):
                return self.expr(node.body)
        if isinstance(node, tir.Not):
            return np.logical_not(self.expr(node.a))
        if isinstance(node, tir.Call) and getattr(node.op, "name", "") == "tir.if_then_else":
            cond, yes, no = node.args
            return self.expr(yes if self.expr(cond) else no)
        operation = _BINARY.get(type(node))
        if operation is not None:
            left, right = self.expr(node.a), self.expr(node.b)
            if isinstance(node, (tir.FloorDiv, tir.FloorMod)) and right == 0:
                raise UnsupportedTIR("Integer division by zero")
            return operation(left, right).astype(_dtype(node.dtype))
        if isinstance(node, tir.Div) and str(node.dtype).startswith("float"):
            return np.divide(self.expr(node.a), self.expr(node.b)).astype(_dtype(node.dtype))
        op = getattr(getattr(node, "op", None), "name", type(node).__name__)
        raise UnsupportedTIR(f"Unsupported TIR expression {op}")

    def stmt(self, node):
        self._step()
        if isinstance(node, tir.SeqStmt):
            for child in node.seq:
                self.stmt(child)
        elif isinstance(node, tir.For):
            if node.kind not in (tir.ForKind.SERIAL, tir.ForKind.UNROLLED):
                raise UnsupportedTIR(f"Unsupported loop kind {tir.ForKind(node.kind).name}")
            if node.step is not None and int(self.expr(node.step)) != 1:
                raise UnsupportedTIR("Only unit loop steps are supported")
            start, extent = int(self.expr(node.min)), int(self.expr(node.extent))
            dtype = _dtype(node.loop_var.dtype)
            with _bindings(self.variables, ()):
                for i in range(start, start + extent):
                    self.variables[node.loop_var] = dtype.type(i)
                    self.stmt(node.body)
        elif isinstance(node, tir.BufferStore):
            buffer, array, index = self._address(node)
            array[index] = self.expr(node.value)
            if buffer in self.initialized:
                self.initialized[buffer][index] = True
        elif isinstance(node, tir.IfThenElse):
            branch = node.then_case if self.expr(node.condition) else node.else_case
            if branch is not None:
                self.stmt(branch)
        elif isinstance(node, tir.LetStmt):
            with _bindings(self.variables, [(node.var, self.expr(node.value))]):
                self.stmt(node.body)
        elif isinstance(node, tir.AttrStmt) and node.attr_key == "tilelang_assume":
            if not self.expr(node.node):
                raise ValueError(f"TIR assumption failed: {node.value}")
            self.stmt(node.body)
        elif isinstance(node, tir.AttrStmt) and node.attr_key == "thread_extent":
            binding = node.node
            if not isinstance(binding, tir.IterVar) or int(self.expr(node.value)) != 1:
                raise UnsupportedTIR("Only launches with extent one are supported")
            if not binding.thread_tag.startswith(("blockIdx.", "threadIdx.")):
                raise UnsupportedTIR(f"Unsupported launch binding {binding.thread_tag}")
            with _bindings(self.variables, [(binding.var, _dtype(binding.var.dtype).type(0))]):
                self.stmt(node.body)
        elif isinstance(node, tir.BlockRealize):
            if self.expr(node.predicate):
                block = node.block
                values = [self.expr(v) for v in node.iter_values]
                with _bindings(self.variables, zip((v.var for v in block.iter_vars), values)):
                    self.stmt(block)
        elif isinstance(node, tir.Block):
            if node.init is not None or len(node.match_buffers):
                raise UnsupportedTIR("The checker expects lowered block initialization and no buffer views")
            with _bindings(self.buffers, ()), _bindings(self.initialized, ()):
                for buffer in node.alloc_buffers:
                    shape, dtype = self._layout(buffer)
                    self._step(prod(shape))
                    self.buffers[buffer] = np.empty(shape, dtype=dtype)
                    self.initialized[buffer] = np.zeros(shape, dtype=np.bool_)
                self.stmt(node.body)
        elif isinstance(node, tir.Evaluate):
            self._evaluate(node.value)
        elif isinstance(node, tir.AssertStmt):
            if not self.expr(node.condition):
                raise ValueError(f"TIR assertion failed: {node.message}")
            self.stmt(node.body)
        else:
            raise UnsupportedTIR(f"Unsupported TIR statement {type(node).__name__}")

    def run(self):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            self.stmt(self.function.body)
