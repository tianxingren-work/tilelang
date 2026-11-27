"""Compare the TIR and structured MLIR at the RISC-V code generation boundary."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path

import numpy as np

from tilelang import tvm
from tilelang.engine import lower
from tilelang.jit.adapter.riscv import load_host_module

from ._host import HostPipeline
from ._tir import Interpreter, UnsupportedTIR

__all__ = ["CheckResult", "UnsupportedTIR", "check"]


@dataclass(frozen=True)
class Difference:
    case: str
    argument: int
    index: tuple[int, ...]
    tir: str
    mlir: str


@dataclass(frozen=True)
class CheckResult:
    cases: int
    differences: tuple[Difference, ...]

    @property
    def passed(self) -> bool:
        return not self.differences


def _copy_args(args):
    arrays = [value for value in args if isinstance(value, np.ndarray)]
    if any(not array.flags.c_contiguous for array in arrays):
        raise UnsupportedTIR("Use contiguous argument arrays")
    if any(np.shares_memory(a, b) for a, b in combinations(arrays, 2)):
        raise UnsupportedTIR("Argument arrays must have separate storage")
    return tuple(value.copy() if isinstance(value, np.ndarray) else value for value in args)


def _first_difference(name, tir_args, mlir_args, rtol, atol):
    for position, (expected, actual) in enumerate(zip(tir_args, mlir_args)):
        if not isinstance(expected, np.ndarray):
            continue
        if expected.dtype.kind == "f":
            with np.errstate(over="ignore", invalid="ignore"):
                matches = np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
        else:
            matches = actual == expected
        if not matches.all():
            flat = int(np.argmax(~matches))
            index = tuple(int(i) for i in np.unravel_index(flat, matches.shape))
            return Difference(name, position, index, str(expected[index]), str(actual[index]))
    return None


def check(func, cases, *, rtol=0.0, atol=0.0, max_steps=1_000_000, dump_dir=None) -> CheckResult:
    """Lower a PrimFunc and compare its buffer contents on named argument lists.

    Each case supplies all buffers in function argument order, including the
    initial contents of output buffers. The checker runs both sides on copies.
    The first difference from each case, if any, appears in the result.
    """
    if not isinstance(func, tvm.tir.PrimFunc):
        raise TypeError("Expected a TIR PrimFunc")
    if not len(func.buffer_map):
        raise UnsupportedTIR("The kernel has no argument buffers to compare")
    if func.attrs is None or "global_symbol" not in func.attrs:
        func = func.with_attr("global_symbol", "kernel")
    if not cases:
        raise ValueError("Provide at least one named case")
    if max_steps < 1 or any(not math.isfinite(tol) or tol < 0 for tol in (rtol, atol)):
        raise ValueError("Use a positive step limit and finite, nonnegative tolerances")

    artifact = lower(func, target="riscv")
    # The RISC-V build entry point applies LowerInitBlock before emitting MLIR.
    device_mod = tvm.tir.transform.LowerInitBlock()(artifact.device_mod)
    (tir_func,) = device_mod.functions.values()
    mlir_source = artifact.kernel_source
    if "Placeholder MLIR module" in mlir_source:
        raise UnsupportedTIR("Build TileLang with RISC-V MLIR enabled")
    if dump_dir is not None:
        path = Path(dump_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "input.tir").write_text(device_mod.script(), encoding="utf-8")
        (path / "output.mlir").write_text(mlir_source, encoding="utf-8")

    results = []
    library = None
    try:
        for name, raw_args in cases.items():
            args = tuple(raw_args)
            tir_args, mlir_args = _copy_args(args), _copy_args(args)
            Interpreter(tir_func, tir_args, max_steps).run()
            if library is None:
                library = load_host_module(mlir_source, function_name=str(tir_func.attrs["global_symbol"]), pipeline=HostPipeline())
            library(*mlir_args)
            difference = _first_difference(name, tir_args, mlir_args, rtol, atol)
            if difference is not None:
                results.append(difference)
    finally:
        if library is not None:
            library.close()
    return CheckResult(len(cases), tuple(results))
