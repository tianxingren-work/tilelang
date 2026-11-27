"""Tests for the RISC-V TIR to MLIR checker."""

from pathlib import Path
import runpy

import numpy as np
import pytest

from tilelang import tvm
from tilelang.tools import tir_mlir_checker as checker
from tilelang.tools.tir_mlir_checker._tir import Interpreter


EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "riscv" / "tir_mlir_check" / "add.py"


def _cases():
    return runpy.run_path(str(EXAMPLE))["make_cases"]()


def test_interprets_tir_blocks_and_stores():
    func, cases = _cases()
    for lhs, rhs, out in cases.values():
        Interpreter(func, (lhs, rhs, out), 1000).run()
        np.testing.assert_array_equal(out, lhs + rhs)


def test_interprets_lowered_reduction():
    func = tvm.script.from_source(
        """
# from tvm.script import tir as T
@T.prim_func
def reduction(A: T.Buffer((2, 3), "int32"), B: T.Buffer((2,), "int32")):
    for i, k in T.grid(2, 3):
        with T.block("sum"):
            vi, vk = T.axis.remap("SR", [i, k])
            with T.init():
                B[vi] = 0
            B[vi] = B[vi] + A[vi, vk]
"""
    )
    mod = tvm.tir.transform.LowerInitBlock()(tvm.IRModule({"reduction": func}))
    values = np.arange(6, dtype=np.int32).reshape(2, 3)
    out = np.full(2, -1, dtype=np.int32)
    Interpreter(mod["reduction"], (values, out), 1000).run()
    np.testing.assert_array_equal(out, np.array([3, 12], dtype=np.int32))


def test_reports_unsupported_tir():
    func, cases = _cases()
    with pytest.raises(checker.UnsupportedTIR, match="step limit"):
        Interpreter(func, cases["mixed_signs"], 1).run()


def test_reports_first_difference_and_preserves_cases(monkeypatch):
    func, cases = _cases()

    class Library:
        def __call__(self, lhs, rhs, out):
            out[:] = lhs - rhs

        def close(self):
            pass

    class Artifact:
        device_mod = tvm.IRModule({"add": func})
        kernel_source = "test MLIR"

    monkeypatch.setattr(checker, "lower", lambda func, target: Artifact())
    monkeypatch.setattr(checker, "load_host_module", lambda source, function_name: Library())
    result = checker.check(func, cases)
    assert result.cases == 2
    assert result.differences == (checker.Difference("mixed_signs", 2, (0,), "6.0", "-4.0"),)
    assert np.isnan(cases["mixed_signs"][2]).all()


def test_real_lowering_and_arithmetic_change(tmp_path, monkeypatch):
    func, cases = _cases()
    artifact = checker.lower(func, target="riscv")
    if "Placeholder MLIR module" in artifact.kernel_source:
        pytest.skip("TileLang was built without RISC-V MLIR")
    native_loader = checker.load_host_module

    result = checker.check(func, cases, dump_dir=tmp_path)
    assert result.passed
    assert result.cases == 2
    assert "def add" in (tmp_path / "input.tir").read_text()
    assert "func.func @add" in (tmp_path / "output.mlir").read_text()

    def load_changed_mlir(source, *, function_name):
        assert "arith.addf" in source
        return native_loader(source.replace("arith.addf", "arith.subf", 1), function_name=function_name)

    monkeypatch.setattr(checker, "load_host_module", load_changed_mlir)
    changed = checker.check(func, cases)
    assert changed.differences == (checker.Difference("mixed_signs", 2, (0,), "6.0", "-4.0"),)
