"""Small inputs for a TIR to MLIR check."""

import numpy as np

from tilelang import tvm


def make_cases():
    func = tvm.script.from_source(
        """
# from tvm.script import tir as T
@T.prim_func
def add(A: T.Buffer((4,), "float32"), B: T.Buffer((4,), "float32"), C: T.Buffer((4,), "float32")):
    for i in T.serial(4):
        with T.block("add"):
            vi = T.axis.spatial(4, i)
            C[vi] = A[vi] + B[vi]
"""
    )
    cases = {
        "mixed_signs": (
            np.array([1, -2, 3, -4], dtype=np.float32),
            np.array([5, 6, -7, -8], dtype=np.float32),
            np.full(4, np.nan, dtype=np.float32),
        ),
        "zeros": (
            np.zeros(4, dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            np.full(4, np.nan, dtype=np.float32),
        ),
    }
    return func, cases
