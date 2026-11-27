# RISC-V TIR to MLIR Checker

The checker compares buffer contents on both sides of RISC-V code generation.
It uses TileLang's `lower(..., target="riscv")` to get the TIR module and the
structured MLIR from the same compilation. The RISC-V builder applies
`LowerInitBlock` before code generation, so the checker applies that same
pass to the captured TIR before running it.

The TIR runs in a small interpreter. The emitted MLIR runs through the
TileLang host adapter with the configured MLIR optimizer. The checker gives
both sides copies of the same inputs and compares every argument buffer
after execution.

## Run the example

Build TileLang with RISC-V MLIR enabled and use the Buddy or LLVM tools
described in [Build on SG2044](../get_started/BuildOnSG2044.md). The host
adapter also works on supported Linux hosts without a RISC-V CPU. Set
`TILELANG_RISCV_OPT=mlir-opt` when using the LLVM tools without Buddy.

From the repository root:

```sh
python -m tilelang.tools.tir_mlir_checker examples/riscv/tir_mlir_check/add.py \
  --dump-dir /tmp/tilelang-add-check
```

A case file defines `make_cases()`, which returns a TIR `PrimFunc` and a
dictionary of named cases. Each case lists arguments in function order,
including initialized output buffers. Use contiguous NumPy arrays with
separate storage. Fill output buffers with a known initial value so a missing
store affects the comparison. The checker reports the first difference in
each case with the argument number, index, and both results. Argument
numbers and indices start at zero.

Exit code `0` means the cases matched, `1` means a difference was found,
`2` means the check could not run, and `3` means the TIR or input is outside
the supported subset. `--dump-dir` saves `input.tir` and `output.mlir`.

## Scope

The TIR interpreter covers serial and unrolled loops, blocks, scalar
arithmetic and comparisons, branch conditions, casts, and reads and writes
through contiguous buffers. It also covers reductions expressed with these
operations after block initialization has been lowered. TileLang kernels can
use launches with extent one, tile fills, and tile copies between matching,
non-overlapping regions. Vector expressions, wider thread launches, buffer
views, and other tile intrinsics can return an unsupported result.

Integer results compare exactly. For floating-point results, both
tolerances default to zero. Set `--atol` or `--rtol` when the operator allows
rounding differences. The comparison treats two NaNs at the same index as
equal and requires infinities to have the same sign.

A match applies to the supplied inputs. For differences, inspect the dumped
IR and reproduce the case with the host adapter to distinguish code
generation from host execution problems.

The use of paired IR snapshots and concrete input comparisons follows the
design of the [standalone TIR to MLIR checker](https://github.com/wyleeyuan/tilelang-tir-mlir-checker).
