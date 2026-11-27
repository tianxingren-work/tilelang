"""Run the host adapter's MLIR passes with the configured optimizer."""

import subprocess

from tilelang.jit.adapter.riscv.libgen import (
    _POST_LOW_PRECISION_LEGALIZATION_PASSES,
    _PRE_LOW_PRECISION_LEGALIZATION_PASSES,
)
from tilelang.tladapter import resolve_optimizer


class HostPipeline:
    def run(self, source):
        passes = _PRE_LOW_PRECISION_LEGALIZATION_PASSES + _POST_LOW_PRECISION_LEGALIZATION_PASSES
        pipeline = f"builtin.module({','.join(passes)})"
        result = subprocess.run(
            [str(resolve_optimizer()), f"--pass-pipeline={pipeline}"],
            input=source,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "The MLIR optimizer failed")
        return result.stdout
