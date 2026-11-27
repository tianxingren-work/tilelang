"""Run the RISC-V TIR to MLIR checker on a Python case file."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import runpy
import sys

from . import UnsupportedTIR, check


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_file", type=Path, help="Python file defining make_cases()")
    parser.add_argument("--dump-dir", type=Path, help="Save the input TIR and output MLIR here")
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=1_000_000, help="TIR evaluation limit per case")
    args = parser.parse_args(argv)
    try:
        make_cases = runpy.run_path(str(args.case_file)).get("make_cases")
        if not callable(make_cases):
            raise ValueError("The case file must define make_cases()")
        func, cases = make_cases()
        result = check(func, cases, rtol=args.rtol, atol=args.atol, max_steps=args.max_steps, dump_dir=args.dump_dir)
    except UnsupportedTIR as exc:
        print(f"Unsupported: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": "match" if result.passed else "mismatch", **asdict(result)}, indent=2))
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
