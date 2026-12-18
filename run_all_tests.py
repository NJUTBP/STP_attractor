#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the complete STP_attractor unit, protocol-invariant, and figure-panel test suite.

Uses pytest when installed; otherwise executes a built-in zero-dependency test runner.
"""
from __future__ import annotations

import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parent


def _pin_env() -> dict[str, str]:
    env = os.environ.copy()
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[var] = "1"
        env[var] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    env.setdefault("MPLBACKEND", "Agg")
    return env


def _run_without_pytest() -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    search_dirs = [ROOT / "tests", ROOT / "protocols", ROOT / "make_figures" / "tests"]
    test_files: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            test_files.extend(sorted(d.rglob("test_*.py")))

    passed = 0
    failed = 0
    for idx, tf in enumerate(test_files):
        rel = tf.relative_to(ROOT)
        spec = importlib.util.spec_from_file_location(f"_stp_test_{idx}_{tf.stem}", tf)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        funcs = [
            (name, obj)
            for name, obj in inspect.getmembers(mod, inspect.isfunction)
            if name.startswith("test_") and obj.__module__ == mod.__name__
        ]
        for fname, fn in funcs:
            sig = inspect.signature(fn)
            try:
                with tempfile.TemporaryDirectory(prefix="stp_tmp_") as td:
                    kwargs = {}
                    if "tmp_path" in sig.parameters:
                        kwargs["tmp_path"] = Path(td)
                    fn(**kwargs)
                passed += 1
                print(f"PASS  {rel}::{fname}", flush=True)
            except Exception:
                failed += 1
                print(f"FAIL  {rel}::{fname}", flush=True)
                traceback.print_exc()

    print(f"\nSummary: {passed} passed, {failed} failed across {len(test_files)} test modules.", flush=True)
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    env = _pin_env()
    try:
        import pytest  # noqa: F401
        has_pytest = True
    except ImportError:
        has_pytest = False

    if has_pytest:
        extra = sys.argv[1:] if argv is None else argv
        return subprocess.call([sys.executable, "-m", "pytest", *extra], cwd=str(ROOT), env=env)
    return _run_without_pytest()


if __name__ == "__main__":
    raise SystemExit(main())
