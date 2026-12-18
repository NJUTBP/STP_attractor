#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified CLI runner for extended circuit and dynamical protocols (Sections 3.4-3.6 & S7, S12-S14).

Usage from the repository root:
    python protocols/run_extended_simulations.py --stage tests
    python protocols/run_extended_simulations.py --stage graded_routes --workers 16
    python protocols/run_extended_simulations.py --stage target_stp --workers 16
    python protocols/run_extended_simulations.py --stage driven_motion --workers 16
    python protocols/run_extended_simulations.py --stage all --workers 16
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_step(idx: int, total: int, title: str, cmd_args: list[str]) -> None:
    print(f"\n==================== Step {idx}/{total}: {title} ====================", flush=True)
    print(f"Command: {sys.executable} {' '.join(cmd_args)}", flush=True)
    env = os.environ.copy()
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[var] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("MPLBACKEND", "Agg")
    t0 = time.perf_counter()
    rc = subprocess.call([sys.executable, "-u", *cmd_args], cwd=str(REPO_ROOT), env=env)
    dt_s = time.perf_counter() - t0
    print(f"[Step {idx}/{total}] Finished in {dt_s:.1f}s (exit code {rc})", flush=True)
    if rc != 0:
        raise RuntimeError(f"Step '{title}' failed with exit code {rc}.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16, help="Parallel worker processes (default: 16)")
    ap.add_argument(
        "--stage",
        choices=("all", "tests", "regression", "graded_routes", "target_stp", "driven_motion"),
        default="tests",
        help="Protocol stage to execute (default: tests)",
    )
    args = ap.parse_args(argv)

    steps: list[tuple[str, list[str]]] = []
    if args.stage in ("all", "tests"):
        steps.append(("Unit & Mathematical Invariant Test Suite", ["run_all_tests.py"]))
    if args.stage in ("all", "regression"):
        steps.append(("Full-Network Numerical Invariance Regression", ["protocols/verification/run_numerical_regression.py"]))
    if args.stage in ("all", "graded_routes"):
        steps.append(("Graded Route Attenuation (Sec. 3.5 & Sec. S12)", [
            "protocols/graded_routes/run_graded_routes.py", "--workers", str(args.workers)
        ]))
    if args.stage in ("all", "target_stp"):
        steps.append(("Target-Dependent Inhibitory Subpopulation STP (Sec. 3.5 & Sec. S13)", [
            "protocols/target_dependent_stp/run_target_dependent_stp.py", "--workers", str(args.workers)
        ]))
    if args.stage in ("all", "driven_motion"):
        steps.append(("Driven Bump Motion under Signed I->E Kernel Shifts (Sec. 3.6 & Sec. S14)", [
            "protocols/driven_motion/run_driven_motion.py", "--workers", str(args.workers)
        ]))

    for i, (title, cmd) in enumerate(steps, 1):
        _run_step(i, len(steps), title, cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
