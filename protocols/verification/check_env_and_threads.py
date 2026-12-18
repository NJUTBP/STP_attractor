#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP00 Step 1: Audit local Python environment, hardware topology, BLAS config, and worker scaling."""
from __future__ import annotations

import sys
from pathlib import Path

REV_ROOT = Path(__file__).resolve().parents[1]
if str(REV_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REV_ROOT.parent))

from protocols.common.env_guard import (  # noqa: E402
    get_repo_root,
    get_protocols_root,
    pin_single_thread_blas,
    setup_logger,
    utc_now_iso,
    write_json_atomic,
)

APPLIED_ENV = pin_single_thread_blas()

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
import importlib.metadata as importlib_meta  # noqa: E402
import io  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402


def _get_memory_info_windows_or_posix() -> dict:
    info: dict = {}
    if sys.platform.startswith("win"):
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                info["total_ram_gb"] = round(stat.ullTotalPhys / (1024**3), 2)
                info["avail_ram_gb"] = round(stat.ullAvailPhys / (1024**3), 2)
                info["memory_load_percent"] = int(stat.dwMemoryLoad)
        except Exception as exc:
            info["error"] = str(exc)
    else:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            info["total_ram_gb"] = round((pages * page_size) / (1024**3), 2)
        except Exception as exc:
            info["error"] = str(exc)
    return info


def _current_process_rss_mb() -> float:
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / (1024**2), 2)
        except Exception:
            return float("nan")
    else:
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports KB, macOS bytes
            return round(ru / 1024.0, 2)
        except Exception:
            return float("nan")
    return float("nan")


def _query_gpu() -> dict:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return {"available": True, "nvidia_smi": proc.stdout.strip().splitlines()}
        return {"available": False, "returncode": proc.returncode, "stderr": proc.stderr.strip()}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _benchmark_worker_task(payload: dict) -> dict:
    """Spawn-safe worker running a short full-size network segment (NE=1024, NI=256) for throughput profiling."""
    pin_single_thread_blas()
    repo_root = Path(payload["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from config import load_config
    from model.simulator import simulate

    t0 = time.perf_counter()
    cfg = load_config(repo_root / "config" / "phase4_causal.toml")
    cfg_short = replace(cfg, simulation=replace(cfg.simulation, duration_ms=float(payload["duration_ms"])))
    res = simulate(cfg_short, condition="dynamic", seed=int(payload["seed"]), noise_pa=0.0)
    elapsed = time.perf_counter() - t0
    return {
        "seed": int(payload["seed"]),
        "pid": os.getpid(),
        "elapsed_s": elapsed,
        "n_e_spikes": int(res.spike_times_e_ms.size),
        "peak_rss_mb": _current_process_rss_mb(),
    }


def run_worker_benchmark(repo_root: Path, worker_list: list[int], duration_ms: float, n_jobs: int, logger) -> list[dict]:
    records: list[dict] = []
    for w in worker_list:
        jobs = [{"repo_root": str(repo_root), "seed": s, "duration_ms": duration_ms} for s in range(n_jobs)]
        t_start = time.perf_counter()
        results = []
        if w <= 1:
            for jb in jobs:
                results.append(_benchmark_worker_task(jb))
        else:
            with ProcessPoolExecutor(max_workers=w) as pool:
                futs = [pool.submit(_benchmark_worker_task, jb) for jb in jobs]
                for fut in as_completed(futs):
                    results.append(fut.result())
        wall_s = time.perf_counter() - t_start
        sim_seconds_total = n_jobs * (duration_ms / 1000.0)
        sim_sec_per_wall_sec = sim_seconds_total / wall_s if wall_s > 0 else float("nan")
        est_8s_trials_per_min = (sim_sec_per_wall_sec / 8.0) * 60.0 if np.isfinite(sim_sec_per_wall_sec) else float("nan")
        max_worker_rss_mb = float(np.nanmax([r["peak_rss_mb"] for r in results])) if results else float("nan")
        rec = {
            "workers": int(w),
            "n_jobs": int(n_jobs),
            "segment_duration_ms": float(duration_ms),
            "wall_time_s": round(wall_s, 4),
            "sim_seconds_per_wall_second": round(sim_sec_per_wall_sec, 3),
            "estimated_8s_full_trials_per_min": round(est_8s_trials_per_min, 2),
            "max_worker_peak_rss_mb": max_worker_rss_mb,
            "unique_worker_pids": len({r["pid"] for r in results}),
        }
        records.append(rec)
        logger.info(
            "Worker benchmark w=%2d: wall=%.2fs | throughput=%.2f sim-s/s (~%.1f 8s-trials/min) | max_worker_RSS=%.1f MB",
            w,
            wall_s,
            sim_sec_per_wall_sec,
            est_8s_trials_per_min,
            max_worker_rss_mb,
        )
    return records


def main(argv=None) -> int:
    repo_root = get_repo_root()
    rev_root = get_protocols_root()

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "results" / "protocols" / "env_check",
    )
    ap.add_argument(
        "--benchmark-workers",
        type=str,
        default="1,4,8,12,16",
        help="Comma-separated worker counts to benchmark on short full-network segments (empty or '0' to skip)",
    )
    ap.add_argument("--benchmark-duration-ms", type=float, default=500.0)
    ap.add_argument("--benchmark-jobs", type=int, default=16)
    args = ap.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("wp00_env", out_dir / "env_check.log")

    logger.info("Starting WP00 environment & hardware audit at %s", utc_now_iso())
    logger.info("Repository root: %s", repo_root)
    logger.info("Python executable: %s (%s)", sys.executable, sys.version.replace("\n", " "))

    # Parse requirements.txt
    req_path = repo_root / "requirements.txt"
    expected_reqs: dict[str, str] = {}
    if req_path.is_file():
        for line in req_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "==" in s:
                k, v = s.split("==", 1)
                expected_reqs[k.strip()] = v.strip()

    installed_packages: dict[str, dict] = {}
    for pkg in ("numpy", "scipy", "pandas", "matplotlib", "PyMuPDF", "pytest"):
        try:
            ver = importlib_meta.version(pkg)
            installed_packages[pkg] = {
                "installed": ver,
                "expected_readme": expected_reqs.get(pkg),
                "exact_match": (ver == expected_reqs.get(pkg)) if pkg in expected_reqs else None,
            }
        except importlib_meta.PackageNotFoundError:
            installed_packages[pkg] = {
                "installed": None,
                "expected_readme": expected_reqs.get(pkg),
                "exact_match": False,
            }

    # Check PyMuPDF import (`import fitz`)
    try:
        import fitz  # noqa: F401
        pymupdf_import_ok = True
    except Exception as exc:
        pymupdf_import_ok = False
        installed_packages["PyMuPDF"]["import_error"] = str(exc)

    # Capture numpy show_config
    buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = buf
        np.show_config()
    finally:
        sys.stdout = old_stdout
    numpy_blas_text = buf.getvalue()

    cpu_count = os.cpu_count() or 1
    mem_info = _get_memory_info_windows_or_posix()
    gpu_info = _query_gpu()

    worker_benchmarks: list[dict] = []
    raw_w = args.benchmark_workers.strip()
    if raw_w and raw_w != "0":
        w_list = [int(x) for x in raw_w.split(",") if x.strip() and int(x.strip()) > 0]
        w_list = [w for w in w_list if w <= max(cpu_count, 1)]
        if 1 not in w_list:
            w_list = [1] + w_list
        logger.info(
            "Running full-network (%d E / %d I) short-segment (%.0f ms x %d jobs) multiprocessing throughput test...",
            1024,
            256,
            args.benchmark_duration_ms,
            args.benchmark_jobs,
        )
        worker_benchmarks = run_worker_benchmark(
            repo_root,
            w_list,
            float(args.benchmark_duration_ms),
            int(args.benchmark_jobs),
            logger,
        )

    recommended_workers = 1
    if worker_benchmarks:
        best = max(worker_benchmarks, key=lambda r: r["sim_seconds_per_wall_second"])
        # Prefer smallest worker count achieving >= 92% of peak measured throughput
        peak_tp = best["sim_seconds_per_wall_second"]
        near_peak = [r["workers"] for r in worker_benchmarks if r["sim_seconds_per_wall_second"] >= 0.92 * peak_tp]
        recommended_workers = min(near_peak) if near_peak else best["workers"]

    report = {
        "timestamp_utc": utc_now_iso(),
        "hostname": platform.node(),
        "os_platform": platform.platform(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_minor_matches_3_11": sys.version_info[:2] == (3, 11),
        "logical_cpu_count": cpu_count,
        "processor": platform.processor(),
        "memory": mem_info,
        "gpu": gpu_info,
        "pinned_thread_env": APPLIED_ENV,
        "packages": installed_packages,
        "pymupdf_fitz_import_ok": pymupdf_import_ok,
        "core_packages_present": all(
            installed_packages[p]["installed"] is not None for p in ("numpy", "scipy", "pandas", "matplotlib", "pytest")
        ),
        "numpy_show_config": numpy_blas_text,
        "worker_throughput_benchmark": worker_benchmarks,
        "recommended_workers_for_batch2": int(recommended_workers),
    }

    out_json = write_json_atomic(report, out_dir / "wp00_env_report.json")
    logger.info("Recommended --workers for Batch 2 based on empirical measurement: %d", recommended_workers)
    logger.info("Wrote WP00 environment report to %s", out_json)

    if not report["core_packages_present"]:
        logger.error("One or more required core scientific Python packages are missing!")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
