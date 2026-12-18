# -*- coding: utf-8 -*-
"""Single-thread BLAS guard, path resolution, logging, and SHA256 helpers.

IMPORTANT: Import ``pin_single_thread_blas()`` BEFORE importing numpy/scipy in
any CLI entry script or multiprocessing worker module.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def pin_single_thread_blas() -> dict[str, str]:
    """Pin BLAS/OpenMP thread counts to 1 to prevent oversubscription under multiprocessing."""
    applied: dict[str, str] = {}
    for var in THREAD_ENV_VARS:
        os.environ[var] = "1"
        applied[var] = os.environ[var]
    os.environ.setdefault("MPLBACKEND", "Agg")
    return applied


def get_repo_root() -> Path:
    """Resolve repository root (parent of protocols/) and ensure it is on sys.path."""
    rev_root = Path(__file__).resolve().parents[1]
    repo_root = rev_root.parent
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return repo_root


def get_protocols_root() -> Path:
    return Path(__file__).resolve().parents[1]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(data: dict | list, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    tmp.replace(p)
    return p


def setup_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        lp = Path(log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(lp, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
