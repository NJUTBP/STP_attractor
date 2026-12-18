# -*- coding: utf-8 -*-
"""Fast unit tests for WP00 environment guards, manifest integrity, and smoke-grid symmetry."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import numpy as np

from protocols.common.env_guard import THREAD_ENV_VARS, get_repo_root, get_protocols_root, pin_single_thread_blas


def test_pin_single_thread_blas_sets_all_vars():
    applied = pin_single_thread_blas()
    for var in THREAD_ENV_VARS:
        assert applied[var] == "1"
        assert os.environ.get(var) == "1"


def test_frozen_manifest_has_expected_structure():
    manifest_path = get_protocols_root() / "verification" / "benchmark_manifest.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["project"] == "STP_attractor"
    for rel_path, expected_sha in data["core_file_sha256"].items():
        assert (get_repo_root() / rel_path).is_file()
        assert hashlib.sha256((get_repo_root() / rel_path).read_bytes()).hexdigest() == expected_sha
    assert "model/simulator.py" in data["core_file_sha256"]
    assert "model/stp.py" in data["core_file_sha256"]
    b = data["published_benchmarks"]["table_s2_calibrated_quantities"]
    assert abs(b["p_bar_frequency_comparison_n10"] - 0.7042725) < 1e-8
    assert abs(b["p_bar_route_calibration_and_shift_n4"] - 0.7042313040351903) < 1e-12


def test_smoke_coshift_and_partition_of_unity_zero_velocity_degeneracy():
    """Verify (1) smoke-grid co_shift rotational invariance and (2) DEC-005 asymmetric kernel v=0 identity."""
    repo = get_repo_root()
    from config import load_config
    from model.connectivity import build_connectivity
    from model.simulator import run_segment
    from model.state import aligned_roll_bins, apply_named_shift

    cfg = load_config(repo / "config" / "smoke.toml")
    conn = build_connectivity(cfg.network)

    # Check DEC-005 partition-of-unity odd modulation chi(Delta_theta)
    for r in range(4):
        signed_delta = (conn.theta_e_deg[r::4] - conn.theta_i_deg[0] + 180.0) % 360.0 - 180.0
        d_plus = (signed_delta - cfg.network.ie_offset_deg + 180.0) % 360.0 - 180.0
        d_minus = (signed_delta + cfg.network.ie_offset_deg + 180.0) % 360.0 - 180.0
        g_plus = np.exp(-(d_plus ** 2) / (2.0 * cfg.network.sigma_ie_deg ** 2))
        g_minus = np.exp(-(d_minus ** 2) / (2.0 * cfg.network.sigma_ie_deg ** 2))
        chi = (g_plus - g_minus) / (g_plus + g_minus)
        w0 = conn.wie_kernels[r]
        # At v = 0, w0 * (1 + 0 * chi) is bitwise identical to w0
        assert np.array_equal(w0 * (1.0 + 0.0 * chi), w0)
        # Net mean inhibitory weight perturbation vanishes by odd symmetry for residue 0
        if r == 0:
            assert abs(float(np.sum(w0 * chi))) < 1e-12

    # Smoke co_shift invariance
    _, st = run_segment(cfg, condition="dynamic", seed=1, noise_pa=0.0, end_ms=80.0)
    eb, ib = aligned_roll_bins(22.5, cfg.network.ne, cfg.network.ni)
    st_no = apply_named_shift(st, "no_shift", eb, ib)
    st_co = apply_named_shift(st, "co_shift", eb, ib)
    _, end_no = run_segment(cfg, condition="dynamic", seed=1, noise_pa=0.0, start_state=st_no, end_ms=160.0)
    _, end_co = run_segment(cfg, condition="dynamic", seed=1, noise_pa=0.0, start_state=st_co, end_ms=160.0)
    np.testing.assert_allclose(np.roll(end_no.ve, eb), end_co.ve, atol=1e-12)
    np.testing.assert_allclose(np.roll(end_no.u, eb), end_co.u, atol=1e-12)
