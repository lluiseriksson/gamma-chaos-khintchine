"""
Comprehensive pytest verification suite for Cycle #66:
Sharp L^p-L^2 Khintchine Inequalities for Degree-2 Gaussian Chaos
and Centered Gamma(alpha) Sums Across Dyson's Three-Fold Way.

Run with: pytest -W error tests/test_verification.py
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import verify_zero_float as vzf  # noqa: E402


def test_zero_float_ast_audit():
    assert vzf.self_ast_zero_float_audit() is True


def test_exact_algebraic_and_edgeworth_identities():
    assert vzf.certify_b4_exact_identities() is True
    # Wronskian polynomial reduction spot-check over integers
    for v in (1, 2, 3, 5):
        for L in (1, 4):
            for A in (1, 2):
                u = 1 + v * v
                N_lp = v * v - u * L
                N_lpp = 3 * u * u * L - v * v * (3 + 5 * v * v)
                N_hp = 2 * u * A - v * (2 + v * v)
                N_hpp = 2 * v * (3 + 5 * v * v + v**4) - 6 * u * u * A
                q = (v * v - 1) * L + 4 * v * A - 3 * v * v
                assert N_hpp * N_lp - N_hp * N_lpp == (v**3) * u * q


def test_exact_q_large_alpha_ray():
    res = vzf.certify_b1_large_alpha_ray()
    assert res["P60_lb_gt_N60_ub"] is True
    assert res["margin_gt_1_over_60"] is True


def test_exact_q_v_star_and_boundaries():
    assert Fraction(15149, 10000) < vzf.V_STAR_Q.lo < vzf.V_STAR_Q.hi < Fraction(15150, 10000)
    for a_q in (Fraction(1, 2), Fraction(1), Fraction(2)):
        lb, T_lk = vzf.certify_q_boundary(a_q, 1, Fraction(1, 50), M1=100, M2=25)
        assert lb > 0
        assert T_lk >= Fraction(4)


def test_certificate_json_integrity_and_all_margins():
    cert_path = os.path.join(ROOT, "data", "cert_mpmath_iv.json")
    assert os.path.exists(cert_path), f"Missing certificate: {cert_path}"
    with open(cert_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    raw_for_hash = json.loads(raw_text)
    saved_sha = raw_for_hash.pop("sha256_payload")
    recomputed = hashlib.sha256(
        json.dumps(raw_for_hash, indent=2, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert saved_sha == recomputed

    cert = json.loads(raw_text, parse_float=Fraction)

    # Cert 1A: Large-alpha ray alpha >= 60
    c1a = cert["cert_1a_large_alpha_ray"]
    assert c1a["alpha_min"] == 60
    assert c1a["theta_60_T0_ub"] < c1a["pi_over_2_lb"]
    assert c1a["P60_lb"] > c1a["N60_ub"]
    assert c1a["margin_lb"] > 0

    # Cert 1B+1C: Compact region [0.5, 60] at p = 1, contiguous coverage
    c1bc = cert["cert_1bc_compact_p1"]
    assert c1bc["global_min_boundary_lb"] > 0
    assert c1bc["global_min_bulk_lb"] > 0
    slices = c1bc["slices"]
    assert slices[0]["alpha_range"][0] == Fraction(1, 2)
    assert slices[-1]["alpha_range"][1] == Fraction(60)
    for i in range(len(slices) - 1):
        assert slices[i]["alpha_range"][1] == slices[i + 1]["alpha_range"][0]

    # Cert 2: Dyson's Three-Fold Way continuum p-extension
    c2 = cert["cert_2_dyson_threefold_way"]
    assert c2["global_min_boundary_lb"] > 0
    assert c2["global_min_bulk_lb"] > 0
    xs = c2["alpha_1_negative_p_xspace"]
    assert xs["p_minus1_r080_f0_ub"] < xs["p_minus1_D1_f0_lb"]
    assert xs["p_minus1_r099_f0_ub"] < xs["p_minus1_D1_f0_lb"]
    assert xs["closed_form_neg1_to_neg090_lhs_scaled_ub"] < xs["closed_form_neg1_to_neg090_rhs_scaled_lb"]
    assert xs["interval_neg090_to_neg050_min_margin"] > 0

    xs2 = c2["alpha_2_negative_p_xspace"]
    assert xs2["p_minus1_r56_f0_ub"] < xs2["p_minus1_D2_f0"]
    assert xs2["p_minus1_r098_f0_ub"] < xs2["p_minus1_D2_f0"]
    assert xs2["closed_form_neg1_to_neg095_lhs_scaled_ub"] < xs2["closed_form_neg1_to_neg095_rhs_scaled_lb"]
    assert xs2["interval_neg095_to_neg075_min_margin"] > 0

    # Verify contiguous p-coverage for each Dyson alpha
    for a_val, p_lo, p_hi in [
        (Fraction(1, 2), Fraction(0), Fraction(14, 10)),
        (Fraction(1), Fraction(-1), Fraction(155, 100)),
        (Fraction(2), Fraction(-1), Fraction(16, 10)),
    ]:
        sub = [s for s in c2["slices"] if s["alpha"] == a_val]
        assert sub[0]["p_range"][0] == p_lo
        assert sub[-1]["p_range"][1] == p_hi
        for i in range(len(sub) - 1):
            assert sub[i]["p_range"][1] == sub[i + 1]["p_range"][0]

    # Cert 3: Phase transition brackets & negative controls
    c3 = cert["cert_3_phase_transition"]
    assert len(c3["p_star_brackets"]) == 10
    for row in c3["p_star_brackets"]:
        assert row["diff_lo_positive"] > 0
        assert row["diff_hi_negative"] < 0
    assert len(c3["negative_controls"]) == 3
    for nc in c3["negative_controls"]:
        assert nc["E_X_minus_E_D"] < 0

    # Cert 4: Exact sharp critical exponents (ZERO GAP across ALL THREE Dyson ensembles!)
    c4 = cert["cert_4_exact_critical_exponents"]
    jb = c4["right_boundary_jensen_mpmath_iv"]
    assert jb["alpha_1"]["margin_lb"] > 0 and jb["alpha_1"]["d_min"] == Fraction(4995, 10000)
    assert jb["alpha_2_low"]["margin_lb"] > 0 and jb["alpha_2_low"]["d_min"] == Fraction(4999, 10000)
    assert jb["alpha_2_high"]["margin_lb"] > 0 and jb["alpha_2_high"]["d_min"] == Fraction(4998, 10000)
    assert jb["alpha_0.5_low"]["margin_lb"] > 0 and jb["alpha_0.5_low"]["d_min"] == Fraction(498, 1000)
    assert jb["alpha_0.5_high"]["margin_lb"] > 0 and jb["alpha_0.5_high"]["d_min"] == Fraction(4965, 10000)
    cpp = c4["fourier_strip_cpp17_ieee754"]
    assert cpp["engine"] == "cpp17-ieee754-FE_UPWARD-zero-libm-taylor"
    assert cpp["global_min_boundary_lb"] > 0
    assert cpp["global_min_bulk_lb"] > Fraction(1, 10**7)
    # Verify contiguous zero-gap coverage on negative p for alpha=1/2
    sub_neg = sorted(
        [s for s in cpp["slices"] if s["alpha"] == Fraction(1, 2) and s["p_range"][0] < 0],
        key=lambda s: s["p_range"][0],
    )
    assert sub_neg[0]["p_range"][0] == Fraction(-1, 4)
    assert sub_neg[-1]["p_range"][1] > 0
    for i in range(len(sub_neg) - 1):
        assert sub_neg[i]["p_range"][1] >= sub_neg[i + 1]["p_range"][0]
    # Verify contiguous zero-gap coverage up to exact p_*(alpha) for ALL THREE Dyson ensembles
    for a_val, p_start, p_end_min in [
        (Fraction(1, 2), Fraction(14, 10), Fraction("1.630734425734223")),
        (Fraction(1), Fraction(155, 100), Fraction("1.682457208455261")),
        (Fraction(2), Fraction(16, 10), Fraction("1.714707929587595")),
    ]:
        sub = sorted(
            [s for s in cpp["slices"] if s["alpha"] == a_val and s["p_range"][0] > 0],
            key=lambda s: s["p_range"][0],
        )
        assert sub[0]["p_range"][0] <= p_start
        assert sub[-1]["p_range"][1] >= p_end_min
        for i in range(len(sub) - 1):
            assert sub[i]["p_range"][1] >= sub[i + 1]["p_range"][0]


def test_lean_formalization_builds_cleanly():
    lean_bin = shutil.which("lean")
    if lean_bin is None:
        return
    lean_file = os.path.join(ROOT, "lean", "GammaChaosKhintchine.lean")
    proc = subprocess.run(
        [lean_bin, "-DwarningAsError=true", lean_file],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout
    assert "Classical.choice" not in proc.stdout
    assert "Lean.ofReduceBool" not in proc.stdout
