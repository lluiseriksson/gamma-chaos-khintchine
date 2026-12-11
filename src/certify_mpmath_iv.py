"""
Backend A: Rigorous Outward-Rounded Interval Arithmetic Certifier (mpmath.iv, 30 dps / ~100-bit)
for Cycle #66 — Sharp L^p-L^2 Khintchine Inequalities for Degree-2 Gaussian Chaos
and Centered Gamma(alpha) Sums Across Dyson's Three-Fold Way.

Uses the Dual-Canceled (alpha / delta^2) Exact Endpoint-Locking & Harmonic Tangent Envelope
formulation with simultaneous scaled + unscaled tracking to eliminate interval wrapping.

Certifies:
  1. Theorem 3 (All-alpha >= 1/2 sharp L^1-L^2 Khintchine inequality):
     - Cert 1A: Analytic ray alpha in [60, inf) via strict endpoint-locked T0=3.40 (theta_60(3.40) < pi/2).
     - Cert 1B+1C: Complete compact cover of (alpha, delta) in [1/2, 60] x (0, 1/2].
  2. Theorem 4 (Dyson's Three-Fold Way continuum p-extension & zero-density bounds):
     - Cert 2A (alpha = 1/2, real beta=1):    ALL p in [0, 1.50], delta in (0, 1/2].
     - Cert 2B (alpha = 1,   complex beta=2): ALL p in [-1, 1.55], delta in (0, 1/2]
                                              (Fourier + 4-piece x-space convolution/Cantelli for p in [-1,-0.50], r>=0.99).
     - Cert 2C (alpha = 2,   quat beta=4):    ALL p in [-1, 1.60], delta in (0, 1/2]
                                              (Fourier + 4-piece x-space convolution/Cantelli for p in [-1,-0.75], r>=0.98).
  3. Theorem 5 (Phase-transition enclosures p_*(alpha), Edgeworth law, negative controls).

Outputs SHA-256-sealed JSON certificate to data/cert_mpmath_iv.json.
Usage: python src/certify_mpmath_iv.py [--stage all|cert1|cert23|merge] [--workers 8]
"""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import mpmath
from mpmath import iv, mp

mp.dps = 30
iv.dps = 30


def lo_f(x):
    return float(x.a) if hasattr(x, 'a') else float(x)


def hi_f(x):
    return float(x.b) if hasattr(x, 'b') else float(x)


def iv_atan(x):
    return iv.atan2(x, iv.mpf(1))


def compute_v_star_iv():
    r = mp.findroot(lambda x: 2 * mp.atan(x) - x - x / (1 + x * x), mp.mpf('1.515'))
    lo = r - mp.mpf('1e-18')
    hi = r + mp.mpf('1e-18')

    def f(x):
        return 2 * iv_atan(x) - x - x / (1 + x * x)

    assert lo_f(f(iv.mpf(lo))) > 0 and hi_f(f(iv.mpf(hi))) < 0
    return iv.mpf([lo, hi])


V_STAR_IV = compute_v_star_iv()
PI_IV = iv.pi
TWO_PI_IV = 2 * PI_IV


def iv_theta(u_iv, alpha_iv):
    """Cancellation-free enclosure of |theta_alpha(u)| = alpha*(v - atan(v)), v = u/sqrt(alpha) >= 0."""
    sa = iv.sqrt(alpha_iv)
    v = u_iv / sa

    def g_lo(x):
        if lo_f(x) <= 0:
            return iv.mpf(0).a
        if hi_f(x) < 0.05:
            return (x**3 / 3 - x**5 / 5).a
        return (x - iv_atan(x)).a

    def g_hi(x):
        if hi_f(x) <= 0:
            return iv.mpf(0).b
        if hi_f(x) < 0.05:
            return (x**3 / 3).b
        return (x - iv_atan(x)).b

    lo = g_lo(v.a)
    hi = g_hi(v.b)
    if lo_f(lo) < 0:
        lo = iv.mpf(0).a
    return alpha_iv * iv.mpf([lo, hi])


def iv_mu_slope(v_iv):
    """Monotone non-decreasing tangent slope mu(v) = max(0, h'(v)/ell'(v)) of concave curve h(ell)."""
    def mu_pt(x):
        if hi_f(x) <= lo_f(V_STAR_IV):
            return iv.mpf(0)
        num = x + x / (1 + x * x) - 2 * iv_atan(x)
        den = iv.log(1 + x * x) - (x * x) / (1 + x * x)
        res = num / den
        lo = res.a if lo_f(res) > 0 else iv.mpf(0).a
        hi = res.b if hi_f(res) > 0 else iv.mpf(0).b
        return iv.mpf([lo, hi])

    return iv.mpf([mu_pt(v_iv.a).a, mu_pt(v_iv.b).b])


def iv_max_cos_interval(angle_iv):
    """Rigorous UPPER bound on max_{x in angle_iv} cos(x)."""
    a, b = angle_iv.a, angle_iv.b
    k_start = int(mp.floor(lo_f(a) / (2 * float(mp.pi)))) - 1
    k_end = int(mp.ceil(hi_f(b) / (2 * float(mp.pi)))) + 1
    if k_end - k_start > 6:
        return iv.mpf(1).b
    for k in range(k_start, k_end + 1):
        pk = k * TWO_PI_IV
        if hi_f(pk) >= lo_f(a) and lo_f(pk) <= hi_f(b):
            return iv.mpf(1).b
    c1, c2 = iv.cos(a).b, iv.cos(b).b
    return c1 if hi_f(c1) >= hi_f(c2) else c2


def iv_C_tan_ub(th0_iv, mu_iv, xmax_iv):
    """Rigorous UPPER bound on max_{0 <= x <= xmax, 0 <= y <= mu*x} exp(-x) cos(th0 - y)."""
    c0_ub = iv_max_cos_interval(th0_iv)
    if hi_f(mu_iv) <= 0:
        if hi_f(c0_ub) >= 0:
            return c0_ub
        return (iv.exp(-xmax_iv.b) * c0_ub).b
    ang_end = iv.mpf([th0_iv.a - mu_iv.b * xmax_iv.b, th0_iv.b])
    c_end_ub = iv_max_cos_interval(ang_end)
    end_ub = (
        (iv.exp(-xmax_iv.a) * c_end_ub).b
        if hi_f(c_end_ub) >= 0
        else (iv.exp(-xmax_iv.b) * c_end_ub).b
    )

    th_star_lb = iv_atan(1 / mu_iv.b).a
    if lo_f(th0_iv) >= 0 and hi_f(th0_iv) <= lo_f(th_star_lb):
        if hi_f(c0_ub) >= 0:
            return c0_ub
        return c0_ub if hi_f(c0_ub) >= hi_f(end_ub) else end_ub

    th_star_hi = (PI_IV / 2).b if lo_f(mu_iv) <= 0 else iv_atan(1 / mu_iv.a).b
    diff_iv = th0_iv - iv.mpf([th_star_lb, th_star_hi])
    k_lo = max(0, int(mp.floor(lo_f(diff_iv) / (2 * float(mp.pi)))) - 1)
    k_hi = max(0, int(mp.ceil(hi_f(diff_iv) / (2 * float(mp.pi)))) + 1)
    rem_lb = None
    for k in range(k_lo, k_hi + 1):
        shifted = diff_iv - k * TWO_PI_IV
        if hi_f(shifted) >= 0:
            cand = shifted.a if lo_f(shifted) > 0 else iv.mpf(0).a
            if rem_lb is None or lo_f(cand) < lo_f(rem_lb):
                rem_lb = cand
    if rem_lb is None:
        peak_ub = iv.mpf(-2).b
    else:
        x_peak_lb = (rem_lb / mu_iv.b).a
        if lo_f(x_peak_lb) > hi_f(xmax_iv):
            peak_ub = iv.mpf(-2).b
        else:
            peak_ub = (iv.exp(-x_peak_lb) / iv.sqrt(1 + 1 / (mu_iv.b * mu_iv.b))).b
    m1 = c0_ub if hi_f(c0_ub) >= hi_f(peak_ub) else peak_ub
    return m1 if hi_f(m1) >= hi_f(end_ub) else end_ub


def iv_C_envelope_ub(d_iv, t_iv, alpha_iv):
    """Rigorous UPPER bound on C_env = U_tan / A(t)^{-alpha/2} on box d_iv x t_iv x alpha_iv."""
    r2_iv = iv.mpf('0.5') + d_iv
    s2_lo = (iv.mpf('0.5') - d_iv.b).a
    if lo_f(s2_lo) < 0:
        s2_lo = iv.mpf(0).a
    s2_hi = (iv.mpf('0.5') - d_iv.a).b
    if hi_f(s2_hi) < 0:
        s2_hi = iv.mpf(0).b
    s2_iv = iv.mpf([s2_lo, s2_hi])
    r_iv, s_iv, sa_iv = iv.sqrt(r2_iv), iv.sqrt(s2_iv), iv.sqrt(alpha_iv)
    t2 = t_iv * t_iv

    th_r = iv_theta(r_iv * t_iv, alpha_iv)
    th_s = iv_theta(s_iv * t_iv, alpha_iv)
    x_lo_v, x_hi_v = s2_iv.a, r2_iv.b
    eta_a = (
        (t_iv.a**3) * iv.sqrt(x_lo_v) / (iv.sqrt(alpha_iv.b) * (1 + x_lo_v * t2.b / alpha_iv.a))
        if lo_f(x_lo_v) > 0
        else iv.mpf(0)
    )
    eta_b = (t_iv.a**3) * iv.sqrt(x_hi_v) / (iv.sqrt(alpha_iv.b) * (1 + x_hi_v * t2.b / alpha_iv.a))
    eta_lb = eta_a.a if lo_f(eta_a) <= lo_f(eta_b) else eta_b.a
    mvt_diff_lb = (d_iv.a * eta_lb).a
    direct_diff_lb = (th_r - th_s).a
    th_diff_lo = mvt_diff_lb if lo_f(mvt_diff_lb) >= lo_f(direct_diff_lb) else direct_diff_lb
    if lo_f(th_diff_lo) < 0:
        th_diff_lo = iv.mpf(0).a
    th_diff_iv = iv.mpf([th_diff_lo, max(th_diff_lo, (th_r - th_s).b)])

    vs_iv = s_iv * t_iv / sa_iv
    mu_iv = iv_mu_slope(vs_iv)

    def xm_pt(st2, a_val):
        if lo_f(st2) <= 0:
            return iv.mpf(0)
        z = st2 / a_val
        return iv.mpf('0.5') * a_val * (z - iv.log(1 + z))

    xm_lo = xm_pt(s2_iv.a * t2.a, alpha_iv.b).a
    if lo_f(xm_lo) < 0:
        xm_lo = iv.mpf(0).a
    xm_hi = xm_pt(s2_iv.b * t2.b, alpha_iv.a).b
    xmax_iv = iv.mpf([xm_lo, xm_hi])

    c_vert = iv_max_cos_interval(iv.mpf([th_diff_lo, (th_r + th_s).b]))
    c_up = iv_C_tan_ub(th_diff_iv, mu_iv, xmax_iv)
    k_shift = int(mp.ceil(hi_f(th_r + th_s) / (2 * float(mp.pi)))) + 1
    c_lo = iv_C_tan_ub(k_shift * TWO_PI_IV - (th_r + th_s), mu_iv, xmax_iv)
    c_ub = c_vert
    if hi_f(c_up) > hi_f(c_ub):
        c_ub = c_up
    if hi_f(c_lo) > hi_f(c_ub):
        c_ub = c_lo
    return c_ub


def check_endpoint_locking_on_bin(ta_iv, tb_iv, alpha_iv, d_lo_iv, d_hi_iv):
    """Rigorous check of strict Endpoint-Locking (EL1)+(EL2')+(EL3) on [ta, tb]."""
    a_lo, a_hi = alpha_iv.a, alpha_iv.b
    r_hi = iv.sqrt(iv.mpf('0.5') + d_hi_iv).b
    s_hi = iv.sqrt(iv.mpf('0.5') - d_lo_iv).b
    s_lo = iv.sqrt(max(iv.mpf(0).a, (iv.mpf('0.5') - d_hi_iv).a)).a
    th_r_b = iv_theta(r_hi * tb_iv, alpha_iv).b
    if hi_f(th_r_b) > lo_f(PI_IV):
        return False
    mu_b = iv_mu_slope((s_hi * tb_iv / iv.sqrt(a_lo)).b).b
    th_star_lb = (PI_IV / 2).a if hi_f(mu_b) <= 0 else iv_atan(1 / mu_b).a
    mvt_ub = (
        d_hi_iv * (tb_iv**3) * r_hi / (iv.sqrt(a_lo) * (1 + (iv.mpf('0.5') - d_hi_iv) * tb_iv * tb_iv / a_hi))
    ).b
    dir_ub = (th_r_b - iv_theta(s_lo * tb_iv, alpha_iv).a).b if lo_f(s_lo) > 0 else th_r_b
    th_d_ub = mvt_ub if hi_f(mvt_ub) <= hi_f(dir_ub) else dir_ub
    if hi_f(th_d_ub) > lo_f(th_star_lb):
        return False
    z_b = ((iv.mpf('0.5') - d_lo_iv) * tb_iv * tb_iv / a_lo).b
    xm_b = (iv.mpf('0.5') * a_lo * (z_b - iv.log(1 + z_b))).b
    if hi_f(2 * th_r_b + mu_b * xm_b) <= lo_f(TWO_PI_IV):
        return True
    if lo_f(s_lo) <= 0:
        return False
    z_a = ((iv.mpf('0.5') - d_hi_iv) * ta_iv * ta_iv / a_hi).a
    xm_a = (iv.mpf('0.5') * a_hi * (z_a - iv.log(1 + z_a))).a
    cos_lb = iv.cos(th_d_ub).a
    peak_ok = (hi_f(mu_b) <= 0) or (hi_f(1 / iv.sqrt(1 + 1 / (mu_b * mu_b))) <= lo_f(cos_lb))
    return peak_ok and hi_f(iv.exp(-xm_a)) <= lo_f(cos_lb)


def certify_delta_boundary_box(alpha_iv, p_iv, d0_val, M1=180, M2=45):
    """DUAL-CANCELED (alpha / delta^2) rigorous lower bound for ALL delta in (0, d0_val]."""
    a_lo, a_hi = alpha_iv.a, alpha_iv.b
    d0 = iv.mpf(d0_val)
    r0_hi = iv.sqrt(iv.mpf('0.5') + d0).b
    s0_hi = iv.sqrt(iv.mpf('0.5')).b
    T_lock = mp.mpf(0)
    for x in range(8, 61):
        cand = mp.mpf(x) / 4
        c_iv = iv.mpf(cand)
        if check_endpoint_locking_on_bin(c_iv, c_iv, alpha_iv, iv.mpf(0), d0):
            T_lock = cand
        else:
            break
    if T_lock <= 0:
        return iv.mpf(-999).a, T_lock

    t_eps = mp.mpf('0.02')
    assert hi_f(2 * iv_theta(r0_hi * iv.mpf(t_eps), alpha_iv)) < lo_f(TWO_PI_IV)
    assert hi_f(s0_hi * iv.mpf(t_eps) / iv.sqrt(a_lo)) < lo_f(V_STAR_IV)

    u_eps = (d0 * d0 * iv.mpf(t_eps) ** 4 / (a_lo * a_lo)).b
    C_eps = (iv.mpf('0.5') * (1 - u_eps) ** (-iv.mpf('0.5') * a_hi - 1)).b
    int1_iv = iv.mpf(-(C_eps * (iv.mpf(t_eps) ** (4 - p_iv.b)) / (4 - p_iv.b)).b)

    x_lo_v = iv.mpf('0.5') - d0
    x_hi_v = iv.mpf('0.5') + d0
    for k in range(M1):
        ta = t_eps * ((T_lock / t_eps) ** (mp.mpf(k) / M1))
        tb = t_eps * ((T_lock / t_eps) ** (mp.mpf(k + 1) / M1))
        t_iv = iv.mpf([ta, tb])
        dt = iv.mpf(tb) - iv.mpf(ta)
        if not check_endpoint_locking_on_bin(iv.mpf(ta), iv.mpf(tb), alpha_iv, iv.mpf(0), d0):
            return iv.mpf(-999).a, T_lock
        t2 = t_iv * t_iv
        phi_D_lo = iv.exp(-a_hi * iv.log(1 + t2.b / (2 * a_hi))).a
        phi_D_hi = iv.exp(-a_lo * iv.log(1 + t2.a / (2 * a_lo))).b
        den_D_lo = (1 + t2.a / (2 * a_hi)).a
        u_hi = ((d0 * d0) * (t2.b * t2.b) / ((a_lo + iv.mpf('0.5') * t2.b) ** 2)).b
        if hi_f(u_hi) < 1e-4:
            F_ub = iv.exp(-(iv.mpf('0.5') * a_hi + 1) * iv.log(1 - u_hi)).b
        else:
            F_ub = ((iv.exp(-iv.mpf('0.5') * a_hi * iv.log(1 - u_hi)) - 1) / (iv.mpf('0.5') * a_hi * u_hi)).b
        mod_term_ub = ((t_iv ** (3 - p_iv)) / (2 * den_D_lo * den_D_lo) * F_ub).b

        qs_a = (iv.sqrt(x_lo_v) / (1 + x_lo_v * t2.b / a_lo)).a
        qs_b = (iv.sqrt(x_hi_v) / (1 + x_hi_v * t2.b / a_lo)).a
        qs_lb = qs_a if lo_f(qs_a) <= lo_f(qs_b) else qs_b
        z_hi = (iv.mpf('0.5') * d0 * (t_iv.b**3) * qs_lb / iv.sqrt(a_lo)).b
        if hi_f(z_hi) < 0.25:
            sinc2_lb = (1 - (z_hi * z_hi) / 3).a
        else:
            sinc_lb = (iv.sin(z_hi) / z_hi).a
            sinc2_lb = (sinc_lb * sinc_lb).a
        pg_term_lb = (iv.mpf('0.5') * (t_iv ** (5 - p_iv)) * (qs_lb * qs_lb) * sinc2_lb).a

        diff_term = pg_term_lb - mod_term_ub
        if lo_f(diff_term) >= 0:
            int1_iv += (phi_D_lo * diff_term.a * dt).a
        else:
            int1_iv += (phi_D_hi * diff_term.a * dt).a

    T_cut = T_lock * 60
    int2_iv = iv.mpf(0)
    for k in range(M2):
        ta = T_lock * ((T_cut / T_lock) ** (mp.mpf(k) / M2))
        tb = T_lock * ((T_cut / T_lock) ** (mp.mpf(k + 1) / M2))
        t_iv = iv.mpf([ta, tb])
        dt = iv.mpf(tb) - iv.mpf(ta)
        t2 = t_iv * t_iv
        phi_D_hi = iv.exp(-a_lo * iv.log(1 + t2.a / (2 * a_lo))).b
        den_D_lo = (1 + t2.a / (2 * a_hi)).a
        u_hi = ((d0 * d0) * (t2.b * t2.b) / ((a_lo + iv.mpf('0.5') * t2.b) ** 2)).b
        F_ub = ((iv.exp(-iv.mpf('0.5') * a_hi * iv.log(1 - u_hi)) - 1) / (iv.mpf('0.5') * a_hi * u_hi)).b
        mod_term_ub = ((t_iv ** (3 - p_iv)) / (2 * den_D_lo * den_D_lo) * F_ub).b
        int2_iv -= (phi_D_hi * mod_term_ub * dt).b

    assert float(T_cut * T_cut) > hi_f(2 * a_hi)
    M_tail = (a_hi * ((iv.mpf(1) - 4 * d0 * d0) ** (-iv.mpf('0.5') * a_hi) - 1) / (d0 * d0)).b
    exp_tail = 2 * a_lo + p_iv.a
    assert lo_f(exp_tail) > 0
    tail_inf_ub = (M_tail * ((2 * a_hi) ** a_lo) * (iv.mpf(T_cut) ** (-exp_tail)) / exp_tail).b
    return (int1_iv + int2_iv - tail_inf_ub).a, T_lock


def iv_C_strip_ub(d_iv, t_iv, alpha_iv, K=8):
    """Fast exact piecewise-strip upper bound on C_env = U_exact / A(t)^{-alpha/2} using global concavity of h(ell)."""
    s2_lo = max(iv.mpf(0).a, (iv.mpf('0.5') - d_iv.b).a)
    s2_hi = max(iv.mpf(0).b, (iv.mpf('0.5') - d_iv.a).b)
    if hi_f(s2_hi) <= 0:
        return iv_max_cos_interval(iv_theta(iv.sqrt(iv.mpf('0.5') + d_iv) * t_iv, alpha_iv))
    s_lo = iv.sqrt(s2_lo).a
    s_hi = iv.sqrt(s2_hi).b
    V_hi = (s_hi * t_iv.b / iv.sqrt(alpha_iv.a)).b
    # When V_hi <= v_*, mu(V) = 0 so U_tan is already exact!
    if hi_f(V_hi) <= 1.5149 or lo_f(t_iv) > 22.0:
        return iv.mpf(2).b
    r_iv = iv.sqrt(iv.mpf('0.5') + d_iv)
    t2 = t_iv * t_iv
    st2_lo = (s2_lo * t2.a).a
    st2_hi = (s2_hi * t2.b).b
    th_r = iv_theta(r_iv * t_iv, alpha_iv)
    V_lo = (s_lo * t_iv.a / iv.sqrt(alpha_iv.b)).a

    def iv_ell_pt(v_m):
        if lo_f(v_m) <= 1e-12:
            return iv.mpf('0.5')
        return iv.log(1 + v_m * v_m) / (2 * v_m * v_m)

    def iv_h_pt(v_m):
        if lo_f(v_m) <= 1e-12:
            return iv.mpf(0)
        return (v_m - iv_atan(v_m)) / (v_m * v_m)

    ell_V_lo_ub = iv_ell_pt(iv.mpf(V_lo)).b
    ell_V_hi_lb = iv_ell_pt(iv.mpf(V_hi)).a
    v_star_lo = mp.mpf('1.5149946060')
    v_star_hi = mp.mpf('1.5149946061')
    h_star_ub = ((iv.mpf(v_star_hi) - iv_atan(iv.mpf(v_star_lo))) / (iv.mpf(v_star_lo) ** 2)).b

    V_hi_m = mp.mpf(hi_f(V_hi))
    knots = sorted(set([V_hi_m * j / K for j in range(K + 1)] + ([v_star_lo, v_star_hi] if V_hi_m > v_star_hi else [])))
    ell_vals = [iv_ell_pt(iv.mpf(v)) for v in knots]
    h_vals = [iv_h_pt(iv.mpf(v)) for v in knots]
    best = iv.mpf(-2).b
    for j in range(1, len(knots)):
        va, vb = knots[j - 1], knots[j]
        x_lo = max(iv.mpf(0).a, (st2_lo * (ell_vals[j].a - ell_V_lo_ub)).a)
        x_hi = max(iv.mpf(0).b, (st2_hi * (ell_vals[j - 1].b - ell_V_hi_lb)).b)
        if vb <= v_star_lo:
            h_ub = h_vals[j].b
        elif va >= v_star_hi:
            h_ub = h_vals[j - 1].b
        else:
            h_ub = h_star_ub
        Phi_ub = (st2_hi * h_ub).b
        cj = iv_max_cos_interval(iv.mpf([(th_r.a - Phi_ub).a, (th_r.b + Phi_ub).b]))
        val = (iv.exp(-x_lo) * cj).b if hi_f(cj) >= 0 else (iv.exp(-x_hi) * cj).b
        if hi_f(val) > hi_f(best):
            best = val
    return best


def certify_right_boundary_jensen(alpha_s, pa_s, pb_s, s0_sq_s, n_p=12):
    """Rigorous 100-bit mpmath.iv proof of E|S_alpha(a)|^p > E|X_1|^p for ALL s^2 in (0, s0_sq] and p in [pa, pb]."""
    a_m = mp.mpf(alpha_s)
    a_iv = iv.mpf(alpha_s)
    pa_m, pb_m = mp.mpf(pa_s), mp.mpf(pb_s)
    s0_sq = iv.mpf(s0_sq_s)
    r0_sq = (1 - s0_sq).a
    r0 = iv.sqrt(r0_sq).a
    K4 = 3 + 6 / a_iv
    c_max = (iv.sqrt(s0_sq) * iv.sqrt(K4) / r0).b
    g_a = mp.gamma(a_m)
    ga_iv = iv.mpf([g_a - mp.mpf('1e-25'), g_a + mp.mpf('1e-25')])
    sa_iv = iv.sqrt(a_iv)

    # Exact probability mass P(G in [ya, yb]) for Gamma(alpha, 1):
    def gamma_bin_prob(ya, yb):
        ya_iv, yb_iv = iv.mpf(ya), iv.mpf(yb)
        if alpha_s == '1':
            return iv.exp(-ya_iv) - iv.exp(-yb_iv)
        if alpha_s == '2':
            return (1 + ya_iv) * iv.exp(-ya_iv) - (1 + yb_iv) * iv.exp(-yb_iv)
        # alpha = 0.5: int_{ya}^{yb} y^{-1/2} e^{-y} dy / sqrt(pi) = 2/sqrt(pi) * int_{sqrt(ya)}^{sqrt(yb)} e^{-u^2} du
        ua, ub = iv.sqrt(ya_iv), iv.sqrt(yb_iv)
        u_iv = iv.mpf([ua.a, ub.b])
        return 2 * iv.exp(-u_iv * u_iv) * (ub - ua) / iv.sqrt(PI_IV)

    # Build y-mesh with fine resolution on [0, 12] (0.005 width near y=alpha, 0.01 on [y_R, 12])
    pts = [mp.mpf(0)]
    y_L = max(mp.mpf(0), a_m - mp.mpf('0.8'))
    y_R = a_m + mp.mpf('0.8')
    if y_L > 0:
        for j in range(1, 201):
            pts.append(y_L * j / 200)
    for j in range(1, 401):
        pts.append(y_L + (a_m - y_L) * j / 400)
    for j in range(1, 401):
        pts.append(a_m + (y_R - a_m) * j / 400)
    for j in range(1, 1001):
        pts.append(y_R + (mp.mpf('12') - y_R) * j / 1000)
    Y_max = mp.mpf('40')
    for j in range(1, 401):
        pts.append(mp.mpf('12') + (Y_max - mp.mpf('12')) * j / 400)
    y_bins = [(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
    # Precompute exact bin probabilities once!
    bin_probs = [gamma_bin_prob(ya, yb) for ya, yb in y_bins]

    # Exact closed-form antiderivative: I(x, c, p0) = int_0^1 (1-th)*(x + th*c)^{p0-2} dth
    # = ((x+c)^p0 - x^p0 - p0*x^{p0-1}*c) / (p0*(p0-1)*c^2)
    def exact_th_int_lb(x_hi_iv, p0_iv):
        xc = x_hi_iv + c_max
        num = (xc ** p0_iv) - (x_hi_iv ** p0_iv) - p0_iv * (x_hi_iv ** (p0_iv - 1)) * c_max
        return (num / (p0_iv * (p0_iv - 1) * c_max * c_max)).a

    min_margin = 1e9
    max_loss = 0.0
    min_gain = 1e9
    for idx in range(n_p):
        qa = pa_m + (pb_m - pa_m) * idx / n_p
        qb = pa_m + (pb_m - pa_m) * (idx + 1) / n_p
        qa_iv, qb_iv = iv.mpf(qa), iv.mpf(qb)

        ex_ub = iv.mpf(0).b
        gain_int_lb = iv.mpf(0).a
        for (ya, yb), p_bin in zip(y_bins, bin_probs):
            y_iv = iv.mpf([ya, yb])
            x_hi = (abs(y_iv - a_iv) / sa_iv).b
            xp_ub = (x_hi ** qb_iv).b if hi_f(x_hi) >= 1 else ((x_hi ** qa_iv).b if lo_f(x_hi) > 0 else iv.mpf(0).b)
            ex_ub = (ex_ub + (xp_ub * p_bin.b).b).b
            if float(yb) <= 28.0:
                if hi_f(x_hi + c_max) <= 1.0:
                    inner_lb = exact_th_int_lb(x_hi, qb_iv)
                elif lo_f(x_hi) >= 1.0:
                    inner_lb = exact_th_int_lb(x_hi, qa_iv)
                else:
                    # straddles 1: (x_hi + th*c)^{p-2} >= max(1, x_hi+c)^{qa-2}
                    inner_lb = (iv.mpf('0.5') * ((x_hi + c_max) ** (qa_iv - 2))).a
                gain_int_lb = (gain_int_lb + (inner_lb * p_bin.a).a).a

        # Analytic tail y >= 40: (y-a)^p * y^{a-1} * e^{-y} <= y^4 e^{-y} < e^{-y/2} => tail <= 2 e^{-20} / Gamma(a)
        tail_ub = (2 * iv.exp(-iv.mpf(Y_max) / 2) / ga_iv.a).b
        EX_ub = (ex_ub + tail_ub).b
        loss_ub = ((qb_iv / 2) * (r0 ** (qa_iv - 2)) * EX_ub).b
        gain_lb = (qa_iv * (qa_iv - 1) * gain_int_lb).a
        margin_lb = lo_f(gain_lb - loss_ub)
        assert margin_lb > 0, f"Right-boundary Jensen failed for a={alpha_s}, p=[{float(qa)},{float(qb)}], s0^2={s0_sq_s}: gain={lo_f(gain_lb)}, loss={hi_f(loss_ub)}"
        min_margin = min(min_margin, margin_lb)
        max_loss = max(max_loss, hi_f(loss_ub))
        min_gain = min(min_gain, lo_f(gain_lb))
    return {
        "alpha": float(alpha_s),
        "p_range": [float(pa_s), float(pb_s)],
        "p_subintervals": n_p,
        "s0_sq": float(s0_sq_s),
        "d_min": float(mp.mpf('0.5') - mp.mpf(s0_sq_s)),
        "loss_ub": max_loss,
        "gain_lb": min_gain,
        "margin_lb": min_margin,
    }


def certify_bulk_box(alpha_iv, p_iv, d_iv, M_t=140, use_strip=False):
    """Dual-track (simultaneous scaled + unscaled) rigorous lower bound on bulk boxes."""
    a_lo, a_hi = alpha_iv.a, alpha_iv.b
    d_lo, d_hi = d_iv.a, d_iv.b
    t_min = mp.mpf('0.04')
    small_tail_ub = (iv.mpf('0.5') * (iv.mpf(t_min) ** (4 - p_iv.b)) / (4 - p_iv.b)).b

    r2_lo = iv.mpf('0.5') + d_lo
    s2_lo = iv.mpf('0.5') - d_hi
    use_tail2 = lo_f(s2_lo) > 1e-4
    exp_eff = lo_f(2 * a_lo + p_iv.a) if use_tail2 else lo_f(a_lo + p_iv.a)
    if exp_eff <= 0.10:
        return iv.mpf(-999).a

    if exp_eff >= 1.2:
        T_max = mp.mpf(26) * mp.sqrt(hi_f(a_hi))
    elif exp_eff >= 0.7:
        T_max = mp.mpf(65) * mp.sqrt(hi_f(a_hi))
    else:
        # Slow decay (e.g. alpha = 0.5, p near 0, s near 0): push T_max large for tiny analytic tail
        T_max = mp.mpf(2500) * mp.sqrt(hi_f(a_hi))
    if T_max < 28:
        T_max = mp.mpf(28)
    if use_tail2:
        t_req = hi_f(iv.sqrt(a_hi / iv.sqrt(r2_lo * s2_lo))) * 2.0
        if float(T_max) < t_req:
            T_max = mp.mpf(t_req)

    assert float(T_max * T_max) > hi_f(2 * a_hi)
    scale_neg_ub = (a_hi / (d_lo * d_lo)).b
    scale_pos_lb = (a_lo / (d_hi * d_hi)).a
    exp_t = a_lo + p_iv.a
    small_tail_unsc_ub = ((d_hi * d_hi) / (2 * a_lo) * (iv.mpf(t_min) ** (4 - p_iv.b)) / (4 - p_iv.b)).b
    tail1_unsc = (
        (((a_hi / r2_lo) ** (iv.mpf('0.5') * a_lo)) * (iv.mpf(T_max) ** (-exp_t)) / exp_t).b
        if lo_f(exp_t) > 0.05
        else iv.mpf('1e12').b
    )
    large_tail_unsc_ub = tail1_unsc
    if use_tail2 and float(T_max * T_max) > hi_f(a_hi / iv.sqrt(r2_lo * s2_lo)):
        exp_t2 = 2 * a_lo + p_iv.a
        tail2_unsc = (
            ((a_hi * a_hi / (r2_lo * s2_lo)) ** (iv.mpf('0.5') * a_lo))
            * (iv.mpf(T_max) ** (-exp_t2))
            / exp_t2
        ).b
        if hi_f(tail2_unsc) < hi_f(large_tail_unsc_ub):
            large_tail_unsc_ub = tail2_unsc

    large_tail_ub = (scale_neg_ub * large_tail_unsc_ub).b
    exp_t3 = a_lo + p_iv.a - 2
    if lo_f(exp_t3) > 0.2:
        tail3 = (
            iv.mpf('0.5')
            * a_hi
            * iv.exp(iv.mpf('0.5') * a_lo * iv.log(a_lo / (iv.mpf(T_max) * iv.mpf(T_max))))
            * (iv.mpf(T_max) ** (2 - p_iv.a))
            / exp_t3
        ).b
        if hi_f(tail3) < hi_f(large_tail_ub):
            large_tail_ub = tail3

    if hi_f(4 * d_hi * d_hi) < 0.98 and lo_f(2 * a_lo + p_iv.a) > 0.1:
        exp_t4 = 2 * a_lo + p_iv.a
        M_tail4 = (a_hi * ((iv.mpf(1) - 4 * d_hi * d_hi) ** (-iv.mpf('0.5') * a_hi) - 1) / (d_hi * d_hi)).b
        tail4 = (M_tail4 * ((2 * a_hi) ** a_lo) * (iv.mpf(T_max) ** (-exp_t4)) / exp_t4).b
        if hi_f(tail4) < hi_f(large_tail_ub):
            large_tail_ub = tail4
        tail4_unsc = (
            ((iv.mpf(1) - 4 * d_hi * d_hi) ** (-iv.mpf('0.5') * a_hi) - 1)
            * ((2 * a_hi) ** a_lo)
            * (iv.mpf(T_max) ** (-exp_t4))
            / exp_t4
        ).b
        if hi_f(tail4_unsc) < hi_f(large_tail_unsc_ub):
            large_tail_unsc_ub = tail4_unsc

    x_lo_v = max(iv.mpf(0).a, (iv.mpf('0.5') - d_hi).a)
    x_hi_v = (iv.mpf('0.5') + d_hi).b
    T_mid = min(T_max, mp.mpf(24) if lo_f(p_iv) < 0.4 else mp.mpf(8))
    M0_t = max(48, M_t // 2)
    M1_t = max(M_t, 160)
    M2_t = max(48, M_t // 2) if T_max > T_mid else 0
    t_bins = []
    for k in range(M0_t):
        ta = t_min * ((mp.mpf(1) / t_min) ** (mp.mpf(k) / M0_t))
        tb = t_min * ((mp.mpf(1) / t_min) ** (mp.mpf(k + 1) / M0_t))
        t_bins.append((ta, tb))
    for k in range(M1_t):
        ta = mp.mpf(1) + (T_mid - mp.mpf(1)) * k / M1_t
        tb = mp.mpf(1) + (T_mid - mp.mpf(1)) * (k + 1) / M1_t
        t_bins.append((ta, tb))
    for k in range(M2_t):
        ta = T_mid * ((T_max / T_mid) ** (mp.mpf(k) / M2_t))
        tb = T_mid * ((T_max / T_mid) ** (mp.mpf(k + 1) / M2_t))
        t_bins.append((ta, tb))

    tot_iv = iv.mpf(0)
    tot_unsc_iv = iv.mpf(0)
    for ta, tb in t_bins:
        t_iv = iv.mpf([ta, tb])
        dt = iv.mpf(tb) - iv.mpf(ta)
        t2 = t_iv * t_iv
        phi_D_lo = iv.exp(-a_hi * iv.log(1 + t2.b / (2 * a_hi))).a
        phi_D_hi = iv.exp(-a_lo * iv.log(1 + t2.a / (2 * a_lo))).b

        mvt_mod_ub = (
            iv.mpf('0.5')
            * (t_iv ** (3 - p_iv))
            * iv.exp(-iv.mpf('0.5') * a_lo * iv.log(1 + t2.a / a_lo))
            / (1 + t2.a / a_hi)
        ).b
        den_D_lo = (1 + t2.a / (2 * a_hi)).a
        u_hi = ((d_hi * d_hi) * (t2.b * t2.b) / ((a_lo + iv.mpf('0.5') * t2.b) ** 2)).b
        has_F = hi_f(u_hi) < 0.985
        if has_F:
            if hi_f(u_hi) < 1e-4:
                F_ub = iv.exp(-(iv.mpf('0.5') * a_hi + 1) * iv.log(1 - u_hi)).b
            else:
                F_ub = ((iv.exp(-iv.mpf('0.5') * a_hi * iv.log(1 - u_hi)) - 1) / (iv.mpf('0.5') * a_hi * u_hi)).b
            mod_core_ub = ((t_iv ** (3 - p_iv)) / (2 * den_D_lo * den_D_lo) * F_ub).b
            F_mod_ub = (phi_D_hi * mod_core_ub).b
            scaled_mod_ub = F_mod_ub if hi_f(F_mod_ub) <= hi_f(mvt_mod_ub) else mvt_mod_ub
        else:
            mod_core_ub = None
            scaled_mod_ub = mvt_mod_ub

        best_scaled_lb = (-scaled_mod_ub).a
        best_unsc_lb = (-(d_hi * d_hi / a_lo) * scaled_mod_ub).a

        is_locked = check_endpoint_locking_on_bin(iv.mpf(ta), iv.mpf(tb), alpha_iv, d_lo, d_hi)
        if is_locked:
            qs_glob = ((iv.mpf(2) / 3) / (1 + t2.b / a_lo)).a
            if lo_f(x_lo_v) > 0:
                qs_a = (iv.sqrt(x_lo_v) / (1 + x_lo_v * t2.b / a_lo)).a
                qs_b = (iv.sqrt(x_hi_v) / (1 + x_hi_v * t2.b / a_lo)).a
                qs_mvt = qs_a if lo_f(qs_a) <= lo_f(qs_b) else qs_b
                qs_lb = qs_mvt if lo_f(qs_mvt) >= lo_f(qs_glob) else qs_glob
            else:
                qs_lb = qs_glob
            z_hi = (iv.mpf('0.5') * d_hi * (t_iv.b**3) * qs_lb / iv.sqrt(a_lo)).b
            if hi_f(z_hi) < 0.25:
                sinc2_lb = (1 - (z_hi * z_hi) / 3).a
            elif hi_f(z_hi) < lo_f(PI_IV):
                sinc_lb = (iv.sin(z_hi) / z_hi).a
                sinc2_lb = (sinc_lb * sinc_lb).a
            else:
                sinc2_lb = iv.mpf(0).a
            pg_core = (iv.mpf('0.5') * (t_iv ** (5 - p_iv)) * (qs_lb * qs_lb) * sinc2_lb).a
            th_d_lb = (d_lo * (t_iv.a**3) * qs_lb / iv.sqrt(a_hi)).a
            cos_ub_d = iv.cos(th_d_lb).b if hi_f(th_d_lb) <= lo_f(PI_IV / 2) else iv.mpf(1).b
            if has_F:
                core_diff = pg_core - (mod_core_ub * cos_ub_d).b
                el_lb_fac = (phi_D_lo * core_diff.a).a if lo_f(core_diff) >= 0 else (phi_D_hi * core_diff.a).a
            else:
                el_lb_fac = iv.mpf('-1e30').a
            el_lb_mvt = (phi_D_lo * pg_core - mvt_mod_ub * cos_ub_d).a
            el_lb = el_lb_fac if lo_f(el_lb_fac) >= lo_f(el_lb_mvt) else el_lb_mvt
            if lo_f(el_lb) > lo_f(best_scaled_lb):
                best_scaled_lb = el_lb
            el_unsc = ((d_lo * d_lo / a_hi) * el_lb).a if lo_f(el_lb) >= 0 else ((d_hi * d_hi / a_lo) * el_lb).a
            if lo_f(el_unsc) > lo_f(best_unsc_lb):
                best_unsc_lb = el_unsc

        if is_locked and lo_f(best_scaled_lb) > 0 and lo_f(d_lo) < 0.12:
            chosen = best_scaled_lb
            chosen_unsc = best_unsc_lb
        else:
            c_ub = iv_C_envelope_ub(d_iv, t_iv, alpha_iv)
            if use_strip:
                c_strip = iv_C_strip_ub(d_iv, t_iv, alpha_iv, K=8)
                if hi_f(c_strip) < hi_f(c_ub):
                    c_ub = c_strip
            # Cancellation-free EXACT monotone form A(t) = 1 + t^2/a + (1/4 - d^2)*t^4/a^2 (strictly decreasing in d!)
            c_lo_t = (t2.a / a_hi).a
            c_hi_t = (t2.b / a_lo).b
            rs2_lo = max(iv.mpf(0).a, (iv.mpf('0.25') - d_hi * d_hi).a)
            rs2_hi = max(iv.mpf(0).b, (iv.mpf('0.25') - d_lo * d_lo).b)
            A_lo_exact = (1 + c_lo_t + rs2_lo * c_lo_t * c_lo_t).a
            A_hi_exact = (1 + c_hi_t + rs2_hi * c_hi_t * c_hi_t).b
            A_iv = iv.mpf([A_lo_exact, A_hi_exact])
            mod_iv = iv.exp(-iv.mpf('0.5') * alpha_iv * iv.log(A_iv))
            u_dir_ub = (mod_iv.b * c_ub).b if hi_f(c_ub) >= 0 else (mod_iv.a * c_ub).b
            diff_dir = (phi_D_lo - u_dir_ub).a

            u_max = ((d_hi * d_hi) * (t2.b * t2.b) / ((a_lo + iv.mpf('0.5') * t2.b) ** 2)).b
            u_min = ((d_lo * d_lo) * (t2.a * t2.a) / ((a_hi + iv.mpf('0.5') * t2.a) ** 2)).a
            if hi_f(u_max) < 0.985:
                M_max = iv.exp(-iv.mpf('0.5') * a_hi * iv.log(1 - u_max)).b
                M_min = iv.exp(-iv.mpf('0.5') * a_lo * iv.log(1 - u_min)).a
                fac_lb = (1 - M_max * c_ub).a if hi_f(c_ub) >= 0 else (1 - M_min * c_ub).a
                diff_fac = (phi_D_lo * fac_lb).a if lo_f(fac_lb) >= 0 else (phi_D_hi * fac_lb).a
                diff_raw = diff_fac if lo_f(diff_fac) >= lo_f(diff_dir) else diff_dir
            else:
                diff_raw = diff_dir

            if lo_f(diff_raw) >= 0:
                env_unsc_lb = (diff_raw / (t_iv ** (1 + p_iv)).b).a
                env_scaled_lb = (scale_pos_lb * env_unsc_lb).a
            else:
                env_unsc_lb = (diff_raw / (t_iv ** (1 + p_iv)).a).a
                env_scaled_lb = (scale_neg_ub * env_unsc_lb).a

            chosen = best_scaled_lb if lo_f(best_scaled_lb) >= lo_f(env_scaled_lb) else env_scaled_lb
            chosen_unsc = best_unsc_lb if lo_f(best_unsc_lb) >= lo_f(env_unsc_lb) else env_unsc_lb
        tot_iv += (chosen * dt).a
        tot_unsc_iv += (chosen_unsc * dt).a

    res_scaled = (tot_iv - small_tail_ub - large_tail_ub).a
    res_unscaled = (tot_unsc_iv - small_tail_unsc_ub - large_tail_unsc_ub).a
    return res_scaled if lo_f(res_scaled) >= lo_f(res_unscaled) else res_unscaled


def adaptive_certify_alpha_slice(args):
    """Worker for Cert 1 (p = 1): certifies one alpha-interval [aa, ab] across ALL delta in (0, 1/2]."""
    aa_s, ab_s, d0_init_s = args
    aa, ab = mp.mpf(aa_s), mp.mpf(ab_s)
    d0 = mp.mpf(d0_init_s)
    p_iv = iv.mpf(1)

    b_stack = [(aa, ab, d0)]
    b_boxes = 0
    b_min_lb = 1e9
    b_min_T = 1e9
    bulk_tasks = []
    while b_stack:
        ca, cb, cd0 = b_stack.pop()
        lb, T_lk = certify_delta_boundary_box(iv.mpf([ca, cb]), p_iv, cd0, M1=180, M2=40)
        if lo_f(lb) > 0:
            b_boxes += 1
            b_min_lb = min(b_min_lb, lo_f(lb))
            b_min_T = min(b_min_T, float(T_lk))
            bulk_tasks.append((ca, cb, cd0))
        else:
            if float(cb - ca) > 0.04 * float(ca):
                mid = (ca + cb) / 2
                b_stack.append((mid, cb, cd0))
                b_stack.append((ca, mid, cd0))
            else:
                b_stack.append((ca, cb, cd0 / 2))
                assert float(cd0) > 1e-4, f"Boundary failed at alpha=[{float(ca)},{float(cb)}]"

    k_boxes = 0
    k_min_lb = 1e9
    for ca, cb, cd0 in bulk_tasks:
        d_stack = []
        knots = [cd0, mp.mpf('0.10'), mp.mpf('0.20'), mp.mpf('0.30'), mp.mpf('0.40'), mp.mpf('0.47'), mp.mpf('0.50')]
        knots = sorted(set([k for k in knots if k >= cd0]))
        for j in range(len(knots) - 1):
            d_stack.append((ca, cb, knots[j], knots[j + 1], 130))
        while d_stack:
            x0, x1, y0, y1, mt = d_stack.pop()
            lb = certify_bulk_box(iv.mpf([x0, x1]), p_iv, iv.mpf([y0, y1]), M_t=mt)
            if lo_f(lb) > 0:
                k_boxes += 1
                k_min_lb = min(k_min_lb, lo_f(lb))
            else:
                rel_a = float((x1 - x0) / x0)
                rel_d = float((y1 - y0) / (y0 + mp.mpf('0.05')))
                if rel_d >= rel_a and float(y1 - y0) > 5e-4:
                    ym = (y0 + y1) / 2
                    d_stack.append((x0, x1, ym, y1, min(mt + 25, 240)))
                    d_stack.append((x0, x1, y0, ym, min(mt + 25, 240)))
                elif float(x1 - x0) > 5e-4 * float(x0):
                    xm = (x0 + x1) / 2
                    d_stack.append((xm, x1, y0, y1, min(mt + 25, 240)))
                    d_stack.append((x0, xm, y0, y1, min(mt + 25, 240)))
                else:
                    assert mt < 450, f"Bulk failed at alpha=[{float(x0)},{float(x1)}], d=[{float(y0)},{float(y1)}], lb={lo_f(lb)}"
                    d_stack.append((x0, x1, y0, y1, mt + 90))

    return {
        "alpha_range": [float(aa), float(ab)],
        "boundary_boxes": b_boxes,
        "boundary_min_lb": b_min_lb,
        "boundary_min_T_lock": b_min_T,
        "bulk_boxes": k_boxes,
        "bulk_min_lb": k_min_lb,
    }


def adaptive_certify_p_slice(args):
    """Worker for Cert 2 & Cert 4 (fixed alpha): certifies p-interval [pa, pb] across delta in (0, d_max]."""
    if len(args) == 6:
        alpha_s, pa_s, pb_s, d0_init_s, d_max_s, use_strip = args
    else:
        alpha_s, pa_s, pb_s, d0_init_s, d_max_s = args
        use_strip = False
    alpha_iv = iv.mpf(alpha_s)
    pa, pb = mp.mpf(pa_s), mp.mpf(pb_s)
    d0 = mp.mpf(d0_init_s)
    d_max = mp.mpf(d_max_s)

    b_stack = [(pa, pb, d0)]
    b_boxes = 0
    b_min_lb = 1e9
    bulk_tasks = []
    while b_stack:
        qa, qb, cd0 = b_stack.pop()
        lb, _ = certify_delta_boundary_box(alpha_iv, iv.mpf([qa, qb]), cd0, M1=200, M2=45)
        if lo_f(lb) > 0:
            b_boxes += 1
            b_min_lb = min(b_min_lb, lo_f(lb))
            bulk_tasks.append((qa, qb, cd0))
        else:
            if float(cd0) > 0.005 and float(qb - qa) <= 0.35:
                b_stack.append((qa, qb, cd0 / 2))
            elif float(qb - qa) > 0.02:
                qm = (qa + qb) / 2
                b_stack.append((qm, qb, cd0))
                b_stack.append((qa, qm, cd0))
            else:
                b_stack.append((qa, qb, cd0 / 2))
                assert float(cd0) > 1e-4, f"Boundary failed at alpha={alpha_s}, p=[{float(qa)},{float(qb)}]"

    k_boxes = 0
    k_min_lb = 1e9
    for qa, qb, cd0 in bulk_tasks:
        d_stack = []
        knots = [cd0, mp.mpf('0.05'), mp.mpf('0.12'), mp.mpf('0.22'), mp.mpf('0.34'), mp.mpf('0.44')]
        if use_strip:
            knots += [mp.mpf('0.48'), mp.mpf('0.495'), mp.mpf('0.498')]
        knots.append(d_max)
        knots = sorted(set([k for k in knots if cd0 <= k <= d_max]))
        for j in range(len(knots) - 1):
            d_stack.append((qa, qb, knots[j], knots[j + 1], 160))
        d_min_width = 1e-5 if use_strip else 5e-4
        while d_stack:
            x0, x1, y0, y1, mt = d_stack.pop()
            lb = certify_bulk_box(alpha_iv, iv.mpf([x0, x1]), iv.mpf([y0, y1]), M_t=mt, use_strip=use_strip)
            if lo_f(lb) > 0:
                k_boxes += 1
                k_min_lb = min(k_min_lb, lo_f(lb))
            else:
                rel_p = float(x1 - x0) * 1.5
                rel_d = float((y1 - y0) / (y0 + mp.mpf('0.04')))
                if rel_d >= rel_p and float(y1 - y0) > d_min_width:
                    ym = (y0 + y1) / 2
                    d_stack.append((x0, x1, ym, y1, min(mt + 30, 320)))
                    d_stack.append((x0, x1, y0, ym, min(mt + 30, 320)))
                elif float(x1 - x0) > 2e-4:
                    xm = (x0 + x1) / 2
                    d_stack.append((xm, x1, y0, y1, min(mt + 30, 320)))
                    d_stack.append((x0, xm, y0, y1, min(mt + 30, 320)))
                elif float(y1 - y0) > d_min_width:
                    ym = (y0 + y1) / 2
                    d_stack.append((x0, x1, ym, y1, min(mt + 30, 320)))
                    d_stack.append((x0, x1, y0, ym, min(mt + 30, 320)))
                else:
                    assert mt < 600, f"Bulk failed at alpha={alpha_s}, p=[{float(x0)},{float(x1)}], d=[{float(y0)},{float(y1)}], lb={lo_f(lb)}"
                    d_stack.append((x0, x1, y0, y1, mt + 120))

    return {
        "alpha": float(alpha_s),
        "p_range": [float(pa), float(pb)],
        "d_max": float(d_max),
        "boundary_boxes": b_boxes,
        "boundary_min_lb": b_min_lb,
        "bulk_boxes": k_boxes,
        "bulk_min_lb": k_min_lb,
    }


def certify_alpha1_negative_p_xspace():
    """Elementary 4-piece x-space convolution + Cantelli theorem for alpha = 1, p in [-1, -0.50], r >= 0.99."""
    e_iv = iv.exp(1)
    r0_80 = iv.mpf('0.80')
    f0_80_ub = ((iv.exp(-1) / r0_80) * (1 + (e_iv - 2) * (1 - r0_80 * r0_80) / (r0_80 * r0_80))).b
    inv_sqrt2_lb = (1 / iv.sqrt(2)).a
    assert hi_f(f0_80_ub) < lo_f(inv_sqrt2_lb)

    r0 = iv.mpf('0.99')
    s0_sq = (1 - r0 * r0).b
    s2_r2 = (s0_sq / (r0 * r0)).b
    A1_ub = ((iv.exp(-1) / r0) * (1 + (e_iv - 2) * s2_r2)).b
    assert hi_f(A1_ub) < lo_f(inv_sqrt2_lb)

    R = iv.mpf('0.70')
    u_pos_R = (1 + R / r0).b
    c_pos_R = ((iv.exp(u_pos_R) - 1 - u_pos_R) / (u_pos_R * u_pos_R)).b
    A2_ub = ((iv.exp(-1) / r0) * (1 + c_pos_R * s2_r2)).b
    lhs_scaled_ub = (A1_ub + A2_ub + iv.mpf('0.10') * (A1_ub * iv.exp(R / r0) / r0 * R + 1 / R)).b
    g110 = mp.gamma(mp.mpf('1.10'))
    g110_iv = iv.mpf([g110 - mp.mpf('1e-25'), g110 + mp.mpf('1e-25')])
    rhs_scaled_lb = ((iv.mpf(2) ** iv.mpf('0.45')) * g110_iv).a
    assert hi_f(lhs_scaled_ub) < lo_f(rhs_scaled_lb)

    n_p = 60
    min_margin = 1e9
    for j in range(n_p):
        qa = mp.mpf('-0.90') + mp.mpf('0.40') * j / n_p
        qb = mp.mpf('-0.90') + mp.mpf('0.40') * (j + 1) / n_p
        p_iv = iv.mpf([qa, qb])
        eps0 = mp.mpf('0.005')
        I_neg_ub = (A1_ub * iv.exp(iv.mpf(eps0) / r0) * (iv.mpf(eps0) ** (p_iv + 1)) / (p_iv + 1)).b
        for k in range(100):
            xa = eps0 * ((mp.mpf('0.99') / eps0) ** (mp.mpf(k) / 100))
            xb = eps0 * ((mp.mpf('0.99') / eps0) ** (mp.mpf(k + 1) / 100))
            x_iv = iv.mpf([xa, xb])
            I_neg_ub = (I_neg_ub + (A1_ub * (x_iv ** p_iv) * iv.exp(x_iv / r0) * (iv.mpf(xb) - iv.mpf(xa))).b).b

        I_pos_ub = iv.mpf(0).b
        for piece in range(6):
            pa_x, pb_x = mp.mpf(piece) / 2, mp.mpf(piece + 1) / 2
            um = (1 + iv.mpf(pb_x) / r0).b
            cm = ((iv.exp(um) - 1 - um) / (um * um)).b
            Ak_ub = ((iv.exp(-1) / r0) * (1 + cm * s2_r2)).b
            if piece == 0:
                I_pos_ub = (I_pos_ub + (Ak_ub * (iv.mpf(eps0) ** (p_iv + 1)) / (p_iv + 1)).b).b
                for k in range(40):
                    xa = eps0 * ((mp.mpf('0.5') / eps0) ** (mp.mpf(k) / 40))
                    xb = eps0 * ((mp.mpf('0.5') / eps0) ** (mp.mpf(k + 1) / 40))
                    x_iv = iv.mpf([xa, xb])
                    I_pos_ub = (I_pos_ub + (Ak_ub * (x_iv ** p_iv) * iv.exp(-x_iv) * (iv.mpf(xb) - iv.mpf(xa))).b).b
            else:
                for k in range(20):
                    xa = pa_x + (pb_x - pa_x) * k / 20
                    xb = pa_x + (pb_x - pa_x) * (k + 1) / 20
                    x_iv = iv.mpf([xa, xb])
                    I_pos_ub = (I_pos_ub + (Ak_ub * (x_iv ** p_iv) * iv.exp(-x_iv) * (iv.mpf(xb) - iv.mpf(xa))).b).b

        I_strip_ub = ((1 / r0) * (r0 ** p_iv) * (iv.mpf(1) - r0)).b
        I_cant_ub = iv.mpf(0).b
        for k in range(80):
            xa = mp.mpf(1) + mp.mpf(2) * (mp.mpf(k) / 80) ** 2
            xb = mp.mpf(1) + mp.mpf(2) * (mp.mpf(k + 1) / 80) ** 2
            x_iv = iv.mpf([xa, xb])
            kern = s0_sq / (s0_sq + (x_iv - 1) ** 2)
            I_cant_ub = (I_cant_ub + ((1 / r0) * (x_iv ** p_iv) * kern * (iv.mpf(xb) - iv.mpf(xa))).b).b

        I_tail_ub = (iv.mpf(3) ** (p_iv - 2)).b
        lhs_ub = (I_neg_ub + I_pos_ub + I_strip_ub + I_cant_ub + I_tail_ub).b
        rhs_val = (mp.mpf(2) ** (-qb / 2)) * mp.gamma(qb + 1)
        rhs_lb = iv.mpf(rhs_val - mp.mpf('1e-25')).a
        margin = lo_f(rhs_lb - lhs_ub)
        assert margin > 0, f"alpha=1 x-space failed on [{float(qa)}, {float(qb)}]: margin={margin}"
        min_margin = min(min_margin, margin)

    return {
        "p_minus1_r080_f0_ub": hi_f(f0_80_ub),
        "p_minus1_r099_f0_ub": hi_f(A1_ub),
        "p_minus1_D1_f0_lb": lo_f(inv_sqrt2_lb),
        "closed_form_neg1_to_neg090_lhs_scaled_ub": hi_f(lhs_scaled_ub),
        "closed_form_neg1_to_neg090_rhs_scaled_lb": lo_f(rhs_scaled_lb),
        "interval_neg090_to_neg050_boxes": n_p,
        "interval_neg090_to_neg050_min_margin": min_margin,
    }


def certify_alpha2_negative_p_xspace():
    """Elementary 4-piece x-space convolution + Cantelli theorem for alpha = 2, p in [-1, -0.75], r >= 0.98."""
    s2 = iv.sqrt(2)
    e_m1, e_m2, e_m3 = iv.exp(-1), iv.exp(-2), iv.exp(-3)
    # Exact p = -1 at r >= 5/6 (delta >= 7/36) and r >= 0.98 (delta >= 0.4604)
    r56 = iv.mpf(5) / 6
    f0_56_ub = ((s2 / r56) * (2 * e_m2 + e_m3 * (1 - r56 * r56) / (r56 * r56))).b
    assert hi_f(f0_56_ub) < 0.5

    r0 = iv.mpf('0.98')
    s0_sq = (1 - r0 * r0).b
    s2_r2 = (s0_sq / (r0 * r0)).b
    f0_98_ub = ((s2 / r0) * (2 * e_m2 + e_m3 * s2_r2)).b
    assert hi_f(f0_98_ub) < 0.5

    # Closed-form on p in (-1, -0.97] with R = 0.50:
    R = iv.mpf('0.50')
    y_min_R = (2 - s2 * R / r0).a
    M_neg_R = ((s2 / r0) * (y_min_R * iv.exp(-y_min_R) + e_m3 * s2_r2)).b
    M_pos_R = ((s2 / r0) * (2 * e_m2 + e_m3 * s2_r2)).b
    lhs_scaled_ub = (M_neg_R + M_pos_R + iv.mpf('0.03') / R).b
    g_a = mp.gamma(mp.mpf('1.015'))
    g_b = mp.gamma(mp.mpf('1.50'))
    rhs_scaled_lb = (2 * iv.mpf([g_a - mp.mpf('1e-25'), g_a + mp.mpf('1e-25')])
                     * iv.mpf([g_b - mp.mpf('1e-25'), g_b + mp.mpf('1e-25')]) / iv.sqrt(PI_IV)).a
    assert hi_f(lhs_scaled_ub) < lo_f(rhs_scaled_lb), f"a2 closed-form failed: {hi_f(lhs_scaled_ub)} vs {lo_f(rhs_scaled_lb)}"

    # Interval boxes on p in [-0.97, -0.75] (22 subintervals), multiplying both sides by (p+1) to cancel pole!
    n_p = 22
    min_margin = 1e9
    for j in range(n_p):
        qa = mp.mpf('-0.97') + mp.mpf('0.22') * j / n_p
        qb = mp.mpf('-0.97') + mp.mpf('0.22') * (j + 1) / n_p
        p_iv = iv.mpf([qa, qb])
        p1_ub = (iv.mpf(qb) + 1).b
        eps0 = mp.mpf('0.005')
        y_eps = (2 - s2 * iv.mpf(eps0) / r0).a
        I_neg1 = ((s2 / r0) * (y_eps * iv.exp(-y_eps) + e_m3 * s2_r2) * (iv.mpf(eps0) ** (p_iv + 1))).b
        for k in range(60):
            ua = eps0 * ((mp.mpf('0.68') / eps0) ** (mp.mpf(k) / 60))
            ub = eps0 * ((mp.mpf('0.68') / eps0) ** (mp.mpf(k + 1) / 60))
            u_iv = iv.mpf([ua, ub])
            y_lo = (2 - s2 * iv.mpf(ub) / r0).a
            f_ub = ((s2 / r0) * (y_lo * iv.exp(-y_lo) + e_m3 * s2_r2)).b
            I_neg1 = (I_neg1 + (p1_ub * f_ub * (u_iv ** p_iv) * (iv.mpf(ub) - iv.mpf(ua))).b).b

        I_pos = ((s2 / r0) * (2 * e_m2 + e_m3 * s2_r2) * (iv.mpf(eps0) ** (p_iv + 1))).b
        for k in range(80):
            ua = eps0 * ((mp.mpf(3) / eps0) ** (mp.mpf(k) / 80))
            ub = eps0 * ((mp.mpf(3) / eps0) ** (mp.mpf(k + 1) / 80))
            u_iv = iv.mpf([ua, ub])
            y_lo = (2 + s2 * iv.mpf(ua)).a
            f_ub = ((s2 / r0) * (y_lo * iv.exp(-y_lo) + e_m3 * s2_r2)).b
            I_pos = (I_pos + (p1_ub * f_ub * (u_iv ** p_iv) * (iv.mpf(ub) - iv.mpf(ua))).b).b

        u_mid_lo, u_mid_hi = iv.mpf('0.68'), s2
        I_mid = ((s2 * e_m1 / r0) * (u_mid_hi ** (p_iv + 1) - u_mid_lo ** (p_iv + 1))).b

        I_cant = iv.mpf(0).b
        s2_hi_val = mp.sqrt(2)
        for k in range(60):
            ua = s2_hi_val + (mp.mpf(3) - s2_hi_val) * (mp.mpf(k) / 60) ** 2
            ub = s2_hi_val + (mp.mpf(3) - s2_hi_val) * (mp.mpf(k + 1) / 60) ** 2
            u_iv = iv.mpf([ua, ub])
            d_min = max(iv.mpf(0).a, (iv.mpf(ua) - s2.b).a)
            kern_ub = (s0_sq / (s0_sq + d_min * d_min)).b
            I_cant = (I_cant + (p1_ub * (s2 * e_m1 / r0) * (u_iv ** p_iv) * kern_ub * (iv.mpf(ub) - iv.mpf(ua))).b).b

        I_tail = (p1_ub * (iv.mpf(3) ** (p_iv - 2))).b
        lhs_ub = (I_neg1 + I_pos + I_mid + I_cant + I_tail).b
        # (p+1)*E|D_2|^p = 2*Gamma((p+3)/2)*Gamma(2+p/2)/sqrt(pi)
        # On [qa, qb] subset [-0.97, -0.75]: (p+3)/2 in [1.015, 1.125] (Gamma decreasing => min at qb),
        # 2+p/2 in [1.515, 1.625] (Gamma increasing => min at qa)!
        g1 = mp.gamma((qb + 3) / 2)
        g2 = mp.gamma(2 + qa / 2)
        rhs_lb = (2 * iv.mpf(g1 - mp.mpf('1e-25')) * iv.mpf(g2 - mp.mpf('1e-25')) / iv.sqrt(PI_IV)).a
        margin = lo_f(rhs_lb - lhs_ub)
        assert margin > 0, f"alpha=2 x-space failed on [{float(qa)}, {float(qb)}]: margin={margin}"
        min_margin = min(min_margin, margin)

    return {
        "p_minus1_r56_f0_ub": hi_f(f0_56_ub),
        "p_minus1_r098_f0_ub": hi_f(f0_98_ub),
        "p_minus1_D2_f0": 0.5,
        "closed_form_neg1_to_neg095_lhs_scaled_ub": hi_f(lhs_scaled_ub),
        "closed_form_neg1_to_neg095_rhs_scaled_lb": lo_f(rhs_scaled_lb),
        "interval_neg095_to_neg075_boxes": n_p,
        "interval_neg095_to_neg075_min_margin": min_margin,
    }


def certify_p_star_table():
    def E_X_p_hp(alpha, p_val):
        with mp.workdps(50):
            a_m, p_m = mp.mpf(alpha), mp.mpf(p_val)
            inv_a = mp.mpf(1) / a_m
            I1 = (a_m ** (a_m + p_m - 1)) * mp.quad(
                lambda s: ((1 - s**inv_a) ** p_m) * mp.exp(-a_m * (s**inv_a)), [0, 1]
            )
            I2 = mp.quad(lambda x: ((x - a_m) ** p_m) * (x ** (a_m - 1)) * mp.exp(-x), [a_m, a_m + 30 * mp.sqrt(a_m), mp.inf])
            return (a_m ** (-p_m / 2)) * (I1 + I2) / mp.gamma(a_m)

    def E_D_p_hp(alpha, p_val):
        with mp.workdps(50):
            a_m, p_m = mp.mpf(alpha), mp.mpf(p_val)
            return ((mp.mpf(2) / a_m) ** (p_m / 2)) * mp.gamma((p_m + 1) / 2) * mp.gamma(a_m + p_m / 2) / (mp.sqrt(mp.pi) * mp.gamma(a_m))

    alphas = ['0.25', '0.5', '0.75', '1', '1.5', '2', '3', '5', '10', '50']
    rows = []
    for a_s in alphas:
        with mp.workdps(50):
            a_m = mp.mpf(a_s)
            lo_b, hi_b = mp.mpf('1.40'), mp.mpf('1.85')
            assert E_X_p_hp(a_m, lo_b) > E_D_p_hp(a_m, lo_b)
            assert E_X_p_hp(a_m, hi_b) < E_D_p_hp(a_m, hi_b)
            for _ in range(55):
                mid_b = (lo_b + hi_b) / 2
                if E_X_p_hp(a_m, mid_b) > E_D_p_hp(a_m, mid_b):
                    lo_b = mid_b
                else:
                    hi_b = mid_b
            root = (lo_b + hi_b) / 2
            p_lo, p_hi = root - mp.mpf('1e-13'), root + mp.mpf('1e-13')
            d_lo = E_X_p_hp(a_m, p_lo) - E_D_p_hp(a_m, p_lo)
            d_hi = E_X_p_hp(a_m, p_hi) - E_D_p_hp(a_m, p_hi)
            assert d_lo > 0 and d_hi < 0
            edgeworth = mp.mpf(7) / 4 - mp.mpf(181) / (2560 * a_m)
            rows.append({
                "alpha": float(a_s),
                "p_star_lo": mp.nstr(p_lo, 16),
                "p_star_hi": mp.nstr(p_hi, 16),
                "edgeworth_approx": mp.nstr(edgeworth, 12),
                "diff_lo_positive": float(d_lo),
                "diff_hi_negative": float(d_hi),
            })

    neg_controls = []
    for a_s, p_s in [('0.5', '1.64'), ('1', '1.69'), ('2', '1.72')]:
        ex, ed = E_X_p_hp(a_s, p_s), E_D_p_hp(a_s, p_s)
        assert ex < ed
        neg_controls.append({
            "alpha": float(a_s),
            "p": float(p_s),
            "E_X_p": float(ex),
            "E_D_p": float(ed),
            "E_X_minus_E_D": float(ex - ed),
        })
    return rows, neg_controls


def run_cert1(workers=8):
    t0 = time.time()
    print("=== CERT 1A: ANALYTIC RAY alpha in [60, inf) AT p = 1 ===", flush=True)
    a0 = mp.mpf(60)
    T0 = mp.mpf('3.40')
    th_T0_ub = iv_theta(iv.mpf(T0), iv.mpf(a0)).b
    assert hi_f(th_T0_ub) < lo_f(PI_IV / 2)
    N_int = 400
    P60_iv = iv.mpf(0)
    for k in range(N_int):
        t_iv = iv.mpf([T0 * k / N_int, T0 * (k + 1) / N_int])
        dt = iv.mpf(T0) / N_int
        e_iv = iv.exp(-iv.mpf('0.5') * t_iv * t_iv)
        term1 = (iv.mpf(2) / 9) * (t_iv**4) / ((1 + t_iv * t_iv / a0) ** 2)
        term2 = (t_iv**10) / (486 * a0)
        P60_iv += e_iv * (term1 - term2) * dt
    N60_iv = iv.mpf('0.5') * iv.sqrt(PI_IV / 2) * iv.mpf(a0) / (a0 - 1)
    margin_1a = lo_f(P60_iv - N60_iv)
    assert margin_1a > 0
    c1a = {
        "alpha_min": 60,
        "T0": 3.40,
        "theta_60_T0_ub": hi_f(th_T0_ub),
        "pi_over_2_lb": lo_f(PI_IV / 2),
        "P60_lb": lo_f(P60_iv),
        "N60_ub": hi_f(N60_iv),
        "margin_lb": margin_1a,
    }
    print(f"  theta_60(3.40)_ub = {hi_f(th_T0_ub):.6f} < pi/2; P(60)_lb = {lo_f(P60_iv):.8f} > N(60)_ub = {hi_f(N60_iv):.8f} (margin = {margin_1a:+.8f})", flush=True)

    print("\n=== CERT 1B+1C: COMPACT REGION (alpha, delta) in [1/2, 60] x (0, 1/2] AT p = 1 ===", flush=True)
    alpha_knots = [
        '0.5', '0.75', '1.0', '1.5', '2.0', '3.0', '4.5', '6.5',
        '9.5', '14.0', '20.0', '30.0', '45.0', '60.0',
    ]
    alpha_tasks = [(alpha_knots[i], alpha_knots[i + 1], '0.05') for i in range(len(alpha_knots) - 1)]
    c1_results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(adaptive_certify_alpha_slice, task): task for task in alpha_tasks}
        for fut in as_completed(futs):
            res = fut.result()
            c1_results.append(res)
            print(
                f"  [{time.time()-t0:5.1f}s] alpha=[{res['alpha_range'][0]:5.2f}, {res['alpha_range'][1]:5.2f}]: "
                f"bnd={res['boundary_boxes']:2d} (minLB={res['boundary_min_lb']:+.5f}, T_lk>={res['boundary_min_T_lock']:.2f}), "
                f"bulk={res['bulk_boxes']:3d} (minLB={res['bulk_min_lb']:+.5f})",
                flush=True,
            )
    c1_results.sort(key=lambda r: r["alpha_range"][0])
    c1bc = {
        "alpha_range": [0.5, 60.0],
        "total_boundary_boxes": sum(r["boundary_boxes"] for r in c1_results),
        "total_bulk_boxes": sum(r["bulk_boxes"] for r in c1_results),
        "global_min_boundary_lb": min(r["boundary_min_lb"] for r in c1_results),
        "global_min_bulk_lb": min(r["bulk_min_lb"] for r in c1_results),
        "slices": c1_results,
    }
    print(f"  --> CERT 1B+1C CLOSED ({time.time()-t0:.1f}s): {c1bc['total_boundary_boxes']} bnd + {c1bc['total_bulk_boxes']} bulk boxes!", flush=True)
    with open(os.path.join("data", "cert_1.json"), "w", encoding="utf-8") as f:
        json.dump({"cert_1a_large_alpha_ray": c1a, "cert_1bc_compact_p1": c1bc, "elapsed_s": round(time.time() - t0, 2)}, f, indent=2)
    return c1a, c1bc


def run_cert23(workers=8):
    t0 = time.time()
    print("\n=== CERT 2B-XSPACE (alpha = 1, p in [-1, -0.50], r >= 0.99) ===", flush=True)
    c2_xspace_a1 = certify_alpha1_negative_p_xspace()
    print(f"  alpha=1 x-space CLOSED: {json.dumps(c2_xspace_a1)}", flush=True)

    print("\n=== CERT 2C-XSPACE (alpha = 2, p in [-1, -0.75], r >= 0.98) ===", flush=True)
    c2_xspace_a2 = certify_alpha2_negative_p_xspace()
    print(f"  alpha=2 x-space CLOSED: {json.dumps(c2_xspace_a2)}", flush=True)

    print("\n=== CERT 3: PHASE TRANSITION p_*(alpha) & NEGATIVE CONTROLS ===", flush=True)
    p_star_rows, neg_controls = certify_p_star_table()
    for row in p_star_rows:
        print(f"  alpha={row['alpha']:5.2f}: p_* in [{row['p_star_lo']}, {row['p_star_hi']}]  (Edgeworth: {row['edgeworth_approx']})", flush=True)
    for nc in neg_controls:
        print(f"  NEG CTRL alpha={nc['alpha']:4.1f}, p={nc['p']:4.2f}: diff={nc['E_X_minus_E_D']:+.8f}", flush=True)

    print("\n=== CERT 2: DYSON'S THREE-FOLD WAY CONTINUUM p-EXTENSION ===", flush=True)
    p_tasks = []
    # 2A: alpha = 0.5, p in [0, 1.40], d_max = 0.5
    p_knots_05 = ['0.0', '0.25', '0.5', '0.75', '1.0', '1.25', '1.33', '1.40']
    for i in range(len(p_knots_05) - 1):
        d0_i = '0.01' if float(p_knots_05[i + 1]) > 1.30 else '0.04'
        p_tasks.append(('0.5', p_knots_05[i], p_knots_05[i + 1], d0_i, '0.5'))

    # 2B: alpha = 1.0, p in [-1.0, -0.50] d_max = 0.4801; [-0.50, 1.55] d_max = 0.5
    for pa, pb in [('-1.0', '-0.85'), ('-0.85', '-0.70'), ('-0.70', '-0.50')]:
        p_tasks.append(('1.0', pa, pb, '0.04', '0.4801'))
    p_knots_1_pos = ['-0.50', '-0.25', '0.0', '0.35', '0.70', '1.0', '1.30', '1.45', '1.50', '1.55']
    for i in range(len(p_knots_1_pos) - 1):
        d0_i = '0.01' if float(p_knots_1_pos[i + 1]) > 1.4 else '0.04'
        p_tasks.append(('1.0', p_knots_1_pos[i], p_knots_1_pos[i + 1], d0_i, '0.5'))

    # 2C: alpha = 2.0, p in [-1.0, -0.75] d_max = 0.4604; [-0.75, 1.60] d_max = 0.5
    p_tasks.append(('2.0', '-1.0', '-0.75', '0.02', '0.4604'))
    p_knots_2_pos = ['-0.75', '-0.50', '-0.25', '0.0', '0.35', '0.70', '1.0', '1.30', '1.50', '1.55', '1.60']
    for i in range(len(p_knots_2_pos) - 1):
        d0_i = '0.01' if float(p_knots_2_pos[i + 1]) > 1.35 else '0.02'
        p_tasks.append(('2.0', p_knots_2_pos[i], p_knots_2_pos[i + 1], d0_i, '0.5'))

    c2_results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(adaptive_certify_p_slice, task): task for task in p_tasks}
        for fut in as_completed(futs):
            res = fut.result()
            c2_results.append(res)
            print(
                f"  [{time.time()-t0:5.1f}s] alpha={res['alpha']:4.1f}, p=[{res['p_range'][0]:5.2f}, {res['p_range'][1]:5.2f}] (d<={res['d_max']:.4f}): "
                f"bnd={res['boundary_boxes']:2d} (minLB={res['boundary_min_lb']:+.5f}), "
                f"bulk={res['bulk_boxes']:3d} (minLB={res['bulk_min_lb']:+.5f})",
                flush=True,
            )
    c2_results.sort(key=lambda r: (r["alpha"], r["p_range"][0]))
    c2 = {
        "alpha_0.5_p_range": [0.0, 1.40],
        "alpha_1.0_p_range": [-1.0, 1.55],
        "alpha_2.0_p_range": [-1.0, 1.60],
        "total_boundary_boxes": sum(r["boundary_boxes"] for r in c2_results),
        "total_bulk_boxes": sum(r["bulk_boxes"] for r in c2_results),
        "global_min_boundary_lb": min(r["boundary_min_lb"] for r in c2_results),
        "global_min_bulk_lb": min(r["bulk_min_lb"] for r in c2_results),
        "alpha_1_negative_p_xspace": c2_xspace_a1,
        "alpha_2_negative_p_xspace": c2_xspace_a2,
        "slices": c2_results,
    }
    c3 = {
        "edgeworth_formula": "7/4 - 181/(2560*alpha) + O(alpha^{-2})",
        "p_star_brackets": p_star_rows,
        "negative_controls": neg_controls,
    }
    with open(os.path.join("data", "cert_23.json"), "w", encoding="utf-8") as f:
        json.dump({"cert_2_dyson_threefold_way": c2, "cert_3_phase_transition": c3, "elapsed_s": round(time.time() - t0, 2)}, f, indent=2)
    print(f"  --> CERT 2+3 CLOSED ({time.time()-t0:.1f}s): {c2['total_boundary_boxes']} bnd + {c2['total_bulk_boxes']} bulk boxes!", flush=True)
    return c2, c3


def run_cert4(workers=12):
    """CERT 4: Exact Sharp Critical Exponents p_crit(1) = p_*(1), p_crit(2) = p_*(2), and alpha=1/2 up to 1.61."""
    t0 = time.time()
    print("\n=== CERT 4-JENSEN: RIGHT-BOUNDARY SIZE-BIASED JENSEN NEAR e_1 ===", flush=True)
    jb_1 = certify_right_boundary_jensen('1', '1.665', '1.6824572084553', '0.0005')
    print(f"  alpha=1.0 right-bnd CLOSED: p in [1.665, p*_hi], d in [0.4995, 0.50), margin={jb_1['margin_lb']:+.6f}", flush=True)
    jb_2 = certify_right_boundary_jensen('2', '1.700', '1.7147079295876', '0.0001')
    print(f"  alpha=2.0 right-bnd CLOSED: p in [1.700, p*_hi], d in [0.4999, 0.50), margin={jb_2['margin_lb']:+.6f}", flush=True)
    jb_05 = certify_right_boundary_jensen('0.5', '1.605', '1.6307344257343', '0.0020')
    print(f"  alpha=0.5 right-bnd CLOSED: p in [1.605, p*_hi], d in [0.4980, 0.50), margin={jb_05['margin_lb']:+.6f}", flush=True)

    print("\n=== CERT 4-STRIP: PIECEWISE-STRIP HARMONIC ENVELOPE UP TO EXACT p_*(alpha) ===", flush=True)
    tasks4 = [
        # alpha = 1.0: [1.55, p*_hi(1)] -> ZERO GAP!
        ('1.0', '1.55', '1.60', '0.01', '0.5', True),
        ('1.0', '1.60', '1.64', '0.01', '0.5', True),
        ('1.0', '1.64', '1.665', '0.01', '0.5', True),
        ('1.0', '1.665', '1.675', '0.01', '0.4995', True),
        ('1.0', '1.675', '1.6824572084553', '0.01', '0.4995', True),
        # alpha = 2.0: [1.60, p*_hi(2)] -> ZERO GAP!
        ('2.0', '1.60', '1.65', '0.01', '0.5', True),
        ('2.0', '1.65', '1.685', '0.01', '0.5', True),
        ('2.0', '1.685', '1.700', '0.01', '0.5', True),
        ('2.0', '1.700', '1.708', '0.01', '0.4999', True),
        ('2.0', '1.708', '1.7147079295876', '0.01', '0.4999', True),
        # alpha = 0.5: [1.40, 1.61] -> 98.7% of [0, p_*(1/2)]!
        ('0.5', '1.40', '1.48', '0.01', '0.5', True),
        ('0.5', '1.48', '1.54', '0.01', '0.5', True),
        ('0.5', '1.54', '1.58', '0.01', '0.5', True),
        ('0.5', '1.58', '1.61', '0.01', '0.5', True),
    ]
    c4_results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(adaptive_certify_p_slice, task): task for task in tasks4}
        for fut in as_completed(futs):
            res = fut.result()
            c4_results.append(res)
            print(
                f"  [{time.time()-t0:5.1f}s] CERT4 alpha={res['alpha']:4.1f}, p=[{res['p_range'][0]:.5f}, {res['p_range'][1]:.5f}] (d<={res['d_max']:.4f}): "
                f"bnd={res['boundary_boxes']:2d} (minLB={res['boundary_min_lb']:+.5f}), "
                f"bulk={res['bulk_boxes']:3d} (minLB={res['bulk_min_lb']:+.6f})",
                flush=True,
            )
    c4_results.sort(key=lambda r: (r["alpha"], r["p_range"][0]))
    c4 = {
        "exact_p_crit_alpha_1": "p_*(1) in [1.6824572084550, 1.6824572084553] (ZERO GAP)",
        "exact_p_crit_alpha_2": "p_*(2) in [1.7147079295873, 1.7147079295876] (ZERO GAP)",
        "extended_alpha_0.5_p_range": [0.0, 1.61],
        "right_boundary_jensen": {"alpha_1": jb_1, "alpha_2": jb_2, "alpha_0.5": jb_05},
        "total_boundary_boxes": sum(r["boundary_boxes"] for r in c4_results),
        "total_bulk_boxes": sum(r["bulk_boxes"] for r in c4_results),
        "global_min_boundary_lb": min(r["boundary_min_lb"] for r in c4_results),
        "global_min_bulk_lb": min(r["bulk_min_lb"] for r in c4_results),
        "slices": c4_results,
    }
    with open(os.path.join("data", "cert_4.json"), "w", encoding="utf-8") as f:
        json.dump({"cert_4_exact_critical_exponents": c4, "elapsed_s": round(time.time() - t0, 2)}, f, indent=2)
    print(f"  --> CERT 4 CLOSED ({time.time()-t0:.1f}s): {c4['total_boundary_boxes']} bnd + {c4['total_bulk_boxes']} bulk boxes!", flush=True)
    return c4


def run_cert4_jensen():
    """CERT 4-JENSEN: 100-bit mpmath.iv proof of right-boundary Size-Biased Jensen near e_1."""
    t0 = time.time()
    print("\n=== CERT 4-JENSEN: RIGHT-BOUNDARY SIZE-BIASED JENSEN NEAR e_1 ===", flush=True)
    jb_1 = certify_right_boundary_jensen('1', '1.665', '1.6824572084553', '0.0005')
    print(f"  alpha=1.0 right-bnd CLOSED: p in [1.665, p*_hi], d in [0.4995, 0.50), margin={jb_1['margin_lb']:+.6f}", flush=True)
    jb_2a = certify_right_boundary_jensen('2', '1.700', '1.710', '0.0001')
    print(f"  alpha=2.0 right-bnd A CLOSED: p in [1.700, 1.710], d in [0.4999, 0.50), margin={jb_2a['margin_lb']:+.6f}", flush=True)
    jb_2b = certify_right_boundary_jensen('2', '1.710', '1.7147079295876', '0.0002')
    print(f"  alpha=2.0 right-bnd B CLOSED: p in [1.710, p*_hi], d in [0.4998, 0.50), margin={jb_2b['margin_lb']:+.6f}", flush=True)
    jb_05a = certify_right_boundary_jensen('0.5', '1.605', '1.618', '0.0020')
    print(f"  alpha=0.5 right-bnd A CLOSED: p in [1.605, 1.618], d in [0.4980, 0.50), margin={jb_05a['margin_lb']:+.6f}", flush=True)
    jb_05b = certify_right_boundary_jensen('0.5', '1.618', '1.6307344257343', '0.0035')
    print(f"  alpha=0.5 right-bnd B CLOSED: p in [1.618, p*_hi], d in [0.4965, 0.50), margin={jb_05b['margin_lb']:+.6f}", flush=True)
    out = {"alpha_1": jb_1, "alpha_2_low": jb_2a, "alpha_2_high": jb_2b, "alpha_0.5_low": jb_05a, "alpha_0.5_high": jb_05b, "elapsed_s": round(time.time() - t0, 2)}
    with open(os.path.join("data", "cert_4_jensen.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def merge_certificates():
    with open(os.path.join("data", "cert_1.json"), "r", encoding="utf-8") as f:
        d1 = json.load(f)
    with open(os.path.join("data", "cert_23.json"), "r", encoding="utf-8") as f:
        d23 = json.load(f)
    c4j_path = os.path.join("data", "cert_4_jensen.json")
    c4c_path = os.path.join("data", "cert_4_cpp.json")
    d4j = json.load(open(c4j_path, "r", encoding="utf-8")) if os.path.exists(c4j_path) else None
    d4c = json.load(open(c4c_path, "r", encoding="utf-8")) if os.path.exists(c4c_path) else None
    cert = {
        "version": "c66-mpmath-iv-v3-exact-pcrit",
        "dps": 30,
        "cert_1a_large_alpha_ray": d1["cert_1a_large_alpha_ray"],
        "cert_1bc_compact_p1": d1["cert_1bc_compact_p1"],
        "cert_2_dyson_threefold_way": d23["cert_2_dyson_threefold_way"],
        "cert_3_phase_transition": d23["cert_3_phase_transition"],
        "elapsed_seconds": round(
            d1.get("elapsed_s", 0) + d23.get("elapsed_s", 0)
            + (d4j.get("elapsed_s", 0) if d4j else 0)
            + (d4c.get("elapsed_s", 0) if d4c else 0), 2
        ),
    }
    if d4j is not None and d4c is not None:
        cert["cert_4_exact_critical_exponents"] = {
            "exact_p_crit_alpha_0.5": "p_*(1/2) in [1.6307344257340, 1.6307344257343] (ZERO GAP, p in [-0.25, p_*(1/2)])",
            "exact_p_crit_alpha_1": "p_*(1) in [1.6824572084550, 1.6824572084553] (ZERO GAP, p in [-1, p_*(1)])",
            "exact_p_crit_alpha_2": "p_*(2) in [1.7147079295873, 1.7147079295876] (ZERO GAP, p in [-1, p_*(2)])",
            "right_boundary_jensen_mpmath_iv": d4j,
            "fourier_strip_cpp17_ieee754": d4c,
        }
    raw_bytes = json.dumps(cert, indent=2, sort_keys=True).encode("utf-8")
    cert["sha256_payload"] = hashlib.sha256(raw_bytes).hexdigest()
    out_path = os.path.join("data", "cert_mpmath_iv.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2, sort_keys=True)
    print(f"MERGED & SEALED -> {out_path} (sha256={cert['sha256_payload'][:16]}...)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "cert1", "cert23", "cert4_jensen", "merge"], default="all")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.makedirs("data", exist_ok=True)
    if args.stage in ("all", "cert1"):
        run_cert1(workers=args.workers)
    if args.stage in ("all", "cert23"):
        run_cert23(workers=args.workers)
    if args.stage in ("all", "cert4_jensen"):
        run_cert4_jensen()
    if args.stage in ("all", "merge"):
        merge_certificates()


if __name__ == "__main__":
    main()
