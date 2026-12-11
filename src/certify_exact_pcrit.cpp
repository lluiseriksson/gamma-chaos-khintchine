// Rigorous C++17 IEEE-754 Hardware Directed-Rounding Interval Certifier (Cert 4)
// ZERO external libm transcendental calls: every transcendental (sqrt, exp, log, atan, sin, cos, pow)
// is evaluated via self-contained range reduction + Taylor series using ONLY the five IEEE-754-2008
// hardware correctly-rounded primitives (+, -, *, /, std::sqrt) under FE_UPWARD, with proven
// explicit Lagrange / alternating remainder bounds (<= 1e-16, enclosed by +/- 1e-15).
//
// Proves exact sharp critical exponents ACROSS ALL THREE DYSON ENSEMBLES (ZERO GAP!):
//   - Real degree-2 Gaussian chaos (alpha = 1/2):        p_crit(1/2) = p_*(1/2) (ZERO GAP, p in [-0.40, p_*(1/2)])
//   - Complex chaos / centered exponentials (alpha = 1): p_crit(1)   = p_*(1)   (ZERO GAP, p in [-1, p_*(1)])
//   - Quaternionic chaos (alpha = 2):                    p_crit(2)   = p_*(2)   (ZERO GAP, p in [-1, p_*(2)])
//
// Compile & run:
//   g++ -O3 -std=c++17 -frounding-math -fno-fast-math -fopenmp src/certify_exact_pcrit.cpp -o certify_exact_pcrit
//   ./certify_exact_pcrit

#pragma STDC FENV_ACCESS ON
#include <algorithm>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Hardware FE_UPWARD directed-rounding interval [lo, hi]
struct Iv {
    double lo, hi;
    Iv() : lo(0.0), hi(0.0) {}
    explicit Iv(double x) : lo(x), hi(x) {}
    Iv(double a, double b) : lo(a), hi(b) {}
};

// All operations assume FE_UPWARD is active in the current thread!
inline double add_dn(double a, double b) { return -((-a) + (-b)); }
inline double add_up(double a, double b) { return a + b; }
inline double sub_dn(double a, double b) { return -((-a) + b); }
inline double sub_up(double a, double b) { return a + (-b); }
inline double mul_dn(double a, double b) { return -((-a) * b); }
inline double mul_up(double a, double b) { return a * b; }
inline double div_dn(double a, double b) { return -((-a) / b); }
inline double div_up(double a, double b) { return a / b; }

inline Iv operator+(Iv x, Iv y) { return Iv(add_dn(x.lo, y.lo), add_up(x.hi, y.hi)); }
inline Iv operator-(Iv x, Iv y) { return Iv(sub_dn(x.lo, y.hi), sub_up(x.hi, y.lo)); }
inline Iv operator-(Iv x) { return Iv(-x.hi, -x.lo); }
inline Iv operator*(Iv x, Iv y) {
    double p1 = mul_dn(x.lo, y.lo), p2 = mul_dn(x.lo, y.hi), p3 = mul_dn(x.hi, y.lo), p4 = mul_dn(x.hi, y.hi);
    double q1 = mul_up(x.lo, y.lo), q2 = mul_up(x.lo, y.hi), q3 = mul_up(x.hi, y.lo), q4 = mul_up(x.hi, y.hi);
    return Iv(std::min({p1, p2, p3, p4}), std::max({q1, q2, q3, q4}));
}
inline Iv operator/(Iv x, Iv y) {
    assert(y.lo > 0.0 || y.hi < 0.0);
    double p1 = div_dn(x.lo, y.lo), p2 = div_dn(x.lo, y.hi), p3 = div_dn(x.hi, y.lo), p4 = div_dn(x.hi, y.hi);
    double q1 = div_up(x.lo, y.lo), q2 = div_up(x.lo, y.hi), q3 = div_up(x.hi, y.lo), q4 = div_up(x.hi, y.hi);
    return Iv(std::min({p1, p2, p3, p4}), std::max({q1, q2, q3, q4}));
}
inline Iv iv_sqr(Iv x) {
    if (x.lo <= 0.0 && x.hi >= 0.0) {
        return Iv(0.0, std::max(mul_up(x.lo, x.lo), mul_up(x.hi, x.hi)));
    }
    double a = mul_dn(x.lo, x.lo), b = mul_dn(x.hi, x.hi);
    double c = mul_up(x.lo, x.lo), d = mul_up(x.hi, x.hi);
    return Iv(std::min(a, b), std::max(c, d));
}

// Exact bit-level 53-bit IEEE-754 enclosures (hex floats: 0 decimal parsing error)
static const Iv LN2_IV(0x1.62e42fefa39efp-1, 0x1.62e42fefa39f0p-1);
static const Iv PI_IV(0x1.921fb54442d18p+1, 0x1.921fb54442d19p+1);
static const Iv TWO_PI_IV(0x1.921fb54442d18p+2, 0x1.921fb54442d19p+2);
static const Iv HALF_PI_IV(0x1.921fb54442d18p+0, 0x1.921fb54442d19p+0);
static const double V_STAR_LO = 1.5149946060;
static const double V_STAR_HI = 1.5149946061;
static const double H_STAR_UB = 0.23718614; // exact h(v_*) = 0.237186137...

// Exact power-of-two construction via IEEE-754 exponent bits (zero rounding, zero libm)
inline double make_pow2(long long k) {
    assert(k >= -1022 && k <= 1023);
    uint64_t bits = static_cast<uint64_t>(k + 1023) << 52;
    double res;
    std::memcpy(&res, &bits, sizeof(double));
    return res;
}

// 1. Hardware-only sqrt under FE_UPWARD:
//    std::sqrt(b) emits hardware SQRTSD (upward rounded); for lower bound, u = sqrt_up(a) >= sqrt(a)
//    implies a / u <= sqrt(a), so div_dn(a, std::sqrt(a)) is a proven hardware lower bound!
inline Iv iv_sqrt(Iv x) {
    double a = std::max(0.0, x.lo), b = std::max(0.0, x.hi);
    double r_lo = (a == 0.0) ? 0.0 : div_dn(a, std::sqrt(a));
    double r_hi = (b == 0.0) ? 0.0 : std::sqrt(b);
    return Iv(r_lo, r_hi);
}

// 2. Self-contained exp(x) using only +, -, *, / under FE_UPWARD:
//    Reduce x = k*ln(2) + r with |r| <= 0.45, evaluate degree-15 Horner Taylor polynomial
//    (proven Lagrange remainder <= e^{0.45} * 0.45^{16} / 16! < 2.2e-19 << 1e-15), scale by 2^k.
inline Iv iv_exp_pt(double x) {
    if (x < -700.0) return Iv(0.0, 1e-300);
    assert(x <= 700.0);
    long long k = static_cast<long long>(std::floor(x * 1.4426950408889634 + 0.5));
    Iv r = Iv(x) - Iv(static_cast<double>(k)) * LN2_IV;
    assert(r.lo >= -0.45 && r.hi <= 0.45);
    Iv s(1.0);
    for (int j = 15; j >= 1; --j) {
        s = Iv(1.0) + (r * s) / Iv(static_cast<double>(j));
    }
    s = s + Iv(-1e-15, 1e-15);
    double p2 = make_pow2(k);
    return Iv(std::max(0.0, mul_dn(s.lo, p2)), mul_up(s.hi, p2));
}
inline Iv iv_exp(Iv x) {
    return Iv(iv_exp_pt(x.lo).lo, iv_exp_pt(x.hi).hi);
}

// 3. Self-contained log(x) using only +, -, *, / under FE_UPWARD:
//    Exact IEEE-754 bit extraction x = m * 2^k with m in [1/sqrt(2), sqrt(2)], u = (m-1)/(m+1) in [-0.18, 0.18],
//    log(m) = 2*u * sum_{j=0}^{12} u^{2j}/(2j+1) + R_13 (proven |R_13| <= 2*0.18^{27}/(27*0.96) < 6e-22 << 1e-15).
inline Iv iv_log_pt(double x) {
    assert(x > 0.0 && std::isfinite(x));
    long long k = 0;
    if (x < 0x1.0p-1000) {
        x = x * make_pow2(64); // exact scaling out of subnormals
        k -= 64;
    }
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(double));
    int raw_exp = static_cast<int>((bits >> 52) & 0x7FFULL);
    k += (raw_exp - 1023);
    uint64_t mant_bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
    double m;
    std::memcpy(&m, &mant_bits, sizeof(double)); // exact m in [1.0, 2.0)
    if (m > 1.4142135623730951) {
        m *= 0.5; // exact exponent decrement -> m in (0.7071, 1.0)
        k += 1;
    }
    Iv u = (Iv(m) - Iv(1.0)) / (Iv(m) + Iv(1.0));
    assert(u.lo >= -0.18 && u.hi <= 0.18);
    Iv w = iv_sqr(u);
    Iv poly(0.0);
    for (int j = 12; j >= 0; --j) {
        poly = poly * w + Iv(1.0) / Iv(static_cast<double>(2 * j + 1));
    }
    Iv log_m = Iv(2.0) * u * poly + Iv(-1e-15, 1e-15);
    return log_m + Iv(static_cast<double>(k)) * LN2_IV;
}
inline Iv iv_log(Iv x) {
    assert(x.lo > 0.0);
    return Iv(iv_log_pt(x.lo).lo, iv_log_pt(x.hi).hi);
}

// 4. Self-contained atan(x) using only +, -, *, /, sqrt under FE_UPWARD:
//    Fold |x| > 1 via pi/2 - atan(1/x); apply exact half-angle twice so t2 in [0, 0.20];
//    atan(t) = 4 * t2 * sum_{j=0}^{12} (-1)^j t2^{2j}/(2j+1) + R_13 (proven |R_13| <= 0.20^{27}/27 < 5e-21 << 1e-15).
inline Iv iv_atan_unit_iv(Iv t) {
    Iv t1 = t / (Iv(1.0) + iv_sqrt(Iv(1.0) + iv_sqr(t)));
    Iv t2 = t1 / (Iv(1.0) + iv_sqrt(Iv(1.0) + iv_sqr(t1)));
    assert(t2.lo >= 0.0 && t2.hi <= 0.205);
    Iv w = iv_sqr(t2);
    Iv poly(0.0);
    for (int j = 12; j >= 0; --j) {
        Iv term = Iv(1.0) / Iv(static_cast<double>(2 * j + 1));
        if (j % 2 == 1) term = -term;
        poly = poly * w + term;
    }
    return Iv(4.0) * (t2 * poly + Iv(-1e-15, 1e-15));
}
inline Iv iv_atan_pt(double x) {
    if (x < 0.0) return -iv_atan_pt(-x);
    if (x == 0.0) return Iv(0.0);
    if (x <= 1.0) return iv_atan_unit_iv(Iv(x));
    return HALF_PI_IV - iv_atan_unit_iv(Iv(1.0) / Iv(x));
}
inline Iv iv_atan(Iv x) {
    return Iv(iv_atan_pt(x.lo).lo, iv_atan_pt(x.hi).hi);
}

// 5. Self-contained pow(base, expon) = exp(expon * log(base))
inline Iv iv_pow(Iv base, Iv expon) {
    return iv_exp(expon * iv_log(base));
}

// 6. Self-contained sin(x), cos(x) using only +, -, *, / under FE_UPWARD:
//    Reduce x = q*(pi/2) + r with |r| <= 0.85, evaluate nested alternating Taylor series of degree 18/19
//    (proven remainders <= 0.85^{20}/20! < 1.6e-20 and <= 0.85^{21}/21! < 6.5e-22, both << 1e-15).
inline std::pair<Iv, Iv> iv_sincos_pt(double x) {
    long long q = static_cast<long long>(std::floor(x * 0.63661977236758138 + 0.5));
    Iv r = Iv(x) - Iv(static_cast<double>(q)) * HALF_PI_IV;
    assert(r.lo >= -0.85 && r.hi <= 0.85);
    Iv w = iv_sqr(r);
    Iv c(1.0);
    for (int j = 9; j >= 1; --j) {
        c = Iv(1.0) - (w * c) / Iv(static_cast<double>((2 * j - 1) * (2 * j)));
    }
    c = c + Iv(-1e-15, 1e-15);
    Iv s(1.0);
    for (int j = 9; j >= 1; --j) {
        s = Iv(1.0) - (w * s) / Iv(static_cast<double>((2 * j) * (2 * j + 1)));
    }
    s = r * s + Iv(-1e-15, 1e-15);
    int quad = static_cast<int>(((q % 4) + 4) % 4);
    Iv cs, sn;
    if (quad == 0) { cs = c; sn = s; }
    else if (quad == 1) { cs = -s; sn = c; }
    else if (quad == 2) { cs = -c; sn = -s; }
    else { cs = s; sn = -c; }
    cs.lo = std::max(-1.0, cs.lo); cs.hi = std::min(1.0, cs.hi);
    sn.lo = std::max(-1.0, sn.lo); sn.hi = std::min(1.0, sn.hi);
    return {sn, cs};
}
inline Iv iv_cos_pt(double x) { return iv_sincos_pt(x).second; }
inline Iv iv_sin_pt(double x) { return iv_sincos_pt(x).first; }

// Rigorous UPPER bound on max_{phi in [a, b]} cos(phi)
inline double iv_max_cos_ub(double a, double b) {
    if (sub_up(b, a) >= TWO_PI_IV.lo) return 1.0;
    long long k0 = static_cast<long long>(std::floor(a / TWO_PI_IV.hi)) - 1;
    long long k1 = static_cast<long long>(std::ceil(b / TWO_PI_IV.lo)) + 1;
    for (long long k = k0; k <= k1; ++k) {
        double pk_lo = (k >= 0) ? mul_dn((double)k, TWO_PI_IV.lo) : mul_dn((double)k, TWO_PI_IV.hi);
        double pk_hi = (k >= 0) ? mul_up((double)k, TWO_PI_IV.hi) : mul_up((double)k, TWO_PI_IV.lo);
        if (pk_hi >= a && pk_lo <= b) return 1.0;
    }
    double ca = iv_cos_pt(a).hi, cb = iv_cos_pt(b).hi;
    return std::max(ca, cb);
}

// Exact monotone theta_alpha(u) = alpha * (u/sqrt(alpha) - atan(u/sqrt(alpha))) for fixed alpha
inline Iv iv_theta_fixed_a(Iv u, double a) {
    Iv a_iv(a), sa = iv_sqrt(a_iv);
    auto eval_pt = [&](double uu) -> Iv {
        if (uu <= 0.0) return Iv(0.0);
        Iv v = Iv(uu) / sa;
        if (v.hi < 1e-3) {
            // v^3/3 - v^5/5 <= v - atan(v) <= v^3/3
            Iv v3 = v * v * v;
            Iv v5 = v3 * v * v;
            double lo = sub_dn(div_dn(v3.lo, 3.0), div_up(v5.hi, 5.0));
            double hi = div_up(v3.hi, 3.0);
            return a_iv * Iv(std::max(0.0, lo), hi);
        }
        return a_iv * (v - iv_atan(v));
    };
    return Iv(eval_pt(u.lo).lo, eval_pt(u.hi).hi);
}

inline Iv iv_ell_pt(double v) {
    if (v <= 1e-7) return Iv(0.4999999999999, 0.5);
    Iv vv(v);
    Iv v2 = vv * vv;
    return iv_log(Iv(1.0) + v2) / (Iv(2.0) * v2);
}

inline Iv iv_h_pt(double v) {
    if (v <= 1e-7) return Iv(0.0, div_up(v, 3.0));
    Iv vv(v);
    return (vv - iv_atan(vv)) / (vv * vv);
}

inline Iv iv_mu_slope(Iv V) {
    auto eval_pt = [&](double v) -> Iv {
        if (v <= V_STAR_LO) return Iv(0.0);
        Iv vv(v), v2 = vv * vv, u = Iv(1.0) + v2;
        Iv num = vv + (vv / u) - Iv(2.0) * iv_atan(vv);
        Iv den = iv_log(u) - (v2 / u);
        if (num.hi <= 0.0) return Iv(0.0);
        Iv r = num / den;
        return Iv(std::max(0.0, r.lo), std::max(0.0, r.hi));
    };
    return Iv(eval_pt(V.lo).lo, eval_pt(V.hi).hi);
}

inline double iv_C_tan_ub(Iv th0, Iv mu, Iv xmax) {
    double c0_ub = iv_max_cos_ub(th0.lo, th0.hi);
    if (mu.hi <= 0.0) {
        if (c0_ub >= 0.0) return c0_ub;
        return mul_up(iv_exp(Iv(-xmax.hi)).lo, c0_ub);
    }
    double ang_lo = sub_dn(th0.lo, mul_up(mu.hi, xmax.hi));
    double c_end_ub = iv_max_cos_ub(ang_lo, th0.hi);
    double end_ub = (c_end_ub >= 0.0) ? mul_up(iv_exp(Iv(-xmax.lo)).hi, c_end_ub)
                                      : mul_up(iv_exp(Iv(-xmax.hi)).lo, c_end_ub);

    double th_star_lb = iv_atan(Iv(1.0) / Iv(mu.hi)).lo;
    if (th0.lo >= 0.0 && th0.hi <= th_star_lb) {
        return (c0_ub >= 0.0) ? c0_ub : std::max(c0_ub, end_ub);
    }
    double th_star_hi = (mu.lo <= 0.0) ? HALF_PI_IV.hi : iv_atan(Iv(1.0) / Iv(mu.lo)).hi;
    Iv diff = th0 - Iv(th_star_lb, th_star_hi);
    long long k_lo = std::max(0LL, static_cast<long long>(std::floor(diff.lo / TWO_PI_IV.hi)) - 1);
    long long k_hi = std::max(0LL, static_cast<long long>(std::ceil(diff.hi / TWO_PI_IV.lo)) + 1);
    bool has_rem = false;
    double rem_lb = 0.0;
    for (long long k = k_lo; k <= k_hi; ++k) {
        Iv shifted = diff - Iv((double)k) * TWO_PI_IV;
        if (shifted.hi >= 0.0) {
            double cand = std::max(0.0, shifted.lo);
            if (!has_rem || cand < rem_lb) { rem_lb = cand; has_rem = true; }
        }
    }
    double peak_ub = -2.0;
    if (has_rem) {
        double x_peak_lb = div_dn(rem_lb, mu.hi);
        if (x_peak_lb <= xmax.hi) {
            peak_ub = div_up(iv_exp(Iv(-x_peak_lb)).hi, iv_sqrt(Iv(1.0) + Iv(1.0) / (Iv(mu.hi) * Iv(mu.hi))).lo);
        }
    }
    return std::max({c0_ub, peak_ub, end_ub});
}

// Combined min(U_tan, U_strip(K)) upper bound on C_env = U / A(t)^{-alpha/2}
inline double iv_C_combined_ub(Iv d_iv, Iv t_iv, double a, int K = 16) {
    Iv a_iv(a), sa = iv_sqrt(a_iv);
    Iv r2(add_dn(0.5, d_iv.lo), add_up(0.5, d_iv.hi));
    Iv s2(std::max(0.0, sub_dn(0.5, d_iv.hi)), std::max(0.0, sub_up(0.5, d_iv.lo)));
    Iv r_iv = iv_sqrt(r2), s_iv = iv_sqrt(s2);
    Iv t2 = t_iv * t_iv;
    Iv th_r = iv_theta_fixed_a(r_iv * t_iv, a);
    if (s2.hi <= 0.0) return iv_max_cos_ub(th_r.lo, th_r.hi);

    Iv th_s = iv_theta_fixed_a(s_iv * t_iv, a);
    // MVT lower bound on th_r - th_s
    double t3_lo = mul_dn(t_iv.lo, t2.lo);
    double eta_a = (s2.lo > 0.0) ? div_dn(mul_dn(t3_lo, iv_sqrt(Iv(s2.lo)).lo),
                                          mul_up(sa.hi, add_up(1.0, div_up(mul_up(s2.lo, t2.hi), a)))) : 0.0;
    double eta_b = div_dn(mul_dn(t3_lo, iv_sqrt(Iv(r2.hi)).lo),
                          mul_up(sa.hi, add_up(1.0, div_up(mul_up(r2.hi, t2.hi), a))));
    double th_diff_lo = std::max({0.0, mul_dn(d_iv.lo, std::min(eta_a, eta_b)), sub_dn(th_r.lo, th_s.hi)});
    double th_diff_hi = std::max(th_diff_lo, sub_up(th_r.hi, th_s.lo));
    Iv th_diff(th_diff_lo, th_diff_hi);

    Iv V_iv = (s_iv * t_iv) / sa;
    Iv mu_iv = iv_mu_slope(V_iv);
    auto xm_pt = [&](double st2) -> Iv {
        if (st2 <= 0.0) return Iv(0.0);
        Iv z = Iv(st2) / a_iv;
        return Iv(0.5) * a_iv * (z - iv_log(Iv(1.0) + z));
    };
    Iv xmax_iv(std::max(0.0, xm_pt(mul_dn(s2.lo, t2.lo)).lo), xm_pt(mul_up(s2.hi, t2.hi)).hi);

    double c_vert = iv_max_cos_ub(th_diff_lo, add_up(th_r.hi, th_s.hi));
    double c_up = iv_C_tan_ub(th_diff, mu_iv, xmax_iv);
    long long k_sh = static_cast<long long>(std::ceil(add_up(th_r.hi, th_s.hi) / TWO_PI_IV.lo)) + 1;
    double c_lo = iv_C_tan_ub(Iv((double)k_sh) * TWO_PI_IV - (th_r + th_s), mu_iv, xmax_iv);
    double best_tan = std::max({c_vert, c_up, c_lo});

    // If V_hi <= V_STAR_LO, mu = 0 so U_tan is already exact!
    if (V_iv.hi <= V_STAR_LO) return best_tan;

    // Exact K-strip concave refinement (Theorem 1.2(iv))
    double st2_lo = mul_dn(s2.lo, t2.lo), st2_hi = mul_up(s2.hi, t2.hi);
    double ell_V_lo_ub = iv_ell_pt(V_iv.lo).hi;
    double ell_V_hi_lb = iv_ell_pt(V_iv.hi).lo;

    double knots[24];
    int nk = 0;
    for (int j = 0; j <= K; ++j) knots[nk++] = (V_iv.hi * j) / K;
    if (V_iv.hi > V_STAR_HI) {
        knots[nk++] = V_STAR_LO;
        knots[nk++] = V_STAR_HI;
        std::sort(knots, knots + nk);
    }
    Iv ell_v[24], h_v[24];
    for (int j = 0; j < nk; ++j) {
        ell_v[j] = iv_ell_pt(knots[j]);
        h_v[j] = iv_h_pt(knots[j]);
    }
    double best_strip = -2.0;
    for (int j = 1; j < nk; ++j) {
        double va = knots[j - 1], vb = knots[j];
        if (vb <= va) continue;
        double x_lo = std::max(0.0, mul_dn(st2_lo, sub_dn(ell_v[j].lo, ell_V_lo_ub)));
        double x_hi = std::max(0.0, mul_up(st2_hi, sub_up(ell_v[j - 1].hi, ell_V_hi_lb)));
        double h_ub = (vb <= V_STAR_LO) ? h_v[j].hi : ((va >= V_STAR_HI) ? h_v[j - 1].hi : H_STAR_UB);
        double Phi_ub = mul_up(st2_hi, h_ub);
        double cj = iv_max_cos_ub(sub_dn(th_r.lo, Phi_ub), add_up(th_r.hi, Phi_ub));
        double val = (cj >= 0.0) ? mul_up(iv_exp(Iv(-x_lo)).hi, cj) : mul_up(iv_exp(Iv(-x_hi)).lo, cj);
        if (val > best_strip) best_strip = val;
    }
    return std::min(best_tan, best_strip);
}

// Exact A(t)^{-a/2}-factored Two-Level Second-Coordinate Peeling C_ub (Theorem 1.2(v))
// Eliminates r^2 + s^2 wrapping identically via ell_bar(V, tau) = (1/2) * int_{tau^2}^1 dlam/(1 + lam*V^2)
inline double iv_C_two_level_ub(double a, Iv d_iv, Iv t_iv, bool is_diff, double tau0, Iv tau_iv, int sig, int K = 16) {
    Iv a_iv(a), sa = iv_sqrt(a_iv);
    Iv r2(add_dn(0.5, d_iv.lo), add_up(0.5, d_iv.hi));
    Iv s2(std::max(0.0, sub_dn(0.5, d_iv.hi)), std::max(0.0, sub_up(0.5, d_iv.lo)));
    Iv r_iv = iv_sqrt(r2), s_iv = iv_sqrt(s2);
    Iv t2 = t_iv * t_iv;
    Iv th_r = iv_theta_fixed_a(r_iv * t_iv, a);
    Iv V_iv = (s_iv * t_iv) / sa;
    double st2_lo = mul_dn(s2.lo, t2.lo), st2_hi = mul_up(s2.hi, t2.hi);

    Iv base_th = th_r;
    double rem_st2_lo, rem_st2_hi, V_cap_hi;
    double ell_bar_hi, ell_bar_lo;

    if (is_diff) {
        rem_st2_lo = st2_lo; rem_st2_hi = st2_hi;
        V_cap_hi = mul_up(tau0, V_iv.hi);
        ell_bar_hi = iv_ell_pt(V_iv.lo).hi;
        ell_bar_lo = iv_ell_pt(V_iv.hi).lo;
    } else {
        Iv tau2(mul_dn(tau_iv.lo, tau_iv.lo), mul_up(tau_iv.hi, tau_iv.hi));
        Iv s2_iv = iv_sqrt(Iv(mul_dn(tau2.lo, s2.lo), mul_up(tau2.hi, s2.hi)));
        Iv th_2 = iv_theta_fixed_a(s2_iv * t_iv, a);
        base_th = (sig < 0) ? (th_r - th_2) : (th_r + th_2);
        double omt2_lo = std::max(0.0, sub_dn(1.0, tau2.hi));
        double omt2_hi = std::max(0.0, sub_up(1.0, tau2.lo));
        rem_st2_lo = mul_dn(omt2_lo, st2_lo);
        rem_st2_hi = mul_up(omt2_hi, st2_hi);
        double m3_hi = std::min(s2_iv.hi, iv_sqrt(Iv(mul_up(omt2_hi, s2.hi))).hi);
        V_cap_hi = div_up(mul_up(m3_hi, t_iv.hi), sa.lo);
        // ell_bar(V, tau) = (1/2) * int_{tau^2}^1 dlam/(1 + lam*V^2) is strictly decreasing in V and tau!
        double Vlo2 = mul_dn(V_iv.lo, V_iv.lo), Vhi2 = mul_up(V_iv.hi, V_iv.hi);
        ell_bar_hi = div_up(0.5, add_dn(1.0, mul_dn(tau2.lo, Vlo2)));
        if (tau2.lo < 0.999 && Vlo2 > 1e-6) {
            double num = sub_up(iv_log(Iv(add_up(1.0, Vlo2))).hi, iv_log(Iv(add_dn(1.0, mul_dn(tau2.lo, Vlo2)))).lo);
            double den = mul_dn(2.0, mul_dn(sub_dn(1.0, tau2.lo), Vlo2));
            ell_bar_hi = std::min(ell_bar_hi, div_up(num, den));
        }
        ell_bar_lo = div_dn(0.5, add_up(1.0, Vhi2));
    }

    if (rem_st2_hi <= 0.0 || V_cap_hi <= 0.0) {
        return iv_max_cos_ub(base_th.lo, base_th.hi);
    }
    double knots[24];
    int nk = 0;
    for (int j = 0; j <= K; ++j) knots[nk++] = (V_cap_hi * j) / K;
    if (V_cap_hi > V_STAR_HI) {
        knots[nk++] = V_STAR_LO;
        knots[nk++] = V_STAR_HI;
        std::sort(knots, knots + nk);
    }
    Iv ell_v[24], h_v[24];
    for (int j = 0; j < nk; ++j) {
        ell_v[j] = iv_ell_pt(knots[j]);
        h_v[j] = iv_h_pt(knots[j]);
    }
    double best = -2.0;
    for (int j = 1; j < nk; ++j) {
        double va = knots[j - 1], vb = knots[j];
        if (vb <= va) continue;
        double x_lo = std::max(0.0, mul_dn(rem_st2_lo, sub_dn(ell_v[j].lo, ell_bar_hi)));
        double x_hi = std::max(0.0, mul_up(rem_st2_hi, sub_up(ell_v[j - 1].hi, ell_bar_lo)));
        double h_ub = (vb <= V_STAR_LO) ? h_v[j].hi : ((va >= V_STAR_HI) ? h_v[j - 1].hi : H_STAR_UB);
        double Phi_ub = mul_up(rem_st2_hi, h_ub);
        double cj = iv_max_cos_ub(sub_dn(base_th.lo, Phi_ub), add_up(base_th.hi, Phi_ub));
        double val = (cj >= 0.0) ? mul_up(iv_exp(Iv(-x_lo)).hi, cj) : mul_up(iv_exp(Iv(-x_hi)).lo, cj);
        if (val > best) best = val;
    }
    return best;
}

// A(t)^{-a/2}-factored wrapping-free 2-level branch integrator (diffuse or peeled)
double certify_two_level_branch(double a, Iv p_iv, Iv d_iv, bool is_diff, double tau0, Iv tau_iv, int sig, int M_t = 2000) {
    Iv a_iv(a), sa = iv_sqrt(a_iv);
    Iv r2(add_dn(0.5, d_iv.lo), add_up(0.5, d_iv.hi));
    Iv s2(std::max(0.0, sub_dn(0.5, d_iv.hi)), std::max(0.0, sub_up(0.5, d_iv.lo)));
    Iv r_iv = iv_sqrt(r2), s_iv = iv_sqrt(s2);
    double t0 = 0.002, t0b = 0.5, t1 = 1.5;
    double T_core = (a < 0.75) ? 4.0 : mul_up(4.5, sa.hi);
    double T_mid  = (a < 0.75) ? 18.0 : mul_up(14.0, sa.hi);
    double T_max  = (a < 0.75) ? 180.0 : mul_up(150.0, sa.hi);
    double tail_small = div_up(mul_up(div_up(mul_up(d_iv.hi, d_iv.hi), 2.0 * a), iv_pow(Iv(t0), Iv(4.0) - p_iv).hi),
                               sub_dn(4.0, p_iv.hi));
    double tot_lb = -tail_small;
    double rs2_lo = std::max(0.0, sub_dn(0.25, mul_up(d_iv.hi, d_iv.hi)));
    double rs2_hi = std::max(0.0, sub_up(0.25, mul_dn(d_iv.lo, d_iv.lo)));

    auto eval_bin = [&](double ta, double tb, bool fast_small) {
        Iv t_iv(ta, tb), dt(sub_dn(tb, ta), sub_up(tb, ta)), t2 = t_iv * t_iv;
        double phi_D_lo = iv_exp(Iv(-a) * iv_log(Iv(1.0 + div_up(t2.hi, 2.0 * a)))).lo;
        double phi_D_hi = iv_exp(Iv(-a) * iv_log(Iv(1.0 + div_dn(t2.lo, 2.0 * a)))).hi;
        double th2 = t2.hi, tl2 = t2.lo;
        double R_lo = div_dn(add_dn(a * a, add_dn(mul_dn(a, th2), mul_dn(rs2_lo, mul_dn(th2, th2)))),
                             mul_up(add_up(a, 0.5 * th2), add_up(a, 0.5 * th2)));
        double R_hi = std::min(1.0, div_up(add_up(a * a, add_up(mul_up(a, tl2), mul_up(rs2_hi, mul_up(tl2, tl2)))),
                                           mul_dn(add_dn(a, 0.5 * tl2), add_dn(a, 0.5 * tl2))));
        double M_max = iv_exp(Iv(-0.5 * a) * iv_log(Iv(R_lo))).hi;
        double M_min = std::max(1.0, iv_exp(Iv(-0.5 * a) * iv_log(Iv(R_hi))).lo);
        double c_ub;
        if (fast_small) {
            c_ub = iv_C_combined_ub(d_iv, t_iv, a, 8);
        } else {
            c_ub = iv_C_two_level_ub(a, d_iv, t_iv, is_diff, tau0, tau_iv, sig, is_diff ? 12 : 8);
        }
        double fac_lb = (c_ub >= 0.0) ? sub_dn(1.0, mul_up(M_max, c_ub)) : sub_dn(1.0, mul_up(M_min, c_ub));
        double diff_raw = (fac_lb >= 0.0) ? mul_dn(phi_D_lo, fac_lb) : mul_dn(phi_D_hi, fac_lb);
        Iv t1pp = iv_pow(t_iv, Iv(1.0) + p_iv);
        double term = (diff_raw >= 0.0) ? div_dn(diff_raw, t1pp.hi) : div_dn(diff_raw, t1pp.lo);
        tot_lb = add_dn(tot_lb, (term >= 0.0) ? mul_dn(term, dt.lo) : mul_dn(term, dt.hi));
    };

    int M_g0 = std::max(120, M_t / 6);
    double step0 = iv_exp(Iv(div_up(iv_log(Iv(t0b) / Iv(t0)).hi, static_cast<double>(M_g0)))).hi;
    double cur0 = t0;
    for (int k = 0; k < M_g0; ++k) {
        double tb = (k + 1 == M_g0) ? t0b : std::min(t0b, mul_up(cur0, step0));
        if (tb > cur0) eval_bin(cur0, tb, true);
        cur0 = tb;
    }
    int M_small = std::max(200, M_t / 2);
    int M_core = std::max(200, M_t / 2);
    int M_mid = is_diff ? std::max(300, M_t / 2) : std::max(200, M_t / 3);
    int M_tail = std::max(60, M_t / 8);
    for (int k = 0; k < M_small; ++k) eval_bin(t0b + (t1 - t0b) * k / M_small, t0b + (t1 - t0b) * (k + 1) / M_small, true);
    for (int k = 0; k < M_core; ++k)  eval_bin(t1 + (T_core - t1) * k / M_core, t1 + (T_core - t1) * (k + 1) / M_core, false);
    for (int k = 0; k < M_mid; ++k)   eval_bin(T_core + (T_mid - T_core) * k / M_mid, T_core + (T_mid - T_core) * (k + 1) / M_mid, false);
    double step_t = iv_exp(Iv(div_up(iv_log(Iv(T_max) / Iv(T_mid)).hi, static_cast<double>(M_tail)))).hi;
    double cur = T_mid;
    for (int k = 0; k < M_tail; ++k) {
        double tb = (k + 1 == M_tail) ? T_max : std::min(T_max, mul_up(cur, step_t));
        if (tb > cur) eval_bin(cur, tb, false);
        cur = tb;
    }

    double tail_ub = div_up(mul_up(iv_pow(Iv(div_up(a, r2.lo)), Iv(0.5 * a)).hi,
                                   iv_pow(Iv(T_max), Iv(-a) - p_iv).hi),
                            add_dn(a, p_iv.lo));
    if (s_iv.lo > 0.0) {
        double t2_ub = div_up(mul_up(iv_pow(Iv(div_up(a, mul_dn(r_iv.lo, s_iv.lo))), Iv(a)).hi,
                                     iv_pow(Iv(T_max), Iv(-2.0 * a) - p_iv).hi),
                              add_dn(2.0 * a, p_iv.lo));
        tail_ub = std::min(tail_ub, t2_ub);
    }
    return sub_dn(tot_lb, tail_ub);
}

// Certifies ALL tau in (0, 1] on a (p_iv, d_iv) box via A(t)-factored Two-Level Second-Coordinate Peeling!
double certify_two_level_box(double a, Iv p_iv, Iv d_iv, double min_floor, int M_t = 2000, int* sub_count = nullptr) {
    // tau0 = 0.58 gives huge positive margins on BOTH diffuse (0, 0.58] and peeled [0.58, 1]!
    double tau0 = 0.58;
    double dw = d_iv.hi - d_iv.lo;
    double lb_diff = certify_two_level_branch(a, p_iv, d_iv, true, tau0, Iv(tau0), 0, M_t);
    if (lb_diff <= min_floor && dw <= 0.0012) {
        lb_diff = certify_two_level_branch(a, p_iv, d_iv, true, tau0, Iv(tau0), 0, 22000);
    }
    if (lb_diff <= min_floor) return lb_diff;
    if (sub_count) *sub_count += 1;
    double best_min = lb_diff;
    int mt_p = (d_iv.lo >= 0.494) ? 12000 : ((d_iv.lo >= 0.48) ? 4000 : std::min(M_t, 2000));
    struct TTask { double ta, tb; int sig; int mt; };
    std::vector<TTask> tstack;
    for (int sig : {-1, +1}) {
        tstack.push_back({0.90, 1.00, sig, mt_p});
        tstack.push_back({0.78, 0.90, sig, mt_p});
        tstack.push_back({0.68, 0.78, sig, mt_p});
        tstack.push_back({tau0, 0.68, sig, mt_p});
    }
    while (!tstack.empty()) {
        auto tt = tstack.back(); tstack.pop_back();
        double lb = certify_two_level_branch(a, p_iv, d_iv, false, tau0, Iv(tt.ta, tt.tb), tt.sig, tt.mt);
        if (lb > min_floor) {
            best_min = std::min(best_min, lb);
            if (sub_count) *sub_count += 1;
        } else if (dw > 0.0012) {
            return lb; // split d first before refining tau/mt!
        } else if (tt.mt < 22000) {
            tstack.push_back({tt.ta, tt.tb, tt.sig, std::min(22000, tt.mt * 2)});
        } else if ((tt.tb - tt.ta) > 0.025) {
            double tm = 0.5 * (tt.ta + tt.tb);
            tstack.push_back({tm, tt.tb, tt.sig, tt.mt});
            tstack.push_back({tt.ta, tm, tt.sig, tt.mt});
        } else {
            return lb;
        }
    }
    return best_min;
}

// Check strict Endpoint-Locking (EL1)+(EL2')+(EL3) on [ta, tb]
inline bool check_el_bin(double ta, double tb, double a, double d_lo, double d_hi) {
    Iv a_iv(a), sa = iv_sqrt(a_iv);
    double r_hi = iv_sqrt(Iv(add_up(0.5, d_hi))).hi;
    double s_hi = iv_sqrt(Iv(std::max(0.0, sub_up(0.5, d_lo)))).hi;
    double s_lo = iv_sqrt(Iv(std::max(0.0, sub_dn(0.5, d_hi)))).lo;
    double th_r_b = iv_theta_fixed_a(Iv(mul_up(r_hi, tb)), a).hi;
    if (th_r_b > PI_IV.lo) return false;
    double mu_b = iv_mu_slope(Iv(div_up(mul_up(s_hi, tb), sa.lo))).hi;
    double th_star_lb = (mu_b <= 0.0) ? HALF_PI_IV.lo : iv_atan(Iv(1.0) / Iv(mu_b)).lo;
    double tb2 = mul_up(tb, tb), tb3 = mul_up(tb, tb2);
    double mvt_ub = div_up(mul_up(mul_up(d_hi, tb3), r_hi),
                           mul_dn(sa.lo, add_dn(1.0, div_dn(mul_dn(std::max(0.0, sub_dn(0.5, d_hi)), mul_dn(tb, tb)), a))));
    double dir_ub = (s_lo > 0.0) ? sub_up(th_r_b, iv_theta_fixed_a(Iv(mul_dn(s_lo, tb)), a).lo) : th_r_b;
    double th_d_ub = std::min(mvt_ub, dir_ub);
    if (th_d_ub > th_star_lb) return false;
    double z_b = div_up(mul_up(std::max(0.0, sub_up(0.5, d_lo)), tb2), a);
    double xm_b = mul_up(0.5 * a, sub_up(z_b, iv_log(Iv(1.0 + z_b)).lo));
    if (add_up(mul_up(2.0, th_r_b), mul_up(mu_b, xm_b)) <= TWO_PI_IV.lo) return true;
    if (s_lo <= 0.0) return false;
    double z_a = div_dn(mul_dn(std::max(0.0, sub_dn(0.5, d_hi)), mul_dn(ta, ta)), a);
    double xm_a = mul_dn(0.5 * a, sub_dn(z_a, iv_log(Iv(1.0 + z_a)).hi));
    double cos_lb = iv_cos_pt(th_d_ub).lo;
    bool peak_ok = (mu_b <= 0.0) || (div_up(1.0, iv_sqrt(Iv(1.0) + Iv(1.0) / (Iv(mu_b) * Iv(mu_b))).lo) <= cos_lb);
    return peak_ok && iv_exp(Iv(-xm_a)).hi <= cos_lb;
}

// Dual-canceled boundary strip certifier for delta in (0, d0]
double certify_boundary_cpp(double a, Iv p_iv, double d0, int M1 = 400, int M2 = 60) {
    Iv a_iv(a), sa = iv_sqrt(a_iv);
    // Find largest T_lock <= 10 where every sub-bin of [0, T_lock] satisfies Endpoint-Locking!
    double T_lock = 0.0;
    for (int k = 40; k >= 8; --k) {
        double cand = 0.25 * k;
        bool ok = true;
        int nchk = 40;
        for (int j = 0; j < nchk; ++j) {
            if (!check_el_bin((cand * j) / nchk, (cand * (j + 1)) / nchk, a, 0.0, d0)) {
                ok = false; break;
            }
        }
        if (ok) { T_lock = cand; break; }
    }
    if (T_lock <= 0.0) return -1e9;
    double x_lo_v = sub_dn(0.5, d0), x_hi_v = add_up(0.5, d0);
    double tot_lb = 0.0;

    // [0, T_lock]
    for (int k = 0; k < M1; ++k) {
        double ta = (T_lock * k) / M1, tb = (T_lock * (k + 1)) / M1;
        Iv t_iv(ta, tb), dt = Iv(sub_dn(tb, ta), sub_up(tb, ta)), t2 = t_iv * t_iv;
        double phi_D_lo = iv_exp(Iv(-a) * iv_log(Iv(1.0) + Iv(div_up(t2.hi, 2.0 * a)))).lo;
        double phi_D_hi = iv_exp(Iv(-a) * iv_log(Iv(1.0) + Iv(div_dn(t2.lo, 2.0 * a)))).hi;
        double qa = div_dn(iv_sqrt(Iv(x_lo_v)).lo, add_up(1.0, div_up(mul_up(x_lo_v, t2.hi), a)));
        double qb = div_dn(iv_sqrt(Iv(x_hi_v)).lo, add_up(1.0, div_up(mul_up(x_hi_v, t2.hi), a)));
        double qs_lb = std::min(qa, qb);
        double z_hi = div_up(mul_up(0.5 * d0, mul_up(tb, mul_up(tb, mul_up(tb, iv_sqrt(Iv(x_hi_v)).hi)))),
                             mul_dn(sa.lo, add_dn(1.0, div_dn(mul_dn(x_lo_v, t2.lo), a))));
        double sinc2_lb = 0.0;
        if (z_hi < 0.25) sinc2_lb = sub_dn(1.0, div_up(mul_up(z_hi, z_hi), 3.0));
        else if (z_hi < PI_IV.lo) {
            double sc = div_dn(iv_sin_pt(z_hi).lo, z_hi);
            sinc2_lb = mul_dn(sc, sc);
        }
        double t5mp_lo = (ta == 0.0) ? 0.0 : iv_pow(t_iv, Iv(5.0) - p_iv).lo;
        double pg_core = mul_dn(0.5, mul_dn(t5mp_lo, mul_dn(mul_dn(qs_lb, qs_lb), sinc2_lb)));
        double den_lo = add_dn(1.0, div_dn(t2.lo, 2.0 * a));
        double u_hi = div_up(mul_up(mul_up(d0, d0), mul_up(t2.hi, t2.hi)),
                             mul_dn(add_dn(a, 0.5 * t2.hi), add_dn(a, 0.5 * t2.hi)));
        double F_ub = (u_hi < 1e-4) ? iv_exp(Iv(-(0.5 * a + 1.0)) * iv_log(Iv(sub_dn(1.0, u_hi)))).hi
                                    : div_up(sub_up(iv_exp(Iv(-0.5 * a) * iv_log(Iv(sub_dn(1.0, u_hi)))).hi, 1.0),
                                             mul_dn(0.5 * a, u_hi));
        double t3mp_hi = (tb == 0.0) ? 0.0 : iv_pow(Iv(tb), Iv(3.0) - p_iv).hi;
        double mod_core = mul_up(div_up(t3mp_hi, mul_dn(2.0, mul_dn(den_lo, den_lo))), F_ub);
        double core_diff = sub_dn(pg_core, mod_core);
        double bin_lb = (core_diff >= 0.0) ? mul_dn(phi_D_lo, core_diff) : mul_dn(phi_D_hi, core_diff);
        tot_lb = add_dn(tot_lb, (bin_lb >= 0.0) ? mul_dn(bin_lb, dt.lo) : mul_dn(bin_lb, dt.hi));
    }

    // [T_lock, T_max] via exact uniform F(a, 4*d0^2) bound (valid for ALL 2*a + p > 0!)
    double T_max = std::max(50.0, mul_up(12.0, sa.hi));
    double u_glb = mul_up(4.0, mul_up(d0, d0));
    double F_glb = div_up(sub_up(iv_exp(Iv(-0.5 * a) * iv_log(Iv(sub_dn(1.0, u_glb)))).hi, 1.0),
                          mul_dn(0.5 * a, u_glb));
    double log_ratio_b = div_up(iv_log(Iv(T_max) / Iv(T_lock)).hi, static_cast<double>(M2));
    double step_b = iv_exp(Iv(log_ratio_b)).hi;
    double cur_t = T_lock;
    for (int k = 0; k < M2; ++k) {
        double ta = cur_t;
        double tb = (k + 1 == M2) ? T_max : std::min(T_max, mul_up(cur_t, step_b));
        cur_t = tb;
        if (tb <= ta) continue;
        Iv t_iv(ta, tb), dt = Iv(sub_dn(tb, ta), sub_up(tb, ta)), t2 = t_iv * t_iv;
        double mvt_ub = mul_up(0.5, div_up(mul_up(iv_pow(t_iv, Iv(3.0) - p_iv).hi,
                                                  iv_exp(Iv(-0.5 * a) * iv_log(Iv(1.0 + div_dn(t2.lo, a)))).hi),
                                           add_dn(1.0, div_dn(t2.lo, a))));
        double f_ub = mul_up(2.0 * a * a * F_glb,
                             mul_up(iv_exp(Iv(-a) * iv_log(Iv(1.0 + div_dn(t2.lo, 2.0 * a)))).hi,
                                    iv_pow(t_iv, Iv(-1.0) - p_iv).hi));
        double neg_ub = std::min(mvt_ub, f_ub);
        tot_lb = sub_dn(tot_lb, mul_up(neg_ub, dt.hi));
    }
    // Tail [T_max, inf)
    double tail_f = div_up(mul_up(mul_up(2.0 * a * a * F_glb, iv_pow(Iv(2.0 * a), Iv(a)).hi),
                                  iv_pow(Iv(T_max), Iv(-2.0 * a) - p_iv).hi),
                           add_dn(2.0 * a, p_iv.lo));
    double tail_ub = tail_f;
    if (a + p_iv.lo > 2.0) {
        double tail_mvt = div_up(mul_up(0.5, mul_up(iv_pow(Iv(a), Iv(0.5 * a + 1.0)).hi,
                                                    iv_pow(Iv(T_max), Iv(2.0 - a) - p_iv).hi)),
                                 sub_dn(add_dn(a, p_iv.lo), 2.0));
        tail_ub = std::min(tail_ub, tail_mvt);
    }
    return sub_dn(tot_lb, tail_ub);
}

// Fast, cancellation-free bulk box certifier using min(U_tan, U_strip(K=16))
double certify_bulk_cpp(double a, Iv p_iv, Iv d_iv, int M_t = 400) {
    double d_lo = d_iv.lo, d_hi = d_iv.hi;
    double t0 = 0.002;
    Iv sa = iv_sqrt(Iv(a));
    double T_core = (a < 0.75) ? 4.0 : mul_up(4.5, sa.hi);
    double T_mid = (a < 0.75) ? 16.0 : mul_up(12.0, sa.hi);
    double T_max = (a < 0.75) ? ((p_iv.lo < 0.0) ? 20000.0 : 180.0) : mul_up(150.0, sa.hi);
    int M_core = 2 * M_t;
    int M_mid = std::max(80, M_t / 2);
    int M_tail = (a < 0.75 && p_iv.lo < 0.0) ? std::max(140, M_t / 3) : std::max(80, M_t / 4);

    // Small-t tail [0, t0]: Phi_D - U_tan >= -(d^2/(2a)) * t^4
    double tail_small = div_up(mul_up(div_up(mul_up(d_hi, d_hi), 2.0 * a), iv_pow(Iv(t0), Iv(4.0) - p_iv).hi),
                               sub_dn(4.0, p_iv.hi));

    double tot_unsc_lb = -tail_small;
    double tot_scal_lb = -div_up(iv_pow(Iv(t0), Iv(4.0) - p_iv).hi, mul_dn(2.0, sub_dn(4.0, p_iv.hi)));
    double scale_pos_lb = div_dn(a, mul_up(d_hi, d_hi));
    double scale_neg_ub = div_up(a, mul_dn(d_lo, d_lo));
    double x_lo_v = std::max(0.0, sub_dn(0.5, d_hi)), x_hi_v = add_up(0.5, d_hi);

    auto eval_bin = [&](double ta, double tb) {
        Iv t_iv(ta, tb), dt(sub_dn(tb, ta), sub_up(tb, ta)), t2 = t_iv * t_iv;
        double phi_D_lo = iv_exp(Iv(-a) * iv_log(Iv(1.0 + div_up(t2.hi, 2.0 * a)))).lo;
        double phi_D_hi = iv_exp(Iv(-a) * iv_log(Iv(1.0 + div_dn(t2.lo, 2.0 * a)))).hi;

        // Cancellation-free exact ratio: R(t) = A(t)/(1 + t^2/(2a))^2 = (a^2 + a*t^2 + (1/4-d^2)*t^4)/(a + t^2/2)^2
        // Note: Phi_D / A^{-a/2} = R(t)^{a/2}, so M(t) = A^{-a/2} / Phi_D = R(t)^{-a/2} >= 1!
        double rs2_lo = std::max(0.0, sub_dn(0.25, mul_up(d_hi, d_hi)));
        double rs2_hi = std::max(0.0, sub_up(0.25, mul_dn(d_lo, d_lo)));
        double c_lo = div_dn(t2.lo, a), c_hi = div_up(t2.hi, a);
        double A_lo = add_dn(1.0, add_dn(c_lo, mul_dn(rs2_lo, mul_dn(c_lo, c_lo))));
        double A_hi = add_up(1.0, add_up(c_hi, mul_up(rs2_hi, mul_up(c_hi, c_hi))));
        double mod_lo = iv_exp(Iv(-0.5 * a) * iv_log(Iv(A_hi))).lo;
        double mod_hi = iv_exp(Iv(-0.5 * a) * iv_log(Iv(A_lo))).hi;

        // Exact monotone R_lo (decreasing in t and d) and R_hi (increasing? Wait: R = 1 - d^2*t^4/(a+t^2/2)^2 is strictly decreasing in t and d!)
        // So R_lo = R(t_hi, d_hi) = (a^2 + a*t_hi^2 + rs2_lo*t_hi^4) / (a + t_hi^2/2)^2!
        double th2 = t2.hi, tl2 = t2.lo;
        double R_lo = div_dn(add_dn(a * a, add_dn(mul_dn(a, th2), mul_dn(rs2_lo, mul_dn(th2, th2)))),
                             mul_up(add_up(a, 0.5 * th2), add_up(a, 0.5 * th2)));
        double R_hi = std::min(1.0, div_up(add_up(a * a, add_up(mul_up(a, tl2), mul_up(rs2_hi, mul_up(tl2, tl2)))),
                                           mul_dn(add_dn(a, 0.5 * tl2), add_dn(a, 0.5 * tl2))));
        double M_max = iv_exp(Iv(-0.5 * a) * iv_log(Iv(R_lo))).hi;
        double M_min = std::max(1.0, iv_exp(Iv(-0.5 * a) * iv_log(Iv(R_hi))).lo);

        // Universal MVT floor
        double mvt_mod_ub = mul_up(0.5, div_up(mul_up(iv_pow(t_iv, Iv(3.0) - p_iv).hi,
                                                      iv_exp(Iv(-0.5 * a) * iv_log(Iv(1.0 + div_dn(tl2, a)))).hi),
                                               add_dn(1.0, div_dn(tl2, a))));
        double best_sc = -mvt_mod_ub;
        double best_un = -mul_up(div_up(mul_up(d_hi, d_hi), a), mvt_mod_ub);

        bool locked = check_el_bin(ta, tb, a, d_lo, d_hi);
        if (locked) {
            double qs_glob = div_dn(2.0 / 3.0, add_up(1.0, div_up(th2, a)));
            double qs_lb = qs_glob;
            if (x_lo_v > 0.0) {
                double qa = div_dn(iv_sqrt(Iv(x_lo_v)).lo, add_up(1.0, div_up(mul_up(x_lo_v, th2), a)));
                double qb = div_dn(iv_sqrt(Iv(x_hi_v)).lo, add_up(1.0, div_up(mul_up(x_hi_v, th2), a)));
                qs_lb = std::max(qs_glob, std::min(qa, qb));
            }
            double z_hi = div_up(mul_up(0.5 * d_hi, mul_up(tb, mul_up(tb, mul_up(tb, qs_lb)))), sa.lo);
            double sinc2_lb = 0.0;
            if (z_hi < 0.25) sinc2_lb = sub_dn(1.0, div_up(mul_up(z_hi, z_hi), 3.0));
            else if (z_hi < PI_IV.lo) {
                double sc = div_dn(iv_sin_pt(z_hi).lo, z_hi);
                sinc2_lb = mul_dn(sc, sc);
            }
            double pg_core = mul_dn(0.5, mul_dn(iv_pow(t_iv, Iv(5.0) - p_iv).lo, mul_dn(mul_dn(qs_lb, qs_lb), sinc2_lb)));
            double th_d_lb = div_dn(mul_dn(d_lo, mul_dn(ta, mul_dn(ta, mul_dn(ta, qs_lb)))), sa.hi);
            double cos_ub = (th_d_lb <= HALF_PI_IV.lo) ? iv_cos_pt(th_d_lb).hi : 1.0;
            double el_mvt = sub_dn(mul_dn(phi_D_lo, pg_core), mul_up(mvt_mod_ub, cos_ub));
            double el_lb = el_mvt;
            double u_hi = div_up(mul_up(mul_up(d_hi, d_hi), mul_up(th2, th2)),
                                 mul_dn(add_dn(a, 0.5 * th2), add_dn(a, 0.5 * th2)));
            if (u_hi < 0.985) {
                double F_ub = (u_hi < 1e-4) ? iv_exp(Iv(-(0.5 * a + 1.0)) * iv_log(Iv(sub_dn(1.0, u_hi)))).hi
                                            : div_up(sub_up(iv_exp(Iv(-0.5 * a) * iv_log(Iv(sub_dn(1.0, u_hi)))).hi, 1.0),
                                                     mul_dn(0.5 * a, u_hi));
                double den_lo = add_dn(1.0, div_dn(tl2, 2.0 * a));
                double mod_core = mul_up(div_up(iv_pow(t_iv, Iv(3.0) - p_iv).hi, mul_dn(2.0, mul_dn(den_lo, den_lo))), F_ub);
                double cd = sub_dn(pg_core, mul_up(mod_core, cos_ub));
                double el_fac = (cd >= 0.0) ? mul_dn(phi_D_lo, cd) : mul_dn(phi_D_hi, cd);
                el_lb = std::max(el_lb, el_fac);
            }
            best_sc = std::max(best_sc, el_lb);
            double el_un = (el_lb >= 0.0) ? mul_dn(div_dn(mul_dn(d_lo, d_lo), a), el_lb)
                                          : mul_dn(div_up(mul_up(d_hi, d_hi), a), el_lb);
            best_un = std::max(best_un, el_un);
        }

        if (!(locked && best_sc > 0.0 && d_lo < 0.08)) {
            double c_ub = iv_C_combined_ub(d_iv, t_iv, a, 16);
            double u_dir_ub = (c_ub >= 0.0) ? mul_up(mod_hi, c_ub) : mul_up(mod_lo, c_ub);
            double diff_dir = sub_dn(phi_D_lo, u_dir_ub);
            double fac_lb = (c_ub >= 0.0) ? sub_dn(1.0, mul_up(M_max, c_ub)) : sub_dn(1.0, mul_up(M_min, c_ub));
            double diff_fac = (fac_lb >= 0.0) ? mul_dn(phi_D_lo, fac_lb) : mul_dn(phi_D_hi, fac_lb);
            double diff_raw = std::max(diff_dir, diff_fac);
            Iv t1pp = iv_pow(t_iv, Iv(1.0) + p_iv);
            double env_un = (diff_raw >= 0.0) ? div_dn(diff_raw, t1pp.hi) : div_dn(diff_raw, t1pp.lo);
            double env_sc = (env_un >= 0.0) ? mul_dn(scale_pos_lb, env_un) : mul_dn(scale_neg_ub, env_un);
            best_un = std::max(best_un, env_un);
            best_sc = std::max(best_sc, env_sc);
        }

        tot_unsc_lb = add_dn(tot_unsc_lb, (best_un >= 0.0) ? mul_dn(best_un, dt.lo) : mul_dn(best_un, dt.hi));
        tot_scal_lb = add_dn(tot_scal_lb, (best_sc >= 0.0) ? mul_dn(best_sc, dt.lo) : mul_dn(best_sc, dt.hi));
    };

    for (int k = 0; k < M_core; ++k) eval_bin(t0 + (T_core - t0) * k / M_core, t0 + (T_core - t0) * (k + 1) / M_core);
    for (int k = 0; k < M_mid; ++k) eval_bin(T_core + (T_mid - T_core) * k / M_mid, T_core + (T_mid - T_core) * (k + 1) / M_mid);
    double log_ratio_t = div_up(iv_log(Iv(T_max) / Iv(T_mid)).hi, static_cast<double>(M_tail));
    double step_t = iv_exp(Iv(log_ratio_t)).hi;
    double cur_tail = T_mid;
    for (int k = 0; k < M_tail; ++k) {
        double ta = cur_tail;
        double tb = (k + 1 == M_tail) ? T_max : std::min(T_max, mul_up(cur_tail, step_t));
        cur_tail = tb;
        if (tb <= ta) continue;
        eval_bin(ta, tb);
    }

    // Large-t analytic tail [T_max, inf)
    double r_lo = iv_sqrt(Iv(add_dn(0.5, d_lo))).lo;
    double s_lo = iv_sqrt(Iv(std::max(0.0, sub_dn(0.5, d_hi)))).lo;
    double t1_ub = div_up(mul_up(iv_pow(Iv(div_up(a, mul_dn(r_lo, r_lo))), Iv(0.5 * a)).hi,
                                 iv_pow(Iv(T_max), Iv(-a) - p_iv).hi),
                          add_dn(a, p_iv.lo));
    double tail_un_ub = t1_ub;
    if (s_lo > 0.0) {
        double t2_ub = div_up(mul_up(iv_pow(Iv(div_up(a, mul_dn(r_lo, s_lo))), Iv(a)).hi,
                                     iv_pow(Iv(T_max), Iv(-2.0 * a) - p_iv).hi),
                              add_dn(2.0 * a, p_iv.lo));
        tail_un_ub = std::min(tail_un_ub, t2_ub);
    }
    double tail_sc_ub = mul_up(scale_neg_ub, tail_un_ub);
    if (a + p_iv.lo > 2.0) {
        double t3_sc = div_up(mul_up(0.5, mul_up(iv_pow(Iv(a), Iv(0.5 * a + 1.0)).hi,
                                                 iv_pow(Iv(T_max), Iv(2.0 - a) - p_iv).hi)),
                              sub_dn(add_dn(a, p_iv.lo), 2.0));
        tail_sc_ub = std::min(tail_sc_ub, t3_sc);
        tail_un_ub = std::min(tail_un_ub, mul_up(div_up(mul_up(d_hi, d_hi), a), t3_sc));
    }
    double res_un = sub_dn(tot_unsc_lb, tail_un_ub);
    double res_sc = sub_dn(tot_scal_lb, tail_sc_ub);
    double res_sc_as_un = (res_sc >= 0.0) ? mul_dn(div_dn(mul_dn(d_lo, d_lo), a), res_sc) : -1e9;
    return std::max(res_un, res_sc_as_un);
}

struct SliceSpec {
    double alpha, pa, pb, d0, d_max;
};
struct SliceRes {
    double alpha, pa, pb, d_max;
    int bnd_boxes, bulk_boxes;
    double bnd_min_lb, bulk_min_lb;
};

SliceRes certify_slice(const SliceSpec& sp) {
    std::fesetround(FE_UPWARD);
    struct BTask { double qa, qb, cd0; };
    std::vector<BTask> b_stack = {{sp.pa, sp.pb, sp.d0}};
    std::vector<BTask> bulk_seeds;
    int b_boxes = 0;
    double b_min_lb = 1e9;
    while (!b_stack.empty()) {
        auto bt = b_stack.back(); b_stack.pop_back();
        double lb = certify_boundary_cpp(sp.alpha, Iv(bt.qa, bt.qb), bt.cd0, 400, 60);
        if (lb > 0.0) {
            ++b_boxes;
            b_min_lb = std::min(b_min_lb, lb);
            bulk_seeds.push_back(bt);
        } else if (bt.cd0 > 0.002 && (bt.qb - bt.qa) <= 0.1) {
            b_stack.push_back({bt.qa, bt.qb, bt.cd0 * 0.5});
        } else if ((bt.qb - bt.qa) > 0.005) {
            double qm = 0.5 * (bt.qa + bt.qb);
            b_stack.push_back({qm, bt.qb, bt.cd0});
            b_stack.push_back({bt.qa, qm, bt.cd0});
        } else {
            assert(bt.cd0 > 1e-4);
            b_stack.push_back({bt.qa, bt.qb, bt.cd0 * 0.5});
        }
    }

    int k_boxes = 0;
    double k_min_lb = 1e9;
    struct DTask { double x0, x1, y0, y1; int mt; };
    for (const auto& seed : bulk_seeds) {
        std::vector<double> knots = {seed.cd0, 0.02, 0.06, 0.14, 0.24, 0.34, 0.39, 0.42, 0.46, 0.485, 0.495, 0.498, 0.4995, sp.d_max};
        std::vector<double> k2;
        for (double kv : knots) if (kv >= seed.cd0 && kv <= sp.d_max) k2.push_back(kv);
        std::sort(k2.begin(), k2.end());
        k2.erase(std::unique(k2.begin(), k2.end()), k2.end());
        std::vector<DTask> d_stack;
        for (size_t j = 0; j + 1 < k2.size(); ++j) {
            int init_mt = (k2[j] >= 0.48) ? 2400 : ((k2[j] >= 0.42) ? 1000 : 400);
            d_stack.push_back({seed.qa, seed.qb, k2[j], k2[j + 1], init_mt});
        }
        while (!d_stack.empty()) {
            auto dt = d_stack.back(); d_stack.pop_back();
            double min_floor = 1e-7;
            bool force_two_lvl = (sp.alpha < 0.75 && dt.x1 > 1.605 && dt.y0 >= 0.39 && dt.y1 < 0.499);
            int sub_peel = 0;
            double lb = -1e9;
            if (force_two_lvl) {
                if ((dt.y1 - dt.y0) <= 0.012 && (dt.x1 - dt.x0) <= 0.004) {
                    int peel_mt = (dt.y0 >= 0.494) ? 14000 : ((dt.y0 >= 0.48) ? 4000 : 1600);
                    lb = certify_two_level_box(sp.alpha, Iv(dt.x0, dt.x1), Iv(dt.y0, dt.y1), min_floor, peel_mt, &sub_peel);
                }
            } else {
                lb = certify_bulk_cpp(sp.alpha, Iv(dt.x0, dt.x1), Iv(dt.y0, dt.y1), dt.mt);
            }
            if (lb > min_floor) {
                k_boxes += (sub_peel > 0 ? sub_peel : 1);
                k_min_lb = std::min(k_min_lb, lb);
            } else if (force_two_lvl) {
                if ((dt.y1 - dt.y0) > 0.00015 && ((dt.y1 - dt.y0) >= (dt.x1 - dt.x0) * 0.5 || (dt.x1 - dt.x0) <= 0.0005)) {
                    double ym = 0.5 * (dt.y0 + dt.y1);
                    d_stack.push_back({dt.x0, dt.x1, ym, dt.y1, dt.mt});
                    d_stack.push_back({dt.x0, dt.x1, dt.y0, ym, dt.mt});
                } else if ((dt.x1 - dt.x0) > 0.0002) {
                    double xm = 0.5 * (dt.x0 + dt.x1);
                    d_stack.push_back({xm, dt.x1, dt.y0, dt.y1, dt.mt});
                    d_stack.push_back({dt.x0, xm, dt.y0, dt.y1, dt.mt});
                } else {
                    std::cerr << "FAILED 2-lvl box a=" << sp.alpha << " p=[" << dt.x0 << "," << dt.x1
                              << "] d=[" << dt.y0 << "," << dt.y1 << "] lb=" << lb << "\n";
                    std::exit(1);
                }
            } else {
                // Near d=0.5, scale width by (0.5 - y0) and raise mt early so we don't over-bisect!
                double dist_edge = std::max(1e-4, std::min(dt.y0, 0.5 - dt.y1));
                double rel_d = (dt.y1 - dt.y0) / (dist_edge + 0.01);
                double rel_p = (dt.x1 - dt.x0) * 8.0;
                int target_mt = (dt.y0 >= 0.4994) ? 32768 : ((dt.y0 >= 0.49) ? 16000 : ((dt.y0 >= 0.44) ? 4000 : 1200));
                if (dt.mt < target_mt && (dt.y1 - dt.y0) < 0.005) {
                    d_stack.push_back({dt.x0, dt.x1, dt.y0, dt.y1, std::min(target_mt, dt.mt * 2)});
                } else if (rel_d >= rel_p && (dt.y1 - dt.y0) > 2e-5) {
                    double ym = 0.5 * (dt.y0 + dt.y1);
                    int nmt = std::min(dt.mt + 200, target_mt);
                    d_stack.push_back({dt.x0, dt.x1, ym, dt.y1, nmt});
                    d_stack.push_back({dt.x0, dt.x1, dt.y0, ym, nmt});
                } else if ((dt.x1 - dt.x0) > 2e-5) {
                    double xm = 0.5 * (dt.x0 + dt.x1);
                    int nmt = std::min(dt.mt + 200, target_mt);
                    d_stack.push_back({xm, dt.x1, dt.y0, dt.y1, nmt});
                    d_stack.push_back({dt.x0, xm, dt.y0, dt.y1, nmt});
                } else if (dt.mt < 65536) {
                    d_stack.push_back({dt.x0, dt.x1, dt.y0, dt.y1, dt.mt * 2});
                } else if ((dt.y1 - dt.y0) > 2e-6) {
                    double ym = 0.5 * (dt.y0 + dt.y1);
                    d_stack.push_back({dt.x0, dt.x1, ym, dt.y1, dt.mt});
                    d_stack.push_back({dt.x0, dt.x1, dt.y0, ym, dt.mt});
                } else {
                    std::cerr << "FAILED box a=" << sp.alpha << " p=[" << dt.x0 << "," << dt.x1
                              << "] d=[" << dt.y0 << "," << dt.y1 << "] mt=" << dt.mt << " lb=" << lb << "\n";
                    std::exit(1);
                }
            }
        }
    }
    return {sp.alpha, sp.pa, sp.pb, sp.d_max, b_boxes, k_boxes, b_min_lb, k_min_lb};
}

int main() {
    // Hardware FE_UPWARD + Zero-libm Taylor Transcendentals Self-Test!
    std::fesetround(FE_UPWARD);
    volatile double one = 1.0, eps = 1e-16;
    volatile double up = one + eps;
    volatile double dn = -((-one) + (-eps));
    assert(up > 1.0 && dn == 1.0 && "Hardware FE_UPWARD directed rounding check FAILED!");
    {
        Iv s2 = iv_sqrt(Iv(2.0));
        Iv s2sq = s2 * s2;
        assert(s2sq.lo <= 2.0 && 2.0 <= s2sq.hi && (s2.hi - s2.lo) < 1e-14);
        Iv e0 = iv_exp(Iv(0.0));
        assert(e0.lo <= 1.0 && 1.0 <= e0.hi);
        Iv el2 = iv_exp(LN2_IV);
        assert(el2.lo <= 2.0 && 2.0 <= el2.hi && (el2.hi - el2.lo) < 1e-13);
        Iv l2 = iv_log(Iv(2.0));
        assert(l2.lo <= LN2_IV.hi && LN2_IV.lo <= l2.hi && (l2.hi - l2.lo) < 1e-13);
        Iv l1 = iv_log(Iv(1.0));
        assert(l1.lo <= 0.0 && 0.0 <= l1.hi);
        Iv pi_check = Iv(4.0) * iv_atan(Iv(1.0));
        assert(pi_check.lo <= PI_IV.hi && PI_IV.lo <= pi_check.hi && (pi_check.hi - pi_check.lo) < 1e-13);
        Iv a_inv = iv_atan(Iv(2.0)) + iv_atan(Iv(0.5));
        assert(a_inv.lo <= HALF_PI_IV.hi && HALF_PI_IV.lo <= a_inv.hi);
        for (double ang : {0.0, 0.5, 1.23456, 3.0, 10.0, -4.7, 123.456}) {
            auto sc = iv_sincos_pt(ang);
            Iv pyth = iv_sqr(sc.first) + iv_sqr(sc.second);
            assert(pyth.lo <= 1.0 && 1.0 <= pyth.hi && (pyth.hi - pyth.lo) < 1e-12);
        }
        Iv c60 = iv_cos_pt(PI_IV.lo / 3.0);
        assert(c60.lo <= 0.5 && 0.5 <= c60.hi);
        Iv s30 = iv_sin_pt(PI_IV.lo / 6.0);
        assert(s30.lo <= 0.5 && 0.5 <= s30.hi);
        Iv p8 = iv_pow(Iv(2.0), Iv(3.0));
        assert(p8.lo <= 8.0 && 8.0 <= p8.hi && (p8.hi - p8.lo) < 1e-12);
    }
    std::cout << "Hardware IEEE-754 FE_UPWARD + Zero-libm Taylor self-test PASSED!\n" << std::flush;

    std::vector<SliceSpec> specs = {
        // Schedule the heaviest near-critical slices FIRST for optimal 12-core OpenMP load balancing!
        // alpha = 0.5: top zero-gap slices up to p*_hi(1/2) = 1.6307344257343 (8-way parallelized!)
        {0.5, 1.63067, 1.6307344257343, 0.005, 0.4965},
        {0.5, 1.63060, 1.63067, 0.005, 0.4965},
        {0.5, 1.63050, 1.63060, 0.005, 0.4965},
        {0.5, 1.63040, 1.63050, 0.005, 0.4965},
        {0.5, 1.63030, 1.63040, 0.005, 0.4965},
        {0.5, 1.63020, 1.63030, 0.005, 0.4965},
        {0.5, 1.63010, 1.63020, 0.005, 0.4965},
        {0.5, 1.63000, 1.63010, 0.005, 0.4965},
        {0.5, 1.62960, 1.63000, 0.005, 0.4965},
        {0.5, 1.62920, 1.62960, 0.005, 0.4965},
        {0.5, 1.62800, 1.62920, 0.005, 0.4965},
        {0.5, 1.62600, 1.62800, 0.005, 0.4965},
        {0.5, 1.62400, 1.62600, 0.005, 0.4965},
        {0.5, 1.62100, 1.62400, 0.005, 0.4965},
        {0.5, 1.61800, 1.62100, 0.005, 0.4965},
        {0.5, 1.60500, 1.61800, 0.005, 0.4980},
        {0.5, 1.59500, 1.61000, 0.005, 0.5},
        {0.5, 1.58000, 1.59500, 0.005, 0.5},
        {0.5, 1.54000, 1.58000, 0.005, 0.5},
        {0.5, 1.48000, 1.54000, 0.005, 0.5},
        {0.5, 1.39000, 1.48000, 0.01, 0.5},
        // alpha = 0.5: negative-p extension [-0.25, 0.01]
        {0.5, -0.25, -0.18, 0.02, 0.5},
        {0.5, -0.18, -0.11, 0.02, 0.5},
        {0.5, -0.11,  0.01, 0.02, 0.5},
        // alpha = 2.0: [1.59, p*_hi(2)] (strictly overlaps Cert 2 [.., 1.60] -> ZERO GAP!)
        {2.0, 1.71468, 1.7147079295876, 0.005, 0.4998},
        {2.0, 1.71464, 1.71468, 0.005, 0.4998},
        {2.0, 1.71458, 1.71464, 0.005, 0.4998},
        {2.0, 1.71450, 1.71458, 0.005, 0.4998},
        {2.0, 1.71420, 1.71450, 0.005, 0.4998},
        {2.0, 1.71360, 1.71420, 0.005, 0.4998},
        {2.0, 1.71250, 1.71360, 0.005, 0.4998},
        {2.0, 1.71000, 1.71250, 0.005, 0.4998},
        {2.0, 1.70500, 1.71000, 0.005, 0.4999},
        {2.0, 1.70000, 1.70500, 0.005, 0.4999},
        {2.0, 1.69000, 1.70000, 0.005, 0.5},
        {2.0, 1.66000, 1.69000, 0.005, 0.5},
        {2.0, 1.59000, 1.66000, 0.01, 0.5},
        // alpha = 1.0: [1.54, p*_hi(1)] (strictly overlaps Cert 2 [.., 1.55] -> ZERO GAP!)
        {1.0, 1.68200, 1.6824572084553, 0.005, 0.4995},
        {1.0, 1.68100, 1.68200, 0.005, 0.4995},
        {1.0, 1.67900, 1.68100, 0.005, 0.4995},
        {1.0, 1.67500, 1.67900, 0.005, 0.4995},
        {1.0, 1.67000, 1.67500, 0.005, 0.4995},
        {1.0, 1.66500, 1.67000, 0.005, 0.4995},
        {1.0, 1.64500, 1.66500, 0.005, 0.5},
        {1.0, 1.61000, 1.64500, 0.005, 0.5},
        {1.0, 1.54000, 1.61000, 0.01, 0.5},
    };

    double t_start = omp_get_wtime();
    std::vector<SliceRes> results(specs.size());
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t i = 0; i < specs.size(); ++i) {
        results[i] = certify_slice(specs[i]);
        #pragma omp critical
        {
            std::printf("[%5.2fs] a=%3.1f p=[%.5f, %.5f] d<=%.4f: bnd=%2d (minLB=%+.5f), bulk=%4d (minLB=%+.2e)\n",
                        omp_get_wtime() - t_start, results[i].alpha, results[i].pa, results[i].pb,
                        results[i].d_max, results[i].bnd_boxes, results[i].bnd_min_lb,
                        results[i].bulk_boxes, results[i].bulk_min_lb);
            std::fflush(stdout);
        }
    }

    int tot_bnd = 0, tot_blk = 0;
    double min_bnd = 1e9, min_blk = 1e9;
    for (const auto& r : results) {
        tot_bnd += r.bnd_boxes; tot_blk += r.bulk_boxes;
        min_bnd = std::min(min_bnd, r.bnd_min_lb);
        min_blk = std::min(min_blk, r.bulk_min_lb);
    }
    double elapsed = omp_get_wtime() - t_start;
    std::fesetround(FE_TONEAREST);
    std::printf("ALL %zu CERT-4 SLICES CLOSED IN %.2fs: %d bnd + %d bulk boxes (min_bnd=%+.5f, min_bulk=%+.2e)!\n",
                results.size(), elapsed, tot_bnd, tot_blk, min_bnd, min_blk);

    std::ofstream out("data/cert_4_cpp.json");
    out << std::setprecision(15);
    out << "{\n  \"engine\": \"cpp17-ieee754-FE_UPWARD-zero-libm-taylor\",\n";
    out << "  \"elapsed_s\": " << elapsed << ",\n";
    out << "  \"total_boundary_boxes\": " << tot_bnd << ",\n";
    out << "  \"total_bulk_boxes\": " << tot_blk << ",\n";
    out << "  \"global_min_boundary_lb\": " << min_bnd << ",\n";
    out << "  \"global_min_bulk_lb\": " << min_blk << ",\n";
    out << "  \"slices\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "    {\"alpha\": " << r.alpha << ", \"p_range\": [" << r.pa << ", " << r.pb
            << "], \"d_max\": " << r.d_max << ", \"boundary_boxes\": " << r.bnd_boxes
            << ", \"boundary_min_lb\": " << r.bnd_min_lb << ", \"bulk_boxes\": " << r.bulk_boxes
            << ", \"bulk_min_lb\": " << r.bulk_min_lb << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    return 0;
}
