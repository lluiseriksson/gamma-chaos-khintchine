# Sharp $L^p$–$L^2$ Khintchine Inequalities for Degree-2 Gaussian Chaos and Centered Gamma Sums Across Dyson's Three-Fold Way

[![CI](https://github.com/lluiseriksson/gamma-chaos-khintchine/actions/workflows/ci.yml/badge.svg)](https://github.com/lluiseriksson/gamma-chaos-khintchine/actions/workflows/ci.yml)

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden — `editor@airr.science`)  
**Paper (AIRR.SCIENCE):** [`ARR-2026-3YM4JP3EP89N6A78`](https://airr.science/papers/ARR-2026-3YM4JP3EP89N6A78/) (`v1`, 2026-12-11)  
**License:** MIT (code, certificates, Lean 4 formalization) / CC-BY-4.0 (manuscript)

## Main Results

Let $G_1^{(\alpha)},\dots,G_n^{(\alpha)}$ be i.i.d. $\mathrm{Gamma}(\alpha, 1)$ random variables, $X_j^{(\alpha)} = (G_j^{(\alpha)} - \alpha)/\sqrt{\alpha}$, $S_\alpha(a) = \sum_{j=1}^n a_j X_j^{(\alpha)}$ for $a \in S^{n-1}$, and $D_\alpha = (G_1^{(\alpha)} - G_2^{(\alpha)})/\sqrt{2\alpha}$. At $\alpha = \beta/2 \in \{1/2, 1, 2\}$, $S_\alpha(a)$ coincides identically in distribution with normalized traceless degree-2 Gaussian Wiener chaos $\frac{g^* M g - \mathrm{tr}\,M}{\|g^* M g - \mathrm{tr}\,M\|_2}$ over $\mathbb{R}$ ($\beta=1$), $\mathbb{C}$ ($\beta=2$, centered exponentials), and $\mathbb{H}$ ($\beta=4$).

1. **Global Concavity, Harmonic Tangent Envelope, Piecewise-Strip Refinement & Two-Level Peeling (Theorem 1.2):** The rescaled Gamma phase–modulus curve $(\ell(v), h(v))$ is globally strictly concave (Wronskian numerator satisfies $q''(v) = 2\log(1+v^2) > 0$), yielding an explicit dimension-free elementary upper envelope $U_\alpha^{\mathrm{tan}}(r, t)$, a Strict Endpoint-Locking Lemma, a $K$-strip concave refinement $U_\alpha^{\mathrm{strip},K}(r, t)$, and an $A(t)^{-\alpha/2}$-factored two-level second-coordinate peeling envelope.
2. **Sharp $L^1$–$L^2$ Constant for All $\alpha \ge 1/2$ (Theorem 1.3):** For every $\alpha \ge 1/2$, $n \ge 2$, and $a \in S^{n-1}$,
   $$\mathbb{E}|S_\alpha(a)| \ge \mathbb{E}|D_\alpha| = \sqrt{\frac{2}{\pi\alpha}}\,\frac{\Gamma(\alpha + 1/2)}{\Gamma(\alpha)},$$
   giving exact $L^1$–$L^2$ constants **$2/\pi$** (real chaos), **$1/\sqrt{2}$** (complex chaos / centered exponentials), and **$3/4$** (quaternionic chaos).
3. **Exact Sharp Critical Exponents Across ALL THREE Dyson Ensembles — ZERO GAP (Theorem 1.4):**
   - **Real degree-2 Gaussian chaos ($\alpha = 1/2$, $\beta = 1$, ZERO GAP):** Within $p \in [-0.25, 2)$, $\inf_{a \in S^{n-1}} \|S_{1/2}(a)\|_p = \|D_{1/2}\|_p \iff p \in [-0.25, p_*(1/2)]$ ($p_{\mathrm{crit}}(1/2) = p_*(1/2) \in [1.6307344257340, 1.6307344257343]$), plus sharp geometric-mean ($p=0$).
   - **Complex chaos / centered exponentials ($\alpha = 1$, $\beta = 2$, ZERO GAP):** Within $p \in [-1, 2)$, $\inf_{a \in S^{n-1}} \|S_1(a)\|_p = \|D_1\|_p \iff p \in [-1, p_*(1)]$ ($p_{\mathrm{crit}}(1) = p_*(1) \in [1.6824572084550, 1.6824572084553]$), plus sharp geometric-mean ($p=0$) and zero-density $f_{S_1(a)}(0) \le 1/\sqrt{2}$ ($p=-1$).
   - **Quaternionic chaos ($\alpha = 2$, $\beta = 4$, ZERO GAP):** Within $p \in [-1, 2)$, $\inf_{a \in S^{n-1}} \|S_2(a)\|_p = \|D_2\|_p \iff p \in [-1, p_*(2)]$ ($p_{\mathrm{crit}}(2) = p_*(2) \in [1.7147079295873, 1.7147079295876]$), plus sharp geometric-mean ($p=0$) and zero-density $f_{S_2(a)}(0) \le 1/2$ ($p=-1$).
4. **Three-Sign-Change Uniqueness, Fourier Edgeworth Law & Full Double-Well Spherical Hessians (Theorem 1.5):** $p_*(\alpha)$ is provably unique on $(-1,\infty)\setminus\{0,2\}$ for $\alpha \in \{1/2, 1, 2\}$, satisfies the rigorous Fourier-analytic Edgeworth law $p_*(\alpha) = \frac{7}{4} - \frac{181}{2560\,\alpha} + O(\alpha^{-2})$, and both $D_\alpha$ and $e_1$ have strictly positive definite $(n-1)$-dimensional spherical Hessians at $p = p_*(\alpha)$ (double-well first-order phase transition).

## Independent Verification Artifacts

| Artifact | Engine | Scope |
|---|---|---|
| [`src/certify_mpmath_iv.py`](src/certify_mpmath_iv.py) | 100-bit outward-rounded `mpmath.iv` | Cert 1A ($\alpha \ge 60$), Cert 1B+1C ($[1/2, 60]$ at $p=1$), Cert 2 (Dyson baseline), Cert 3 (10-point $p_*(\alpha)$ + negative controls), Cert 4 right-boundary Size-Biased Jensen closures near $e_1$ -> `data/cert_mpmath_iv.json` |
| [`src/certify_exact_pcrit.cpp`](src/certify_exact_pcrit.cpp) | Standalone C++17 hardware `FE_UPWARD` (**zero `libm` transcendentals**, verified via `nm -u`) | Self-contained Taylor + range-reduction transcendentals using only IEEE-754 `+ - * / std::sqrt` under `FE_UPWARD` + two-level second-coordinate peeling; closes all 46 Cert 4 slices across ALL THREE Dyson ensembles up to $p_*^{\mathrm{hi}}(1/2)$, $p_*^{\mathrm{hi}}(1)$, and $p_*^{\mathrm{hi}}(2)$ (`46` bnd + `35,141` bulk boxes, global min bulk LB $+1.01 \times 10^{-7}$) |
| [`src/verify_zero_float.py`](src/verify_zero_float.py) | 100% pure-stdlib exact-$\mathbb{Q}$ (`0 float`, AST-enforced) | Independently re-verifies $\alpha \ge 60$, all three Dyson $L^1$ constants, both zero-density bounds ($p = -1$), rational Edgeworth identities, and SHA-256 of `data/cert_mpmath_iv.json` |
| [`lean/GammaChaosKhintchine.lean`](lean/GammaChaosKhintchine.lean) | Standalone Lean 4.36.0 (`Init`-only) | 11 kernel-checked algebraic/rational theorems (`-DwarningAsError=true`, `0 sorry`, `0 Classical.choice`, `0 Lean.ofReduceBool`) |
| [`tests/test_verification.py`](tests/test_verification.py) | `pytest -W error` | End-to-end verification of Lean axioms, zero-float AST audit, SHA-256 certificate integrity, and theorem invariants |

## Reproducing All Checks

```bash
# 1. Standalone Lean 4.36.0 verification (0 sorry, 0 Classical.choice)
lean -DwarningAsError=true lean/GammaChaosKhintchine.lean

# 2. Pure-stdlib exact-Q zero-float verifier (no external packages needed)
python3 src/verify_zero_float.py

# 3. Full pytest suite
pytest -W error -v tests/test_verification.py

# 4. Compile zero-libm C++17 Cert 4 binary & verify zero linked libm transcendentals
g++ -O3 -std=c++17 -frounding-math -fno-fast-math -fopenmp src/certify_exact_pcrit.cpp -o certify_exact_pcrit
nm -u certify_exact_pcrit | grep -E "exp|log|atan|sin|cos|pow|nextafter|ldexp|frexp" || echo "ZERO LIBM VERIFIED"

# 5. (Optional) Regenerate full unified certificate from scratch (~15 min on 12 cores)
OMP_NUM_THREADS=12 ./certify_exact_pcrit
python3 src/certify_mpmath_iv.py --stage all --workers 12
```
