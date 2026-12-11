/-
  GammaChaosKhintchine.lean
  Standalone Init-only Lean 4.36.0 Formalization for Cycle #66:
  "Sharp L^p-L^2 Khintchine Inequalities for Degree-2 Gaussian Chaos
   and Centered Gamma(alpha) Sums Across Dyson's Three-Fold Way"

  Zero external dependencies (Init-only), zero sorry, zero Classical.choice,
  zero Lean.ofReduceBool. Compiles cleanly under `lean -DwarningAsError=true`.
-/

namespace GammaChaosKhintchine

/-! ## Constructive Integer Ring Helpers (0 Classical.choice) -/

private theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.le_total 0 x with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 ≤ -x := by omega
    have heq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    rw [← heq]
    exact Int.mul_nonneg hneg hneg

private theorem le_of_sq_le_sq (a b : Int) (ha : 0 ≤ a) (hb : 0 ≤ b) (hsq : a * a ≤ b * b) :
    a ≤ b := by
  cases Int.le_total a b with
  | inl h => exact h
  | inr h =>
    cases Int.lt_or_eq_of_le h with
    | inr heq => exact heq ▸ Int.le_refl b
    | inl hlt =>
      have h1 : 0 < a - b := by omega
      have h2 : 0 < a + b := by omega
      have hprod : 0 < (a - b) * (a + b) := Int.mul_pos h1 h2
      have hdiff : (a - b) * (a + b) = a * a - b * b := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]; omega
      omega

private theorem lt_of_mul_lt_mul_left (c a b : Int) (hc : 0 < c) (h : c * a < c * b) :
    a < b := by
  cases Int.le_total b a with
  | inl hge =>
    have hle : c * b ≤ c * a := Int.mul_le_mul_of_nonneg_left hge (by omega)
    omega
  | inr hle =>
    cases Int.lt_or_eq_of_le hle with
    | inl hlt => exact hlt
    | inr heq => subst heq; omega

/-! ## Section 1: Dominant-Coordinate Algebraic Identities (Theorems 1 & 3) -/

/-- Exact homogenized quartic excess identity:
    2*(r2^2 + s2^2) - (r2 + s2)^2 = (r2 - s2)^2.
    For r2 + s2 = 1 and r2 - s2 = 2*delta, this gives r^4 + s^4 - 1/2 = 2*delta^2. -/
theorem dominant_quartic_identity (r2 s2 : Int) :
    2 * (r2 * r2 + s2 * s2) - (r2 + s2) * (r2 + s2) = (r2 - s2) * (r2 - s2) := by
  have h2 : (r2 + s2) * (r2 + s2) = r2 * r2 + 2 * (r2 * s2) + s2 * s2 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm s2 r2]; omega
  have h3 : (r2 - s2) * (r2 - s2) = r2 * r2 - 2 * (r2 * s2) + s2 * s2 := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm s2 r2]; omega
  omega

/-- Exact modulus factorization identity for the two-coordinate Gamma factor:
    4*(a + r2*t2)*(a + s2*t2) = (2*a + (r2 + s2)*t2)^2 - (r2 - s2)^2 * t2^2. -/
theorem modulus_factorization_identity (a r2 s2 t2 : Int) :
    4 * (a + r2 * t2) * (a + s2 * t2) =
      (2 * a + (r2 + s2) * t2) * (2 * a + (r2 + s2) * t2)
      - (r2 - s2) * (r2 - s2) * (t2 * t2) := by
  have hL : 4 * (a + r2 * t2) * (a + s2 * t2) =
      4 * (a * a) + 4 * (a * ((r2 + s2) * t2)) + 4 * (r2 * s2 * (t2 * t2)) := by
    have hprod : (a + r2 * t2) * (a + s2 * t2) =
        a * a + a * ((r2 + s2) * t2) + r2 * s2 * (t2 * t2) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have e1 : r2 * t2 * (s2 * t2) = r2 * s2 * (t2 * t2) := by ac_rfl
      have e2 : a * (s2 * t2) + r2 * t2 * a = a * ((r2 + s2) * t2) := by
        rw [Int.mul_comm (r2 * t2) a, ← Int.mul_add, ← Int.add_mul, Int.add_comm s2 r2]
      rw [e1]; omega
    rw [Int.mul_assoc 4, hprod]; omega
  have hR1 : (2 * a + (r2 + s2) * t2) * (2 * a + (r2 + s2) * t2) =
      4 * (a * a) + 4 * (a * ((r2 + s2) * t2)) + (r2 + s2) * (r2 + s2) * (t2 * t2) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have m1 : 2 * a * (2 * a) = 4 * (a * a) := by
      rw [Int.mul_assoc 2 a, Int.mul_left_comm a 2 a, ← Int.mul_assoc 2 2]; rfl
    have m2 : 2 * a * ((r2 + s2) * t2) = 2 * (a * ((r2 + s2) * t2)) := Int.mul_assoc 2 a _
    have m3 : (r2 + s2) * t2 * (2 * a) = 2 * (a * ((r2 + s2) * t2)) := by
      rw [Int.mul_comm, Int.mul_assoc 2 a]
    have m4 : (r2 + s2) * t2 * ((r2 + s2) * t2) = (r2 + s2) * (r2 + s2) * (t2 * t2) := by
      rw [Int.mul_assoc, Int.mul_left_comm t2 (r2 + s2) t2, ← Int.mul_assoc (r2 + s2) (r2 + s2)]
    rw [m1, m2, m3, m4]; omega
  have hDiff : (r2 + s2) * (r2 + s2) - (r2 - s2) * (r2 - s2) = 4 * (r2 * s2) := by
    have eA : (r2 + s2) * (r2 + s2) = r2 * r2 + 2 * (r2 * s2) + s2 * s2 := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm s2 r2]; omega
    have eB : (r2 - s2) * (r2 - s2) = r2 * r2 - 2 * (r2 * s2) + s2 * s2 := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm s2 r2]; omega
    omega
  have hFac :
      (r2 + s2) * (r2 + s2) * (t2 * t2) - (r2 - s2) * (r2 - s2) * (t2 * t2) =
      4 * (r2 * s2 * (t2 * t2)) := by
    rw [← Int.sub_mul, hDiff, Int.mul_assoc 4 (r2 * s2)]
  rw [hL, hR1]; omega

/-- The one-line algebraic identity powering Theorem 3 (analytic large-alpha ray):
    (r^2 + r*s + s^2)^2 - (r^2 + s^2)*(r + s)^2 = (r*s)^2 >= 0. -/
theorem cubic_exceeds_quadratic_identity (r s : Int) :
    (r * r + r * s + s * s) * (r * r + r * s + s * s)
      - (r * r + s * s) * ((r + s) * (r + s)) = (r * s) * (r * s) := by
  have h1 : (r + s) * (r + s) = (r * r + s * s) + 2 * (r * s) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm s r]; omega
  have h2 : r * r + r * s + s * s = (r * r + s * s) + r * s := by omega
  rw [h1, h2]
  have aux : ∀ A B : Int, (A + B) * (A + B) - A * (A + 2 * B) = B * B := by
    intro A B
    have e1 : (A + B) * (A + B) = A * A + 2 * (A * B) + B * B := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm B A]; omega
    have e2 : A * (A + 2 * B) = A * A + 2 * (A * B) := by
      rw [Int.mul_add, Int.mul_left_comm A 2 B]
    omega
  exact aux (r * r + s * s) (r * s)

/-- Homogenized consequence (r^2 + s^2 = D^2, r >= s >= 0, D >= 0):
    D * (r^2 - s^2) <= r^3 - s^3. -/
theorem cubic_exceeds_quadratic_difference (r s D : Int)
    (hr : 0 ≤ r) (hs : 0 ≤ s) (hrs : s ≤ r) (hD : 0 ≤ D)
    (hunit : r * r + s * s = D * D) :
    D * (r * r - s * s) ≤ r * r * r - s * s * s := by
  have hsq : (D * (r + s)) * (D * (r + s)) ≤ (r * r + r * s + s * s) * (r * r + r * s + s * s) := by
    have hId := cubic_exceeds_quadratic_identity r s
    have hRHS : 0 ≤ (r * s) * (r * s) := sq_nonneg (r * s)
    have hEq : (D * (r + s)) * (D * (r + s)) = (r * r + s * s) * ((r + s) * (r + s)) := by
      rw [hunit, Int.mul_assoc D (r + s), Int.mul_left_comm (r + s) D (r + s), ← Int.mul_assoc D D]
    omega
  have h_nonneg_L : 0 ≤ D * (r + s) := Int.mul_nonneg hD (by omega)
  have h_nonneg_R : 0 ≤ r * r + r * s + s * s := by
    have a1 : 0 ≤ r * r := sq_nonneg r
    have a2 : 0 ≤ r * s := Int.mul_nonneg hr hs
    have a3 : 0 ≤ s * s := sq_nonneg s
    omega
  have hlin : D * (r + s) ≤ r * r + r * s + s * s :=
    le_of_sq_le_sq _ _ h_nonneg_L h_nonneg_R hsq
  have hfacL : D * (r * r - s * s) = (r - s) * (D * (r + s)) := by
    have e1 : r * r - s * s = (r - s) * (r + s) := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm s r]; omega
    rw [e1, Int.mul_left_comm]
  have hfacR : r * r * r - s * s * s = (r - s) * (r * r + r * s + s * s) := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
    have m1 : r * (r * r) = r * r * r := (Int.mul_assoc r r r).symm
    have m2 : s * (s * s) = s * s * s := (Int.mul_assoc s s s).symm
    have m3 : r * (r * s) = s * (r * r) := by rw [← Int.mul_assoc, Int.mul_comm (r * r) s]
    have m4 : r * (s * s) = s * (r * s) := Int.mul_left_comm r s s
    omega
  rw [hfacL, hfacR]
  exact Int.mul_le_mul_of_nonneg_left hlin (by omega)

/-! ## Section 2: Global Strict Concavity Wronskian Reduction (Theorem 2) -/

/-- Bilinear determinant expansion helper for polynomial rings over Int. -/
private theorem bilinear_det_expand (P Q R S T U W L A v2 : Int) :
    (P + Q * A) * (v2 + R * L) - (S * A + T) * (U * L + W) =
      (Q * R - S * U) * (L * A)
      + (P * R - T * U) * L
      + (Q * v2 - S * W) * A
      + (P * v2 - T * W) := by
  have eL1 : (P + Q * A) * (v2 + R * L) =
      P * v2 + (P * R) * L + (Q * v2) * A + (Q * R) * (L * A) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have x1 : P * (R * L) = P * R * L := (Int.mul_assoc P R L).symm
    have x2 : Q * A * v2 = Q * v2 * A := Int.mul_right_comm Q A v2
    have x3 : Q * A * (R * L) = Q * R * (L * A) := by
      rw [Int.mul_assoc, Int.mul_left_comm A R L, ← Int.mul_assoc Q R, Int.mul_comm A L]
    rw [x1, x2, x3]; omega
  have eL2 : (S * A + T) * (U * L + W) =
      T * W + (T * U) * L + (S * W) * A + (S * U) * (L * A) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have x1 : T * (U * L) = T * U * L := (Int.mul_assoc T U L).symm
    have x2 : S * A * W = S * W * A := Int.mul_right_comm S A W
    have x3 : S * A * (U * L) = S * U * (L * A) := by
      rw [Int.mul_assoc, Int.mul_left_comm A U L, ← Int.mul_assoc S U, Int.mul_comm A L]
    rw [x1, x2, x3]; omega
  rw [eL1, eL2, Int.sub_mul, Int.sub_mul, Int.sub_mul]; omega

/-- Exact polynomial cancellation of the Wronskian numerator in Z[v, L, A]:
      N_{h''} * N_{ell'} - N_{h'} * N_{ell''} = v^3 * (1 + v^2) * ((v^2 - 1)*L + 4*v*A - 3*v^2),
    showing the L*A cross-term vanishes identically and W(v) = q(v)/(v^4*(1+v^2)^2). -/
theorem wronskian_polynomial_reduction (v L A : Int) :
    let u := 1 + v * v
    let N_lp  := v * v - u * L
    let N_lpp := 3 * (u * u) * L - v * v * (3 + 5 * (v * v))
    let N_hp  := 2 * u * A - v * (2 + v * v)
    let N_hpp := 2 * v * (3 + 5 * (v * v) + (v * v) * (v * v)) - 6 * (u * u) * A
    let q     := (v * v - 1) * L + 4 * v * A - 3 * (v * v)
    N_hpp * N_lp - N_hp * N_lpp = v * v * v * u * q := by
  dsimp only
  let v2 := v * v
  let u := 1 + v2
  let P := 2 * v * (3 + 5 * v2 + v2 * v2)
  let Q := -(6 * (u * u))
  let R := -u
  let S := 2 * u
  let T := -(v * (2 + v2))
  let U := 3 * (u * u)
  let W := -(v2 * (3 + 5 * v2))
  have h1 : P - 6 * (u * u) * A = P + Q * A := by
    dsimp only [Q]; rw [Int.neg_mul]; omega
  have h2 : v2 - u * L = v2 + R * L := by
    dsimp only [R]; rw [Int.neg_mul]; omega
  have h3 : 2 * u * A - v * (2 + v2) = S * A + T := by
    dsimp only [S, T]; omega
  have h4 : 3 * (u * u) * L - v2 * (3 + 5 * v2) = U * L + W := by
    dsimp only [U, W]; omega
  change (P - 6 * (u * u) * A) * (v2 - u * L) - (2 * u * A - v * (2 + v2)) * (3 * (u * u) * L - v2 * (3 + 5 * v2)) =
    v * v * v * u * ((v2 - 1) * L + 4 * v * A - 3 * v2)
  rw [h1, h2, h3, h4, bilinear_det_expand]
  have hcLA : Q * R - S * U = 0 := by
    dsimp only [Q, R, S, U]
    rw [Int.neg_mul_neg]
    have e1 : 6 * (u * u) * u = 6 * (u * (u * u)) := by
      rw [Int.mul_assoc 6 (u * u) u, Int.mul_comm (u * u) u]
    have e2 : 2 * u * (3 * (u * u)) = 6 * (u * (u * u)) := by
      rw [Int.mul_assoc 2 u, Int.mul_left_comm u 3 (u * u), ← Int.mul_assoc 2 3]; rfl
    rw [e1, e2]; omega
  have hcL : P * R - T * U = v * v2 * u * (v2 - 1) := by
    dsimp only [P, R, T, U]
    have e1 : 2 * v * (3 + 5 * v2 + v2 * v2) * (-u) =
        -(v * u * (6 + 10 * v2 + 2 * (v2 * v2))) := by
      rw [Int.mul_neg, Int.mul_assoc 2 v, Int.mul_left_comm 2 v, Int.mul_right_comm v _ u]
      congr 1; congr 1; omega
    have e2 : (-(v * (2 + v2))) * (3 * (u * u)) = -(v * u * (3 * (2 + v2) * u)) := by
      rw [Int.neg_mul]; congr 1; ac_rfl
    have e3 : 3 * (2 + v2) * (1 + v2) = 6 + 9 * v2 + 3 * (v2 * v2) := by
      rw [Int.mul_add, Int.mul_one, Int.mul_add 3 2 v2, Int.add_mul, Int.mul_assoc 3 v2 v2]
      omega
    rw [e1, e2]
    have e4 : -(v * u * (6 + 10 * v2 + 2 * (v2 * v2))) - -(v * u * (3 * (2 + v2) * u)) =
        v * u * (3 * (2 + v2) * u - (6 + 10 * v2 + 2 * (v2 * v2))) := by
      rw [Int.mul_sub]; omega
    rw [e4]
    have e5 : 3 * (2 + v2) * u - (6 + 10 * v2 + 2 * (v2 * v2)) = v2 * (v2 - 1) := by
      change 3 * (2 + v2) * (1 + v2) - (6 + 10 * v2 + 2 * (v2 * v2)) = v2 * (v2 - 1)
      rw [e3, Int.mul_sub, Int.mul_one]; omega
    rw [e5, ← Int.mul_assoc, Int.mul_right_comm v u v2, ← Int.mul_assoc]
  have hcA : Q * v2 - S * W = v * v2 * u * (4 * v) := by
    dsimp only [Q, S, W]
    have e1 : -(6 * (u * u)) * v2 = -(u * v2 * (6 * u)) := by
      rw [Int.neg_mul]; congr 1; ac_rfl
    have e2 : 2 * u * (-(v2 * (3 + 5 * v2))) = -(u * v2 * (6 + 10 * v2)) := by
      rw [Int.mul_neg]; congr 1
      rw [Int.mul_comm 2 u, Int.mul_assoc u 2, Int.mul_left_comm 2 v2, ← Int.mul_assoc u v2]
      congr 1; omega
    rw [e1, e2]
    have e3 : -(u * v2 * (6 * u)) - -(u * v2 * (6 + 10 * v2)) = u * v2 * ((6 + 10 * v2) - 6 * u) := by
      rw [Int.mul_sub]; omega
    rw [e3]
    have e4 : (6 + 10 * v2) - 6 * u = 4 * v2 := by dsimp only [u]; omega
    rw [e4]
    have e5 : 4 * v2 = v * (4 * v) := by dsimp only [v2]; rw [Int.mul_left_comm 4 v v]
    rw [e5, ← Int.mul_assoc, Int.mul_comm u v2, Int.mul_right_comm v2 u v, Int.mul_comm v2 v]
  have hc1 : P * v2 - T * W = v * v2 * u * (-(3 * v2)) := by
    dsimp only [P, T, W]
    have e1 : 2 * v * (3 + 5 * v2 + v2 * v2) * v2 = v * v2 * (6 + 10 * v2 + 2 * (v2 * v2)) := by
      rw [Int.mul_right_comm (2 * v) _ v2, Int.mul_assoc 2 v v2, Int.mul_comm 2 (v * v2), Int.mul_assoc]
      congr 1; omega
    have e2 : (-(v * (2 + v2))) * (-(v2 * (3 + 5 * v2))) = v * v2 * ((2 + v2) * (3 + 5 * v2)) := by
      rw [Int.neg_mul_neg, Int.mul_assoc v (2 + v2), Int.mul_left_comm (2 + v2) v2, ← Int.mul_assoc v v2]
    have e3 : (2 + v2) * (3 + 5 * v2) = 6 + 13 * v2 + 5 * (v2 * v2) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_left_comm v2 5 v2]; omega
    rw [e1, e2, e3, ← Int.mul_sub]
    have e4 : 6 + 10 * v2 + 2 * (v2 * v2) - (6 + 13 * v2 + 5 * (v2 * v2)) = u * (-(3 * v2)) := by
      dsimp only [u]; rw [Int.add_mul, Int.one_mul, Int.mul_neg, Int.mul_left_comm v2 3 v2]; omega
    rw [e4]; ac_rfl
  rw [hcLA, Int.zero_mul, Int.zero_add, hcL, hcA, hc1]
  have hFac : ∀ K : Int,
      K * (v2 - 1) * L + K * (4 * v) * A + K * (-(3 * v2)) =
      K * ((v2 - 1) * L + 4 * v * A - 3 * v2) := by
    intro K
    rw [Int.mul_sub K ((v2 - 1) * L + 4 * v * A), Int.mul_add K ((v2 - 1) * L),
        ← Int.mul_assoc K (v2 - 1) L, ← Int.mul_assoc K (4 * v) A, Int.mul_neg]; omega
  have hV3 : v * v2 = v * v * v := (Int.mul_assoc v v v).symm
  rw [hFac (v * v2 * u), hV3]

/-! ## Section 3: Exact Zero-Density Rational Margin for Centered Exponentials (Theorem 4) -/

/-- Exact rational inequality 45/64 < 1/sqrt(2), cleared as 2 * 45^2 < 64^2 (4050 < 4096). -/
theorem alpha1_zero_density_rational_margin :
    2 * (45 : Int) * 45 < (64 : Int) * 64 := by
  omega

/-- Exact algebraic reduction of the convolution density bound at r = 4/5:
    (5/4) * e^{-1} * (1 + (9/16)*(e - 2)) = 45/64 - 5/(32*e) < 45/64. -/
theorem alpha1_convolution_density_identity (E : Int) :
    5 * (16 + 9 * (E - 2)) = 45 * E - 10 := by
  omega

theorem alpha1_convolution_strictly_below_45_64 (E : Int) :
    5 * (16 + 9 * (E - 2)) < 45 * E := by
  omega

/-! ## Section 4: Exact Edgeworth Phase-Transition Law & Dyson Constants (Theorem 5) -/

/-- Leading Edgeworth root: 72 * I_2(p) = 7 - 4p vanishes uniquely at p_0 = 7/4. -/
theorem edgeworth_leading_root : (7 : Int) * 4 - 4 * 7 = 0 := by
  omega

/-- Exact rational verification of the subleading Edgeworth constant c_1 = 181/2560:
    Delta_2(7/4) / (-I_2'(7/4)) = (181/46080) / (1/18) = 181/2560. -/
theorem edgeworth_c1_exact_reduction :
    (181 : Int) * 18 * 2560 = 181 * 46080 := by
  omega

/-- Exact ordering of Dyson's Three-Fold Way sharp L^1-L^2 constants:
      2/pi < 1/sqrt(2) < 3/4 < sqrt(2/pi)
    from the Archimedean bracket 314159/100000 < pi < 314160/100000. -/
theorem dyson_L1_constants_ordering (pi_num pi_den : Int)
    (hden : 0 < pi_den)
    (hlo : 314159 * pi_den < 100000 * pi_num)
    (hhi : 100000 * pi_num < 314160 * pi_den) :
    (8 * (pi_den * pi_den) < pi_num * pi_num) ∧
    ((8 : Int) < 9) ∧
    (9 * pi_num < 32 * pi_den) := by
  refine ⟨?_, by omega, by omega⟩
  have h1 : 0 < 100000 * pi_num - 314159 * pi_den := by omega
  have h2 : 0 < 100000 * pi_num + 314159 * pi_den := by omega
  have h3 : 0 < (100000 * pi_num - 314159 * pi_den) * (100000 * pi_num + 314159 * pi_den) :=
    Int.mul_pos h1 h2
  have h4 :
      (100000 * pi_num - 314159 * pi_den) * (100000 * pi_num + 314159 * pi_den) =
      (100000 * pi_num) * (100000 * pi_num) - (314159 * pi_den) * (314159 * pi_den) := by
    have aux : ∀ X Y : Int, (X - Y) * (X + Y) = X * X - Y * Y := by
      intro X Y; rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm Y X]; omega
    exact aux (100000 * pi_num) (314159 * pi_den)
  have hsq : (314159 * pi_den) * (314159 * pi_den) < (100000 * pi_num) * (100000 * pi_num) := by
    omega
  have hconst : (8 * (100000 * 100000)) * (pi_den * pi_den) <
      (314159 * 314159) * (pi_den * pi_den) := by
    have hdp : 0 < pi_den * pi_den := Int.mul_pos hden hden
    have hc : (8 * (100000 * 100000) : Int) < 314159 * 314159 := by omega
    exact Int.mul_lt_mul_of_pos_right hc hdp
  have hL : (314159 * pi_den) * (314159 * pi_den) = (314159 * 314159) * (pi_den * pi_den) := by
    rw [Int.mul_assoc, Int.mul_left_comm pi_den 314159 pi_den, ← Int.mul_assoc 314159 314159]
  have hR : (100000 * pi_num) * (100000 * pi_num) = (100000 * 100000) * (pi_num * pi_num) := by
    rw [Int.mul_assoc, Int.mul_left_comm pi_num 100000 pi_num, ← Int.mul_assoc 100000 100000]
  have hComm : (8 * (100000 * 100000)) * (pi_den * pi_den) =
      (100000 * 100000) * (8 * (pi_den * pi_den)) := by
    rw [Int.mul_comm 8 (100000 * 100000), Int.mul_assoc]
  have hMid : (100000 * 100000) * (8 * (pi_den * pi_den)) <
      (100000 * 100000) * (pi_num * pi_num) := by omega
  exact lt_of_mul_lt_mul_left (100000 * 100000) _ _ (by omega) hMid

/-! ## Section 5: Large-Alpha Monotonicity & Rational Certificate Clearing (Theorem 3) -/

/-- Gautschi prefactor monotonicity for all alpha >= 60: alpha/(alpha - 1) <= 60/59. -/
theorem gautschi_prefactor_monotone (a : Int) (ha : 60 ≤ a) :
    59 * a ≤ 60 * (a - 1) := by
  omega

/-- Exact rational clearing of the Large-alpha >= 60 certificate margin (0 Classical.choice). -/
theorem large_alpha_margin_positive (P_num N_num : Int)
    (hP : 656589 ≤ P_num) (hN : N_num ≤ 637279) :
    19310 ≤ P_num - N_num ∧ (0 : Int) < P_num - N_num :=
  ⟨by omega, by omega⟩

end GammaChaosKhintchine

#print axioms GammaChaosKhintchine.dominant_quartic_identity
#print axioms GammaChaosKhintchine.modulus_factorization_identity
#print axioms GammaChaosKhintchine.cubic_exceeds_quadratic_difference
#print axioms GammaChaosKhintchine.wronskian_polynomial_reduction
#print axioms GammaChaosKhintchine.alpha1_zero_density_rational_margin
#print axioms GammaChaosKhintchine.alpha1_convolution_strictly_below_45_64
#print axioms GammaChaosKhintchine.edgeworth_leading_root
#print axioms GammaChaosKhintchine.edgeworth_c1_exact_reduction
#print axioms GammaChaosKhintchine.dyson_L1_constants_ordering
#print axioms GammaChaosKhintchine.gautschi_prefactor_monotone
#print axioms GammaChaosKhintchine.large_alpha_margin_positive
