module

public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic

/-!
# 11D Foliation Lapse & Cholesky SPD Preconditioner (`FoliationPrecond.lean`)

Formalizes the mathematical bridge between 11D Foliation-Preserving Unification
(relativistic foliation lapse `N(g)` and Cholesky SPD metric `P = L Lᵀ`) and
physics-informed optimization geometry (FLASO & metric-preconditioned descent):

1. **Relativistic Foliation Lapse `N(g) = (1 + c ‖g‖²)⁻¹/²`**:
   - For `c > 0`, `0 < N(g) ≤ 1` for all `g`, with `N(g) = 1 ↔ g = 0`.
   - Equivalence with real-power notation: `N(g) = (1 + c ‖g‖²) ^ (-(1/2 : ℝ))`.
   - **Strict Relativistic Speed Limit**: `‖N(g) g‖² < 1 / c` for ALL gradients `g`
     (bounding effective step speed near arbitrarily steep curvature walls).
   - Preserves strict descent direction: `0 < g ⬝ᵥ (N(g) • g)` for `g ≠ 0`.
2. **Cholesky SPD Preconditioner `P = L Lᵀ`**:
   - For ANY invertible real matrix `L` (`IsUnit L` or `L.det ≠ 0`),
     `P = L Lᵀ` is positive definite (`PosDef`) and satisfies `g ⬝ᵥ (P *ᵥ g) > 0`
     for all `g ≠ 0` (guaranteed strict descent direction).
   - Specialization to lower-triangular `L` with strictly positive diagonal entries
     `∀ i, 0 < L i i` (matching the 11D self-supervised metric parameterization).
3. **Combined Foliation-Lapse + Cholesky SPD Bridge**:
   - With metric-norm lapse `N_P(g) = (1 + c ⟨g, P g⟩)⁻¹/²`, the preconditioned
     update `d = N_P(g) • (P *ᵥ g)` is a strict descent direction (`⟨g, d⟩ > 0`)
     and satisfies the strict metric-speed bound `⟨g, N_P(g)² • (P *ᵥ g)⟩ < 1 / c`.
-/

@[expose] public section

namespace CosmicLossGeometry.FoliationPrecond

open Matrix

section Basic

variable {ι : Type*} [Fintype ι]

/-- Squared Euclidean norm `‖g‖² = g ⬝ᵥ g`. -/
def sqNorm (g : ι → ℝ) : ℝ :=
  g ⬝ᵥ g

lemma sqNorm_nonneg (g : ι → ℝ) : 0 ≤ sqNorm g := by
  unfold sqNorm dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (g i)

lemma sqNorm_eq_zero_iff (g : ι → ℝ) : sqNorm g = 0 ↔ g = 0 := by
  constructor
  · intro h
    unfold sqNorm dotProduct at h
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_self_nonneg (g i)).mp h
    funext i
    exact mul_self_eq_zero.mp (hall i (Finset.mem_univ i))
  · rintro rfl
    simp [sqNorm]

lemma sqNorm_pos_of_ne_zero {g : ι → ℝ} (hg : g ≠ 0) : 0 < sqNorm g :=
  lt_of_le_of_ne (sqNorm_nonneg g) (Ne.symm (mt (sqNorm_eq_zero_iff g).mp hg))

/-! ### Part 1: Relativistic Foliation Lapse `N(g) = (1 + c ‖g‖²)⁻¹/²` -/

/-- Relativistic foliation lapse factor `N(g) = (1 + c ‖g‖²)⁻¹/²`. -/
noncomputable def foliationLapse (c : ℝ) (g : ι → ℝ) : ℝ :=
  (Real.sqrt (1 + c * sqNorm g))⁻¹

/-- Real-power characterization: `foliationLapse c g = (1 + c ‖g‖²) ^ (-(1 / 2 : ℝ))`. -/
theorem foliationLapse_eq_rpow {c : ℝ} (hc : 0 ≤ c) (g : ι → ℝ) :
    foliationLapse c g = (1 + c * sqNorm g) ^ (-(1 / 2 : ℝ)) := by
  unfold foliationLapse
  have hpos : 0 ≤ 1 + c * sqNorm g := by
    have := sqNorm_nonneg g
    nlinarith
  rw [Real.rpow_neg hpos, ← Real.sqrt_eq_rpow]

/-- **Theorem 5.1a (Lapse Positivity)**: For `c > 0`, `0 < N(g)` for every gradient `g`. -/
theorem foliationLapse_pos {c : ℝ} (hc : 0 < c) (g : ι → ℝ) :
    0 < foliationLapse c g := by
  unfold foliationLapse
  have hdenom : 0 < 1 + c * sqNorm g := by
    have := sqNorm_nonneg g
    nlinarith
  exact inv_pos.mpr (Real.sqrt_pos.mpr hdenom)

/-- **Theorem 5.1b (Lapse Upper Bound)**: For `c > 0`, `N(g) ≤ 1` for every gradient `g`. -/
theorem foliationLapse_le_one {c : ℝ} (hc : 0 < c) (g : ι → ℝ) :
    foliationLapse c g ≤ 1 := by
  unfold foliationLapse
  have hge : 1 ≤ 1 + c * sqNorm g := by
    have := sqNorm_nonneg g
    nlinarith
  have hsqrt : 1 ≤ Real.sqrt (1 + c * sqNorm g) := by
    simpa using Real.sqrt_le_sqrt hge
  exact inv_le_one_of_one_le₀ hsqrt

/-- Equality `N(g) = 1` holds if and only if `g = 0`. -/
theorem foliationLapse_eq_one_iff {c : ℝ} (hc : 0 < c) (g : ι → ℝ) :
    foliationLapse c g = 1 ↔ g = 0 := by
  constructor
  · intro h
    unfold foliationLapse at h
    have hsqrt : Real.sqrt (1 + c * sqNorm g) = 1 := inv_eq_one.mp h
    have hdenom : 0 ≤ 1 + c * sqNorm g := by
      have := sqNorm_nonneg g
      nlinarith
    have hsq : 1 + c * sqNorm g = 1 := by
      have := congr_arg (· ^ 2) hsqrt
      rwa [Real.sq_sqrt hdenom, one_pow] at this
    have hzero : sqNorm g = 0 := by nlinarith
    exact (sqNorm_eq_zero_iff g).mp hzero
  · rintro rfl
    simp [foliationLapse, sqNorm]

/-- **Theorem 5.1c (Relativistic Step-Speed Limit)**:
For `c > 0`, the foliation-throttled gradient `N(g) • g` strictly obeys the
speed bound `‖N(g) g‖² < 1 / c` regardless of how large `‖g‖` becomes. -/
theorem foliationLapse_step_speed_lt {c : ℝ} (hc : 0 < c) (g : ι → ℝ) :
    sqNorm (foliationLapse c g • g) < 1 / c := by
  have hs : 0 ≤ sqNorm g := sqNorm_nonneg g
  have hdenom : 0 < 1 + c * sqNorm g := by nlinarith
  have hsq : sqNorm (foliationLapse c g • g) = sqNorm g / (1 + c * sqNorm g) := by
    have hsmul : sqNorm (foliationLapse c g • g) = (foliationLapse c g) ^ 2 * sqNorm g := by
      unfold sqNorm
      rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq]
    rw [hsmul]
    unfold foliationLapse
    rw [inv_pow, Real.sq_sqrt hdenom.le, inv_mul_eq_div]
  rw [hsq, div_lt_div_iff₀ hdenom hc]
  nlinarith

/-- Foliation throttling strictly preserves the descent direction for `g ≠ 0`. -/
theorem foliationLapse_strict_descent {c : ℝ} (hc : 0 < c) {g : ι → ℝ} (hg : g ≠ 0) :
    0 < g ⬝ᵥ (foliationLapse c g • g) := by
  rw [dotProduct_smul, smul_eq_mul]
  exact mul_pos (foliationLapse_pos hc g) (sqNorm_pos_of_ne_zero hg)

/-- Quadratic form factorization `g ⬝ᵥ ((L * Lᵀ) *ᵥ g) = ‖Lᵀ g‖²`. -/
lemma cholesky_quadForm (L : Matrix ι ι ℝ) (g : ι → ℝ) :
    g ⬝ᵥ ((L * Lᵀ) *ᵥ g) = sqNorm (Lᵀ *ᵥ g) := by
  unfold sqNorm
  rw [← mulVec_mulVec, dotProduct_mulVec, mulVec_transpose]

end Basic

/-! ### Part 2: Cholesky SPD Preconditioner `P = L Lᵀ` -/

section Cholesky

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Theorem 5.2a (Cholesky SPD Preconditioner Positivity for Any Invertible `L`)**:
For any invertible real matrix `L` (`IsUnit L`), `P = L * Lᵀ` is positive definite
and satisfies `0 < g ⬝ᵥ (P *ᵥ g)` for every nonzero gradient `g ≠ 0`, guaranteeing
a strict descent direction. -/
theorem cholesky_posDef_of_isUnit {L : Matrix ι ι ℝ} (hL : IsUnit L) :
    (L * Lᵀ).PosDef := by
  have hinj : Function.Injective L.vecMul := Matrix.vecMul_injective_iff_isUnit.mpr hL
  have hpd : (L * Lᴴ).PosDef := Matrix.PosDef.mul_conjTranspose_self L hinj
  have hct : Lᴴ = Lᵀ := by ext i j; simp
  rwa [hct] at hpd

theorem cholesky_strict_descent_of_isUnit {L : Matrix ι ι ℝ} (hL : IsUnit L)
    {g : ι → ℝ} (hg : g ≠ 0) :
    0 < g ⬝ᵥ ((L * Lᵀ) *ᵥ g) := by
  rw [cholesky_quadForm]
  have hLt_unit : IsUnit Lᵀ := by
    rw [Matrix.isUnit_iff_isUnit_det] at hL ⊢
    simpa [Matrix.det_transpose] using hL
  have hinj : Function.Injective Lᵀ.mulVec := Matrix.mulVec_injective_iff_isUnit.mpr hLt_unit
  have hne : Lᵀ *ᵥ g ≠ 0 := by
    intro h0
    exact hg (hinj (by simpa using h0))
  exact sqNorm_pos_of_ne_zero hne

/-- Equivalent formulation via `L.det ≠ 0`. -/
theorem cholesky_strict_descent_of_det_ne_zero {L : Matrix ι ι ℝ} (hdet : L.det ≠ 0)
    {g : ι → ℝ} (hg : g ≠ 0) :
    0 < g ⬝ᵥ ((L * Lᵀ) *ᵥ g) :=
  cholesky_strict_descent_of_isUnit
    ((Matrix.isUnit_iff_isUnit_det L).mpr (Ne.isUnit hdet)) hg

/-- **Theorem 5.2b (Lower-Triangular Cholesky Preconditioner with Positive Diagonal)**:
If `L` is lower-triangular with strictly positive diagonal entries `∀ i, 0 < L i i`,
then `P = L * Lᵀ` is positive definite and yields a strict descent direction for all `g ≠ 0`. -/
theorem cholesky_lowerTriangular_posDef [LinearOrder ι] {L : Matrix ι ι ℝ}
    (hL : L.IsLowerTriangular) (hdiag : ∀ i : ι, 0 < L i i) :
    (L * Lᵀ).PosDef := by
  have hdet : L.det ≠ 0 := hL.det_ne_zero_iff.mpr fun i => (hdiag i).ne'
  exact cholesky_posDef_of_isUnit ((Matrix.isUnit_iff_isUnit_det L).mpr (Ne.isUnit hdet))

theorem cholesky_lowerTriangular_strict_descent [LinearOrder ι] {L : Matrix ι ι ℝ}
    (hL : L.IsLowerTriangular) (hdiag : ∀ i : ι, 0 < L i i)
    {g : ι → ℝ} (hg : g ≠ 0) :
    0 < g ⬝ᵥ ((L * Lᵀ) *ᵥ g) := by
  have hdet : L.det ≠ 0 := hL.det_ne_zero_iff.mpr fun i => (hdiag i).ne'
  exact cholesky_strict_descent_of_det_ne_zero hdet hg

/-! ### Part 3: Combined 11D Foliation-Lapse + Cholesky SPD Preconditioner Bridge -/

/-- Metric-aware foliation lapse `N_P(g) = (1 + c ⟨g, L Lᵀ g⟩)⁻¹/²`. -/
noncomputable def metricFoliationLapse (c : ℝ) (L : Matrix ι ι ℝ) (g : ι → ℝ) : ℝ :=
  foliationLapse c (Lᵀ *ᵥ g)

/-- **Theorem 5.3 (Combined Foliation-Cholesky Descent & Metric Speed Bound)**:
For any `c > 0` and invertible Cholesky factor `L`, the throttled preconditioned
update `d = N_P(g) • (L Lᵀ g)` satisfies:
1. `0 < N_P(g) ≤ 1`,
2. `0 < g ⬝ᵥ d` for every `g ≠ 0` (guaranteed strict descent),
3. `N_P(g)² * ⟨g, L Lᵀ g⟩ < 1 / c` (strict metric step-speed bound). -/
theorem metricFoliation_cholesky_invariants {c : ℝ} (hc : 0 < c)
    {L : Matrix ι ι ℝ} (hL : IsUnit L) (g : ι → ℝ) :
    0 < metricFoliationLapse c L g ∧
      metricFoliationLapse c L g ≤ 1 ∧
      (g ≠ 0 → 0 < g ⬝ᵥ (metricFoliationLapse c L g • ((L * Lᵀ) *ᵥ g))) ∧
      (metricFoliationLapse c L g) ^ 2 * (g ⬝ᵥ ((L * Lᵀ) *ᵥ g)) < 1 / c := by
  refine ⟨foliationLapse_pos hc (Lᵀ *ᵥ g), foliationLapse_le_one hc (Lᵀ *ᵥ g), ?_, ?_⟩
  · intro hg
    rw [dotProduct_smul, smul_eq_mul]
    exact mul_pos (foliationLapse_pos hc (Lᵀ *ᵥ g)) (cholesky_strict_descent_of_isUnit hL hg)
  · have hstep := foliationLapse_step_speed_lt hc (Lᵀ *ᵥ g)
    have heq : sqNorm (foliationLapse c (Lᵀ *ᵥ g) • (Lᵀ *ᵥ g)) =
        (metricFoliationLapse c L g) ^ 2 * (g ⬝ᵥ ((L * Lᵀ) *ᵥ g)) := by
      rw [cholesky_quadForm]
      unfold metricFoliationLapse sqNorm
      rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq]
    rwa [heq] at hstep

end Cholesky

end CosmicLossGeometry.FoliationPrecond
