module

public import CosmicLossGeometry.Magnetic
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Topology.MetricSpace.Pseudo.Lemmas
import Mathlib.Tactic

/-!
# Orbital geometry

The antisymmetric matrix models signed angular momentum in any finite dimension.
The scalar implementation can instead use the Gram determinant. Dynamics use
absolute velocity unless the theorem explicitly specifies relative velocity.
-/

@[expose] public section

namespace CosmicLossGeometry.Orbital

open Matrix Magnetic Filter Topology

variable {ι : Type*}

/-- Angular momentum at radius vector `r`, in unit mass coordinates. -/
def wedge (r v : ι → ℝ) : Matrix ι ι ℝ :=
  vecMulVec r v - vecMulVec v r

@[simp]
lemma wedge_apply (r v : ι → ℝ) (i j : ι) :
    wedge r v i j = r i * v j - v i * r j := rfl

theorem wedge_skew (r v : ι → ℝ) : IsSkewSymmetric (wedge r v) := by
  ext i j
  change wedge r v j i = -(wedge r v i j)
  rw [wedge_apply, wedge_apply]
  ring

theorem collinear (r : ι → ℝ) (a : ℝ) : wedge r (a • r) = 0 := by
  ext i j
  simp only [wedge_apply, Pi.smul_apply, smul_eq_mul, Matrix.zero_apply]
  ring

theorem translation (x c d v : ι → ℝ) :
    wedge ((x + d) - (c + d)) v = wedge (x - c) v := by
  rw [add_sub_add_right_eq_sub]

/-! ### Discrete transport and integration -/

theorem radial_impulse (r v : ι → ℝ) (a : ℝ) :
    wedge r (v + a • r) = wedge r v := by
  ext i j
  simp only [wedge_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

theorem drift (r v : ι → ℝ) (h : ℝ) :
    wedge (r + h • v) v = wedge r v := by
  ext i j
  simp only [wedge_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

theorem damping (r v : ι → ℝ) (β : ℝ) :
    wedge r (β • v) = β • wedge r v := by
  ext i j
  simp only [wedge_apply, Matrix.smul_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- Two radial kicks around a free drift. Their coefficients may depend on the
respective radii and need not agree. -/
theorem central_leapfrog (r v : ι → ℝ) (a h b : ℝ) :
    let w := v + a • r
    let q := r + h • w
    wedge q (w + b • q) = wedge r v := by
  dsimp
  rw [radial_impulse, drift, radial_impulse]

/-- A scalar block map on the pair (r,v) transports the entire bivector by its
2 × 2 determinant. This applies to state-dependent coefficients pointwise. -/
theorem coupled_map (r v : ι → ℝ) (a b c d : ℝ) :
    wedge (a • r + b • v) (c • r + d • v) = (a*d - b*c) • wedge r v := by
  ext i j
  simp only [wedge_apply, Matrix.smul_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

theorem heavy_ball (r v g : ι → ℝ) (β η : ℝ) :
    let w := β • v - η • g
    wedge (r + w) w = β • wedge r v - η • wedge r g := by
  dsimp
  ext i j
  simp only [wedge_apply, Matrix.smul_apply, Matrix.sub_apply, Pi.add_apply,
    Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

theorem central_heavy_ball (r v : ι → ℝ) (β η a : ℝ) :
    let w := β • v - η • a • r
    wedge (r + w) w = β • wedge r v := by
  dsimp
  rw [heavy_ball, collinear, smul_zero, sub_zero]

/-- The center moves by `s` after the absolute velocity step. -/
theorem moving_center (r v g s : ι → ℝ) (β η : ℝ) :
    let w := β • v - η • g
    wedge (r + w - s) w = β • wedge r v - η • wedge r g - wedge s w := by
  dsimp
  rw [← heavy_ball]
  ext i j
  simp only [wedge_apply, Matrix.sub_apply, Pi.sub_apply]
  ring

/-- Relative velocity uses the preceding and current center increments `p` and `s`. -/
theorem relative_step (r v g p s : ι → ℝ) (β η : ℝ) :
    let w := β • v - η • g
    wedge (r + (w - s)) (w - s) =
      β • wedge r (v - p) - η • wedge r g + wedge r (β • p - s) := by
  dsimp
  ext i j
  simp only [wedge_apply, Matrix.smul_apply, Matrix.sub_apply, Matrix.add_apply,
    Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-! ### Scalar magnitude and coordinate changes -/

variable [Fintype ι]

/-- Squared angular momentum from three dot products. -/
def angularSq (r v : ι → ℝ) : ℝ :=
  sqNorm r * sqNorm v - (r ⬝ᵥ v)^2

theorem frobenius_identity (r v : ι → ℝ) :
    (∑ i, ∑ j, (wedge r v i j)^2) = 2 * angularSq r v := by
  unfold angularSq sqNorm
  rw [sq (r ⬝ᵥ v)]
  have expand (a b c d : ι → ℝ) :
      (a ⬝ᵥ b) * (c ⬝ᵥ d) = ∑ i, ∑ j, (a i * b i) * (c j * d j) := by
    unfold dotProduct
    rw [Finset.sum_mul]
    simp_rw [Finset.mul_sum]
  have swap : (r ⬝ᵥ r) * (v ⬝ᵥ v) = (v ⬝ᵥ v) * (r ⬝ᵥ r) := mul_comm _ _
  calc
    _ = (r ⬝ᵥ r) * (v ⬝ᵥ v) + (v ⬝ᵥ v) * (r ⬝ᵥ r) - 2 * ((r ⬝ᵥ v) * (r ⬝ᵥ v)) := by
      simp only [expand, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      rw [wedge_apply]
      ring
    _ = _ := by rw [swap]; ring

theorem angularSq_nonneg (r v : ι → ℝ) : 0 ≤ angularSq r v := by
  have h : 0 ≤ 2 * angularSq r v := by
    rw [← frobenius_identity]
    exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  linarith

theorem wedge_transform (A : Matrix ι ι ℝ) (r v : ι → ℝ) :
    wedge (A *ᵥ r) (A *ᵥ v) = A * wedge r v * Aᵀ := by
  simp only [wedge, Matrix.mul_sub, Matrix.sub_mul, mul_vecMulVec, vecMulVec_mul,
    vecMul_transpose]

theorem angularSq_orthogonal [DecidableEq ι] {A : Matrix ι ι ℝ} (h : Aᵀ * A = 1)
    (r v : ι → ℝ) : angularSq (A *ᵥ r) (A *ᵥ v) = angularSq r v := by
  have inner (x y : ι → ℝ) : (A *ᵥ x) ⬝ᵥ (A *ᵥ y) = x ⬝ᵥ y := by
    rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, h, one_mulVec]
  simp only [angularSq, sqNorm, inner]

/-- A quarter turn of velocity can turn zero angular momentum into unit magnitude. -/
theorem norm_insufficient :
    let e : Fin 2 → ℝ := ![1, 0]
    sqNorm (J2 *ᵥ e) = sqNorm e ∧ angularSq e e = 0 ∧ angularSq e (J2 *ᵥ e) = 1 := by
  norm_num [angularSq, J2, sqNorm, mulVec, dotProduct, Fin.sum_univ_two]

/-! ### Projection and bounded control -/

/-- At the origin this component is zero, using division in ℝ. -/
noncomputable def radial (r u : ι → ℝ) : ι → ℝ :=
  ((r ⬝ᵥ u) / sqNorm r) • r

noncomputable def tangent (r u : ι → ℝ) : ι → ℝ :=
  u - radial r u

theorem reconstruct (r u : ι → ℝ) :
    radial r u + tangent r u = u := by
  simp [tangent]

theorem tangent_orthogonal (r u : ι → ℝ) : r ⬝ᵥ tangent r u = 0 := by
  by_cases h : r = 0
  · simp [h]
  have hpos := (sqNorm_pos_of_ne_zero h).ne'
  rw [tangent, dotProduct_sub, radial, dotProduct_smul, smul_eq_mul]
  change r ⬝ᵥ u - ((r ⬝ᵥ u) / sqNorm r) * sqNorm r = 0
  rw [div_mul_cancel₀ _ hpos, sub_self]

theorem components_orthogonal (r u : ι → ℝ) :
    radial r u ⬝ᵥ tangent r u = 0 := by
  rw [radial, smul_dotProduct, tangent_orthogonal, smul_zero]

theorem angularSq_tangential (r u : ι → ℝ) :
    angularSq r u = sqNorm r * sqNorm (tangent r u) := by
  have hw : wedge r (tangent r u) = wedge r u := by
    unfold tangent radial
    rw [sub_eq_add_neg, ← neg_smul, radial_impulse]
  have heq : angularSq r u = angularSq r (tangent r u) := by
    apply mul_left_cancel₀ (two_ne_zero : (2 : ℝ) ≠ 0)
    simp only [← frobenius_identity, hw]
  rw [heq, angularSq, tangent_orthogonal]
  ring

theorem controlled_wedge (r u : ι → ℝ) (a b : ℝ) :
    wedge r (a • radial r u + b • tangent r u) = b • wedge r u := by
  ext i j
  simp only [wedge_apply, tangent, radial, Matrix.smul_apply, Pi.add_apply,
    Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- A post-update EMA center leaves radius `q • (r + w)`. With no weight
decay, the new displacement bivector has a scalar closed-loop recurrence. -/
theorem ema_feedback (r v g : ι → ℝ) (β η a b q : ℝ) :
    let u := β • v - η • g
    let w := a • radial r u + b • tangent r u
    wedge (q • (r + w)) w = (q*b) • (β • wedge r v - η • wedge r g) := by
  have shrink (x y : ι → ℝ) : wedge (q • (x + y)) y = q • wedge x y := by
    ext i j
    simp only [wedge_apply, Matrix.smul_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  dsimp
  rw [shrink, controlled_wedge, smul_smul, ← heavy_ball]
  have plain (x y : ι → ℝ) : wedge (x + y) y = wedge x y := by
    simpa using drift x y 1
  rw [plain]

theorem controlled_energy (r u : ι → ℝ) (a b : ℝ) :
    sqNorm (a • radial r u + b • tangent r u) =
      a^2 * sqNorm (radial r u) + b^2 * sqNorm (tangent r u) := by
  simp only [sqNorm, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul,
    dotProduct_comm (tangent r u) (radial r u), components_orthogonal, smul_eq_mul]
  ring

theorem gain_bound (r u : ι → ℝ) {a b B : ℝ} (ha : a^2 ≤ B^2) (hb : b^2 ≤ B^2) :
    sqNorm (a • radial r u + b • tangent r u) ≤ B^2 * sqNorm u := by
  have h := controlled_energy r u 1 1
  rw [one_smul, one_smul, reconstruct, one_pow, one_mul, one_mul] at h
  rw [controlled_energy, h, mul_add]
  exact add_le_add (mul_le_mul_of_nonneg_right ha (sqNorm_nonneg _))
    (mul_le_mul_of_nonneg_right hb (sqNorm_nonneg _))

/-! ### Convergence obstruction -/

theorem speed_bound (r v : ι → ℝ) {B : ℝ} (hv : sqNorm v ≤ B) :
    angularSq r v ≤ sqNorm r * B :=
  (sub_le_self _ (sq_nonneg _)).trans (mul_le_mul_of_nonneg_left hv (sqNorm_nonneg _))

theorem radius_floor (r v : ι → ℝ) {B m : ℝ} (hB : 0 < B)
    (hv : sqNorm v ≤ B) (hm : m ≤ angularSq r v) : m / B ≤ sqNorm r :=
  (div_le_iff₀ hB).mpr (hm.trans (speed_bound r v hv))

theorem decay_at_center (r v : ℕ → ι → ℝ) {B : ℝ}
    (hv : ∀ t, sqNorm (v t) ≤ B)
    (hr : Tendsto (fun t => sqNorm (r t)) atTop (𝓝 0)) :
    Tendsto (fun t => angularSq (r t) (v t)) atTop (𝓝 0) := by
  refine squeeze_zero (fun _ => angularSq_nonneg _ _) (fun t => speed_bound _ _ (hv t)) ?_
  simpa using hr.mul_const B

/-! ### Continuous torque laws, entry by entry -/

section Continuous

omit [Fintype ι]

/-- The absolute velocity obeys a damped force law. The center velocity `s`
enters the derivative of the radius, even when the force is central. -/
theorem absolute_torque (r v : ℝ → ι → ℝ) (s g : ι → ℝ) (γ t : ℝ)
    (hr : ∀ i, HasDerivAt (fun z => r z i) (v t i - s i) t)
    (hv : ∀ i, HasDerivAt (fun z => v z i) (-g i - γ * v t i) t)
    (i j : ι) :
    HasDerivAt (fun z => wedge (r z) (v z) i j)
      (-wedge (r t) g i j - γ * wedge (r t) (v t) i j - wedge s (v t) i j) t := by
  convert ((hr i).mul (hv j)).sub ((hv i).mul (hr j)) using 1
  · rfl
  simp only [wedge_apply]
  ring

/-- In relative velocity coordinates `u`, absolute drag includes the center
velocity `s` and relative acceleration includes the center acceleration `a`. -/
theorem relative_torque (r u : ℝ → ι → ℝ) (s a g : ι → ℝ) (γ t : ℝ)
    (hr : ∀ i, HasDerivAt (fun z => r z i) (u t i) t)
    (hu : ∀ i, HasDerivAt (fun z => u z i) (-g i - γ * (u t i + s i) - a i) t)
    (i j : ι) :
    HasDerivAt (fun z => wedge (r z) (u z) i j)
      (-wedge (r t) g i j - γ * wedge (r t) (u t) i j -
       wedge (r t) (γ • s + a) i j) t := by
  convert ((hr i).mul (hu j)).sub ((hu i).mul (hr j)) using 1
  · rfl
  simp only [wedge_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

end Continuous

end CosmicLossGeometry.Orbital
