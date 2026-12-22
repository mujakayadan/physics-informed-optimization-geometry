module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Tactic

/-!
# Magnetic Skew-Symmetric Optimization Operators (`Magnetic.lean`)

Formalizes the core geometric invariants of magnetic / skew-symmetric
gradient-flow and momentum operators `J` satisfying `Jᵀ = -J`:

1. **Zero Work**: `⟨v, J v⟩ = 0` for all `v`.
2. **Energy-Dissipation Preservation**: `⟨g, (I + γ J) g⟩ = ‖g‖²` for all `γ ∈ ℝ`,
   and step-norm inflation identity `‖(I + γ J) g‖² = ‖g‖² + γ² ‖J g‖² ≥ ‖g‖²`.
3. **Strict Stationary-Point Preservation & Invertibility**:
   `(I + γ J) g = 0 ↔ g = 0`, `Function.Injective (I + γ J).mulVec`,
   `IsUnit (I + γ J)`, and `(I + γ J).det ≠ 0`.
4. **Cayley Rotation Norm Conservation**:
   If `(I - α J) u = (I + α J) v`, then `‖u‖² = ‖v‖²`; and the explicit
   Cayley transform `R = (I - α J)⁻¹ (I + α J)` is orthogonal (`Rᵀ R = I`)
   and strictly conserves velocity norm `‖R v‖² = ‖v‖²`.
5. **Canonical 2×2 Block Skew Generator**: `J₂ = !![0, -1; 1, 0]` is skew-symmetric.
-/

@[expose] public section

namespace CosmicLossGeometry.Magnetic

open Matrix

section Basic

variable {ι : Type*} [Fintype ι]

/-- A real square matrix `J` is skew-symmetric if `Jᵀ = -J`. -/
def IsSkewSymmetric (J : Matrix ι ι ℝ) : Prop :=
  Jᵀ = -J

/-- Squared Euclidean norm `‖v‖² = v ⬝ᵥ v` on `ι → ℝ`. -/
def sqNorm (v : ι → ℝ) : ℝ :=
  v ⬝ᵥ v

lemma sqNorm_nonneg (v : ι → ℝ) : 0 ≤ sqNorm v := by
  unfold sqNorm dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

lemma sqNorm_eq_zero_iff (v : ι → ℝ) : sqNorm v = 0 ↔ v = 0 := by
  constructor
  · intro h
    unfold sqNorm dotProduct at h
    have hall : ∀ i ∈ (Finset.univ : Finset ι), v i * v i = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_self_nonneg (v i)).mp h
    funext i
    exact mul_self_eq_zero.mp (hall i (Finset.mem_univ i))
  · rintro rfl
    simp [sqNorm]

lemma sqNorm_pos_of_ne_zero {v : ι → ℝ} (hv : v ≠ 0) : 0 < sqNorm v :=
  lt_of_le_of_ne (sqNorm_nonneg v) (Ne.symm (mt (sqNorm_eq_zero_iff v).mp hv))

/-- **Theorem 1.1 (Zero Work)**: A skew-symmetric operator `J` (`Jᵀ = -J`)
performs identically zero mechanical work: `v ⬝ᵥ (J *ᵥ v) = 0`. -/
theorem skew_zero_work {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J) (v : ι → ℝ) :
    v ⬝ᵥ (J *ᵥ v) = 0 := by
  have hsym : v ⬝ᵥ (J *ᵥ v) = -(v ⬝ᵥ (J *ᵥ v)) := by
    calc
      v ⬝ᵥ (J *ᵥ v) = (v ᵥ* J) ⬝ᵥ v := by rw [dotProduct_mulVec]
      _ = (Jᵀ *ᵥ v) ⬝ᵥ v := by rw [mulVec_transpose]
      _ = ((-J) *ᵥ v) ⬝ᵥ v := by rw [hJ]
      _ = -(J *ᵥ v) ⬝ᵥ v := by rw [neg_mulVec]
      _ = -((J *ᵥ v) ⬝ᵥ v) := by rw [neg_dotProduct]
      _ = -(v ⬝ᵥ (J *ᵥ v)) := by rw [dotProduct_comm]
  linarith

end Basic

section Invertible

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Theorem 1.2a (Energy-Dissipation Preservation)**: Adding a skew-symmetric
magnetic drift `γ J` preserves the exact inner product with the gradient:
`g ⬝ᵥ ((I + γ J) *ᵥ g) = ‖g‖²`. -/
theorem energy_dissipation_preservation {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J)
    (γ : ℝ) (g : ι → ℝ) :
    g ⬝ᵥ ((1 + γ • J) *ᵥ g) = sqNorm g := by
  rw [add_mulVec, one_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul,
    skew_zero_work hJ g]
  simp [sqNorm]

/-- **Theorem 1.2b (Magnetic Step-Norm Pythagoras / Inflation Identity)**:
For skew-symmetric `J`, `‖(I + γ J) g‖² = ‖g‖² + γ² ‖J g‖² ≥ ‖g‖²`. -/
theorem magnetic_step_norm_sq {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J)
    (γ : ℝ) (g : ι → ℝ) :
    sqNorm ((1 + γ • J) *ᵥ g) = sqNorm g + γ ^ 2 * sqNorm (J *ᵥ g) := by
  unfold sqNorm
  rw [add_mulVec, one_mulVec, Matrix.smul_mulVec, add_dotProduct, dotProduct_add,
    dotProduct_add, dotProduct_smul, smul_dotProduct, smul_dotProduct, dotProduct_smul,
    dotProduct_comm (J *ᵥ g) g, skew_zero_work hJ g]
  simp only [smul_eq_mul]
  ring

/-- Strict descent preservation: for any nonzero gradient `g ≠ 0`, the magnetic
search direction `(I + γ J) g` remains a strict descent direction. -/
theorem magnetic_strict_descent {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J)
    (γ : ℝ) {g : ι → ℝ} (hg : g ≠ 0) :
    0 < g ⬝ᵥ ((1 + γ • J) *ᵥ g) := by
  rw [energy_dissipation_preservation hJ γ g]
  exact sqNorm_pos_of_ne_zero hg

/-- **Theorem 1.3a (Strict Stationary-Point Preservation)**: For any skew-symmetric `J`
and any coupling `γ ∈ ℝ`, `(I + γ J) g = 0 ↔ g = 0`. Magnetic drift neither creates
spurious equilibria nor destroys true stationary points. -/
theorem stationary_point_preservation {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J)
    (γ : ℝ) (g : ι → ℝ) :
    (1 + γ • J) *ᵥ g = 0 ↔ g = 0 := by
  constructor
  · intro h
    have hsq : sqNorm g = 0 := by
      rw [← energy_dissipation_preservation hJ γ g, h, dotProduct_zero]
    exact (sqNorm_eq_zero_iff g).mp hsq
  · rintro rfl
    simp

/-- **Theorem 1.3b (Injectivity)**: The linear map `g ↦ (I + γ J) g` is injective. -/
theorem magnetic_operator_injective {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J) (γ : ℝ) :
    Function.Injective (1 + γ • J).mulVec := by
  intro u v huv
  have hsub : (1 + γ • J) *ᵥ (u - v) = 0 := by
    rw [mulVec_sub, huv, sub_self]
  exact sub_eq_zero.mp ((stationary_point_preservation hJ γ (u - v)).mp hsub)

/-- **Theorem 1.3c (Invertibility)**: For any skew-symmetric `J` and `γ ∈ ℝ`,
the matrix `I + γ J` is invertible (`IsUnit`) with nonzero determinant. -/
theorem magnetic_operator_isUnit {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J) (γ : ℝ) :
    IsUnit (1 + γ • J) :=
  Matrix.mulVec_injective_iff_isUnit.mp (magnetic_operator_injective hJ γ)

theorem magnetic_operator_det_ne_zero {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J) (γ : ℝ) :
    (1 + γ • J).det ≠ 0 :=
  isUnit_iff_ne_zero.mp ((Matrix.isUnit_iff_isUnit_det _).mp (magnetic_operator_isUnit hJ γ))

/-- Corollary: `I - α J` is also invertible for all `α ∈ ℝ`. -/
theorem cayley_denom_isUnit {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J) (α : ℝ) :
    IsUnit (1 - α • J) := by
  have heq : (1 : Matrix ι ι ℝ) - α • J = 1 + (-α) • J := by
    rw [neg_smul, sub_eq_add_neg]
  rw [heq]
  exact magnetic_operator_isUnit hJ (-α)

/-- **Theorem 1.4a (Implicit Cayley Norm Conservation)**:
For any skew-symmetric `J` and step `α ∈ ℝ`, if `(I - α J) u = (I + α J) v`,
then `‖u‖² = ‖v‖²`. -/
theorem cayley_norm_conservation {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J)
    (α : ℝ) {u v : ι → ℝ} (h : (1 - α • J) *ᵥ u = (1 + α • J) *ᵥ v) :
    sqNorm u = sqNorm v := by
  have hdiff : u - v = α • (J *ᵥ (u + v)) := by
    have h1 : u - α • (J *ᵥ u) = v + α • (J *ᵥ v) := by
      simpa [sub_mulVec, add_mulVec, one_mulVec, Matrix.smul_mulVec] using h
    have h2 : u - v = α • (J *ᵥ u) + α • (J *ᵥ v) := by
      ext i
      have hi := congr_fun h1 i
      simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hi ⊢
      linarith
    rw [h2, mulVec_add, smul_add]
  have horth : (u + v) ⬝ᵥ (u - v) = 0 := by
    rw [hdiff, dotProduct_smul, skew_zero_work hJ (u + v), smul_zero]
  have hexpand : (u + v) ⬝ᵥ (u - v) = sqNorm u - sqNorm v := by
    rw [add_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm v u]
    unfold sqNorm
    ring
  linarith

/-- Explicit Cayley rotation matrix `R(α, J) = (I - α J)⁻¹ (I + α J)`. -/
noncomputable def cayleyTransform (α : ℝ) (J : Matrix ι ι ℝ) : Matrix ι ι ℝ :=
  (1 - α • J)⁻¹ * (1 + α • J)

/-- **Theorem 1.4b (Explicit Cayley Norm Conservation)**:
The explicit Cayley transform `R = (I - α J)⁻¹ (I + α J)` strictly preserves
squared Euclidean norm for every vector `v`. -/
theorem cayleyTransform_norm_conservation {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J)
    (α : ℝ) (v : ι → ℝ) :
    sqNorm (cayleyTransform α J *ᵥ v) = sqNorm v := by
  apply cayley_norm_conservation hJ α
  unfold cayleyTransform
  have hunit : IsUnit (1 - α • J).det :=
    (Matrix.isUnit_iff_isUnit_det _).mp (cayley_denom_isUnit hJ α)
  rw [mulVec_mulVec, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hunit, Matrix.one_mul]

/-- **Theorem 1.4c (Cayley Orthogonality)**:
`R(α, J)ᵀ * R(α, J) = I`, proving `R(α, J) ∈ O(n)`. -/
theorem cayleyTransform_orthogonal {J : Matrix ι ι ℝ} (hJ : IsSkewSymmetric J) (α : ℝ) :
    (cayleyTransform α J)ᵀ * cayleyTransform α J = 1 := by
  have hdot : ∀ u v : ι → ℝ,
      (cayleyTransform α J *ᵥ u) ⬝ᵥ (cayleyTransform α J *ᵥ v) = u ⬝ᵥ v := by
    intro u v
    have hsum := cayleyTransform_norm_conservation hJ α (u + v)
    have hu := cayleyTransform_norm_conservation hJ α u
    have hv := cayleyTransform_norm_conservation hJ α v
    unfold sqNorm at hsum hu hv
    rw [mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add,
      dotProduct_comm (cayleyTransform α J *ᵥ v) (cayleyTransform α J *ᵥ u)] at hsum
    rw [add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm v u] at hsum
    linarith
  ext i j
  have hij := hdot (Pi.single i 1) (Pi.single j 1)
  have hlhs :
      (cayleyTransform α J *ᵥ Pi.single i 1) ⬝ᵥ (cayleyTransform α J *ᵥ Pi.single j 1) =
        ((cayleyTransform α J)ᵀ * cayleyTransform α J) i j := by
    simp only [dotProduct, mulVec, Matrix.mul_apply, Matrix.transpose_apply, Pi.single_apply,
      mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  have hrhs : (Pi.single i (1 : ℝ)) ⬝ᵥ (Pi.single j (1 : ℝ)) = (1 : Matrix ι ι ℝ) i j := by
    by_cases h : i = j
    · subst h
      simp [dotProduct, Pi.single_apply]
    · have hne : j ≠ i := Ne.symm h
      simp [dotProduct, Pi.single_apply, h, hne]
  linarith

end Invertible

/-- Canonical 2×2 symplectic/skew generator `J₂ = !![0, -1; 1, 0]` used in
block-2×2 magnetic optimizers. -/
def J2 : Matrix (Fin 2) (Fin 2) ℝ :=
  !![0, -1; 1, 0]

theorem J2_isSkewSymmetric : IsSkewSymmetric J2 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [J2]

end CosmicLossGeometry.Magnetic
