module

public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.LinearIndependent.Defs
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-!
# Fermionic Gram-Determinant Diversity (`Fermionic.lean`)

Formalizes the Pauli / Slater Gram-determinant invariants for ensembles of `k`
representation vectors `v : Fin k → (Fin d → ℝ)`:

1. **Gram Matrix Positive Semidefiniteness & Nonnegativity**:
   - `gramMatrix v = V * Vᵀ` is positive semidefinite (`PosSemidef`) for all `k, d`.
   - `(gramMatrix v).det ≥ 0` in all dimensions.
2. **Mode Collapse Characterization**:
   - `(gramMatrix v).det = 0 ↔ ¬ LinearIndependent ℝ v` for arbitrary `k, d`:
     the Slater volume collapses to zero if and only if the representations are
     linearly dependent.
3. **General Hadamard / Pauli Maximum Diversity Theorem (Arbitrary `k, d`)**:
   - For unit-norm vectors `∀ i, v i ⬝ᵥ v i = 1`:
     `(gramMatrix v).det ≤ 1`, with equality `(gramMatrix v).det = 1` if and only if
     the vectors are pairwise orthogonal (`∀ i j, i ≠ j → v i ⬝ᵥ v j = 0`).
4. **Explicit 2-Vector & 3-Vector Closed Forms**:
   - For 2 unit vectors `u, w`: `det G = 1 - (u ⬝ᵥ w)²`, `det G = 0 ↔ u = w ∨ u = -w`,
     `det G = 1 ↔ u ⬝ᵥ w = 0`.
   - For 3 unit vectors `u, v, w`: explicit determinant expansion and bounds `0 ≤ det G ≤ 1`.
-/

@[expose] public section

namespace CosmicLossGeometry.Fermionic

open Matrix

/-- Gram matrix `G_{ij} = v_i ⬝ᵥ v_j` of `k` vectors in `ℝ^d`. -/
def gramMatrix {k d : ℕ} (v : Fin k → Fin d → ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  Matrix.of fun i j => v i ⬝ᵥ v j

/-- Predicate that every vector in the ensemble has unit Euclidean norm. -/
def IsUnitEnsemble {k d : ℕ} (v : Fin k → Fin d → ℝ) : Prop :=
  ∀ i : Fin k, v i ⬝ᵥ v i = 1

/-- Predicate that distinct vectors in the ensemble are pairwise orthogonal. -/
def PairwiseOrthogonal {k d : ℕ} (v : Fin k → Fin d → ℝ) : Prop :=
  ∀ i j : Fin k, i ≠ j → v i ⬝ᵥ v j = 0

lemma gramMatrix_eq_mul_transpose {k d : ℕ} (v : Fin k → Fin d → ℝ) :
    gramMatrix v = Matrix.of v * (Matrix.of v)ᵀ := by
  ext i j
  simp [gramMatrix, Matrix.mul_apply, dotProduct]

/-- **Theorem 4.1a (Gram Matrix Positive Semidefiniteness)**:
For any ensemble `v : Fin k → Fin d → ℝ`, the Gram matrix `G` is positive semidefinite. -/
theorem gramMatrix_posSemidef {k d : ℕ} (v : Fin k → Fin d → ℝ) :
    (gramMatrix v).PosSemidef := by
  rw [gramMatrix_eq_mul_transpose]
  have hct : (Matrix.of v)ᴴ = (Matrix.of v)ᵀ := by ext i j; simp
  rw [← hct]
  exact Matrix.posSemidef_self_mul_conjTranspose (Matrix.of v)

/-- **Theorem 4.1b (Nonnegative Slater Volume)**:
For any ensemble `v : Fin k → Fin d → ℝ`, `det (gramMatrix v) ≥ 0`. -/
theorem gramMatrix_det_nonneg {k d : ℕ} (v : Fin k → Fin d → ℝ) :
    0 ≤ (gramMatrix v).det :=
  (gramMatrix_posSemidef v).det_nonneg

/-- Quadratic form identity: `c ⬝ᵥ (G *ᵥ c) = ‖∑ i, c i • v i‖²`. -/
lemma gramMatrix_quadForm {k d : ℕ} (v : Fin k → Fin d → ℝ) (c : Fin k → ℝ) :
    c ⬝ᵥ (gramMatrix v *ᵥ c) = (∑ i : Fin k, c i • v i) ⬝ᵥ (∑ i : Fin k, c i • v i) := by
  have h1 : (∑ i : Fin k, c i • v i) ⬝ᵥ (∑ j : Fin k, c j • v j) =
      ∑ i : Fin k, ∑ j : Fin k, c i * ((v i ⬝ᵥ v j) * c j) := by
    simp only [dotProduct, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    calc
      ∑ a : Fin d, (∑ i : Fin k, c i * v i a) * (∑ j : Fin k, c j * v j a)
          = ∑ a : Fin d, ∑ i : Fin k, ∑ j : Fin k, c i * (v i a * v j a) * c j := by
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => by ring
      _ = ∑ i : Fin k, ∑ a : Fin d, ∑ j : Fin k, c i * (v i a * v j a) * c j :=
            Finset.sum_comm
      _ = ∑ i : Fin k, ∑ j : Fin k, ∑ a : Fin d, c i * (v i a * v j a) * c j := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = ∑ i : Fin k, ∑ j : Fin k, c i * ((∑ a : Fin d, v i a * v j a) * c j) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.sum_mul, Finset.mul_sum]
            refine Finset.sum_congr rfl fun a _ => by ring
  rw [h1]
  simp only [dotProduct, mulVec, gramMatrix, Matrix.of_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]

lemma gramMatrix_mulVec_eq_zero_iff {k d : ℕ} (v : Fin k → Fin d → ℝ) (c : Fin k → ℝ) :
    gramMatrix v *ᵥ c = 0 ↔ ∑ i : Fin k, c i • v i = 0 := by
  constructor
  · intro h
    have hq : (∑ i : Fin k, c i • v i) ⬝ᵥ (∑ i : Fin k, c i • v i) = 0 := by
      rw [← gramMatrix_quadForm, h, dotProduct_zero]
    unfold dotProduct at hq
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
      mul_self_nonneg ((∑ i : Fin k, c i • v i) a)).mp hq
    funext a
    exact mul_self_eq_zero.mp (hall a (Finset.mem_univ a))
  · intro h
    funext i
    simp only [mulVec, dotProduct, gramMatrix, Matrix.of_apply, Pi.zero_apply]
    have hdot : v i ⬝ᵥ (∑ j : Fin k, c j • v j) = 0 := by rw [h, dotProduct_zero]
    rw [← hdot]
    simp only [dotProduct, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    calc
      ∑ j : Fin k, (∑ a : Fin d, v i a * v j a) * c j
          = ∑ j : Fin k, ∑ a : Fin d, v i a * (c j * v j a) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun a _ => by ring
      _ = ∑ a : Fin d, ∑ j : Fin k, v i a * (c j * v j a) := Finset.sum_comm
      _ = ∑ a : Fin d, v i a * ∑ j : Fin k, c j * v j a := by
            refine Finset.sum_congr rfl fun a _ => (Finset.mul_sum ..).symm

/-- **Theorem 4.2 (Mode Collapse ↔ Linear Dependence)**:
For any `k` vectors in `ℝ^d`, `det (gramMatrix v) = 0` if and only if the vectors
are linearly dependent (`¬ LinearIndependent ℝ v`). -/
theorem gramMatrix_det_eq_zero_iff_not_linearIndependent {k d : ℕ} (v : Fin k → Fin d → ℝ) :
    (gramMatrix v).det = 0 ↔ ¬ LinearIndependent ℝ v := by
  rw [Fintype.linearIndependent_iff]
  have hdet : (gramMatrix v).det ≠ 0 ↔ Function.Injective (gramMatrix v).mulVec := by
    rw [Matrix.mulVec_injective_iff_isUnit, Matrix.isUnit_iff_isUnit_det, isUnit_iff_ne_zero]
  have hinj : Function.Injective (gramMatrix v).mulVec ↔
      ∀ c : Fin k → ℝ, gramMatrix v *ᵥ c = 0 → ∀ i, c i = 0 := by
    constructor
    · intro h c hc i
      have h0 : c = 0 := h (by simpa using hc)
      simp [h0]
    · intro h a b hab
      have hsub : gramMatrix v *ᵥ (a - b) = 0 := by rw [mulVec_sub, hab, sub_self]
      funext i
      exact sub_eq_zero.mp (h (a - b) hsub i)
  have hiff : (gramMatrix v).det ≠ 0 ↔ ∀ c : Fin k → ℝ, ∑ i, c i • v i = 0 → ∀ i, c i = 0 := by
    rw [hdet, hinj]
    constructor
    · intro h c hc
      exact h c ((gramMatrix_mulVec_eq_zero_iff v c).mpr hc)
    · intro h c hc
      exact h c ((gramMatrix_mulVec_eq_zero_iff v c).mp hc)
  constructor
  · intro h0 hlin
    exact (hiff.mpr hlin) h0
  · intro hnot
    by_contra hne
    exact hnot (hiff.mp hne)

/-! ### Part 3: General Hadamard / Pauli Maximum Diversity Theorem (Arbitrary `k, d`) -/

private lemma le_exp_sub_one (x : ℝ) : x ≤ Real.exp (x - 1) := by
  have := Real.add_one_le_exp (x - 1)
  linarith

private lemma eq_exp_sub_one_iff (x : ℝ) : x = Real.exp (x - 1) ↔ x = 1 := by
  constructor
  · intro h
    have hlt : ∀ y : ℝ, y ≠ 0 → y + 1 < Real.exp y := fun y hy => Real.add_one_lt_exp hy
    by_contra hne
    have := hlt (x - 1) (sub_ne_zero.mpr hne)
    linarith
  · rintro rfl
    simp

private lemma prod_le_prod_nonneg {α : Type*} [DecidableEq α] {s : Finset α} {f g : α → ℝ}
    (hf : ∀ i ∈ s, 0 ≤ f i) (hfg : ∀ i ∈ s, f i ≤ g i) :
    ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha]
    have hfa : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
    have hga : f a ≤ g a := hfg a (Finset.mem_insert_self a s)
    have hfs : 0 ≤ ∏ i ∈ s, f i :=
      Finset.prod_nonneg fun i hi => hf i (Finset.mem_insert_of_mem hi)
    have hgs : ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i :=
      ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
         (fun i hi => hfg i (Finset.mem_insert_of_mem hi))
    exact mul_le_mul hga hgs hfs (le_trans hfa hga)

/-- Helper: If `k` nonnegative reals sum to `k`, their product is at most `1`. -/
private lemma prod_le_one_of_sum_eq_card {k : ℕ} (ev : Fin k → ℝ)
    (hnonneg : ∀ i, 0 ≤ ev i) (hsum : ∑ i : Fin k, ev i = k) :
    ∏ i : Fin k, ev i ≤ 1 := by
  have hle : ∏ i : Fin k, ev i ≤ ∏ i : Fin k, Real.exp (ev i - 1) :=
    prod_le_prod_nonneg (fun i _ => hnonneg i) (fun i _ => le_exp_sub_one (ev i))
  have hexp : ∏ i : Fin k, Real.exp (ev i - 1) = 1 := by
    rw [← Real.exp_sum, Finset.sum_sub_distrib, hsum]
    simp
  linarith

private lemma prod_eq_one_iff_of_sum_eq_card {k : ℕ} (ev : Fin k → ℝ)
    (hnonneg : ∀ i, 0 ≤ ev i) (hsum : ∑ i : Fin k, ev i = k) :
    (∏ i : Fin k, ev i = 1) ↔ ∀ i, ev i = 1 := by
  constructor
  · intro hprod
    have hpos : ∀ i, 0 < ev i := by
      intro i
      by_contra hle
      have h0 : ev i = 0 := le_antisymm (not_lt.mp hle) (hnonneg i)
      rw [Finset.prod_eq_zero (Finset.mem_univ i) h0] at hprod
      norm_num at hprod
    have hexp : ∏ i : Fin k, Real.exp (ev i - 1) = 1 := by
      rw [← Real.exp_sum, Finset.sum_sub_distrib, hsum]
      simp
    intro i
    by_contra hne
    have hlt_i : ev i < Real.exp (ev i - 1) :=
      lt_of_le_of_ne (le_exp_sub_one (ev i)) (mt (eq_exp_sub_one_iff (ev i)).mp hne)
    have hprod_lt : ∏ j : Fin k, ev j < ∏ j : Fin k, Real.exp (ev j - 1) := by
      rw [← Finset.mul_prod_erase Finset.univ ev (Finset.mem_univ i),
        ← Finset.mul_prod_erase Finset.univ (fun j => Real.exp (ev j - 1)) (Finset.mem_univ i)]
      have herase_le :
          ∏ j ∈ Finset.univ.erase i, ev j ≤
            ∏ j ∈ Finset.univ.erase i, Real.exp (ev j - 1) :=
        prod_le_prod_nonneg (fun j _ => hnonneg j) (fun j _ => le_exp_sub_one (ev j))
      have herase_pos : 0 < ∏ j ∈ Finset.univ.erase i, ev j :=
        Finset.prod_pos fun j _ => hpos j
      have hexp_pos : 0 < Real.exp (ev i - 1) := Real.exp_pos _
      calc
        ev i * ∏ j ∈ Finset.univ.erase i, ev j
            < Real.exp (ev i - 1) * ∏ j ∈ Finset.univ.erase i, ev j :=
              mul_lt_mul_of_pos_right hlt_i herase_pos
        _ ≤ Real.exp (ev i - 1) * ∏ j ∈ Finset.univ.erase i, Real.exp (ev j - 1) :=
              mul_le_mul_of_nonneg_left herase_le hexp_pos.le
    linarith
  · intro hall
    simp [hall]

/-- **Theorem 4.3a (General Hadamard Bound for Unit Ensembles)**:
For any `k` unit-norm vectors in `ℝ^d`, `det (gramMatrix v) ≤ 1`. -/
theorem gramMatrix_det_le_one {k d : ℕ} {v : Fin k → Fin d → ℝ} (hunit : IsUnitEnsemble v) :
    (gramMatrix v).det ≤ 1 := by
  have hpsd : (gramMatrix v).PosSemidef := gramMatrix_posSemidef v
  have hH : (gramMatrix v).IsHermitian := hpsd.isHermitian
  have hdet : (gramMatrix v).det = ∏ i : Fin k, hH.eigenvalues i := hH.det_eq_prod_eigenvalues
  have htr : (gramMatrix v).trace = ∑ i : Fin k, hH.eigenvalues i := hH.trace_eq_sum_eigenvalues
  have htr_k : (gramMatrix v).trace = k := by
    calc
      (gramMatrix v).trace = ∑ i : Fin k, v i ⬝ᵥ v i := rfl
      _ = ∑ _i : Fin k, (1 : ℝ) := Finset.sum_congr rfl fun i _ => hunit i
      _ = k := by simp
  rw [hdet]
  exact prod_le_one_of_sum_eq_card hH.eigenvalues
    (fun i => hpsd.eigenvalues_nonneg i) (by linarith)

/-- **Theorem 4.3b (Pauli Maximum Diversity Characterization)**:
For any `k` unit-norm vectors in `ℝ^d`, `det (gramMatrix v) = 1` if and only if
the vectors are pairwise orthogonal (`PairwiseOrthogonal v`). -/
theorem gramMatrix_det_eq_one_iff_orthogonal {k d : ℕ} {v : Fin k → Fin d → ℝ}
    (hunit : IsUnitEnsemble v) :
    (gramMatrix v).det = 1 ↔ PairwiseOrthogonal v := by
  have hpsd : (gramMatrix v).PosSemidef := gramMatrix_posSemidef v
  have hH : (gramMatrix v).IsHermitian := hpsd.isHermitian
  have hdet : (gramMatrix v).det = ∏ i : Fin k, hH.eigenvalues i := hH.det_eq_prod_eigenvalues
  have htr : (gramMatrix v).trace = ∑ i : Fin k, hH.eigenvalues i := hH.trace_eq_sum_eigenvalues
  have htr_k : (gramMatrix v).trace = k := by
    calc
      (gramMatrix v).trace = ∑ i : Fin k, v i ⬝ᵥ v i := rfl
      _ = ∑ _i : Fin k, (1 : ℝ) := Finset.sum_congr rfl fun i _ => hunit i
      _ = k := by simp
  constructor
  · intro h1
    rw [hdet] at h1
    have hall : ∀ i : Fin k, hH.eigenvalues i = 1 :=
      (prod_eq_one_iff_of_sum_eq_card hH.eigenvalues
        (fun i => hpsd.eigenvalues_nonneg i) (by linarith)).mp h1
    have hG_eq_one : gramMatrix v = 1 := by
      have hspec := hH.spectral_theorem
      have hdiag :
          Matrix.diagonal (RCLike.ofReal ∘ hH.eigenvalues) = (1 : Matrix (Fin k) (Fin k) ℝ) := by
        ext i j
        by_cases hij : i = j
        · subst hij; simp [hall]
        · simp [Matrix.diagonal, hij]
      rw [hdiag, map_one] at hspec
      exact hspec
    intro i j hij
    have := congr_fun (congr_fun hG_eq_one i) j
    simpa [gramMatrix, hij] using this
  · intro horth
    have hG_eq_one : gramMatrix v = 1 := by
      ext i j
      by_cases hij : i = j
      · subst hij; simpa [gramMatrix] using hunit i
      · simp [gramMatrix, hij, horth i j hij]
    rw [hG_eq_one, Matrix.det_one]

/-! ### Part 4: Explicit 2-Vector and 3-Vector Closed Forms -/

/-- Exact 2-vector Gram determinant for unit vectors `u, w ∈ ℝ^d`:
`det G(u, w) = 1 - (u ⬝ᵥ w)²`. -/
theorem gramMatrix_two_det {d : ℕ} {u w : Fin d → ℝ}
    (hu : u ⬝ᵥ u = 1) (hw : w ⬝ᵥ w = 1) :
    (gramMatrix ![u, w]).det = 1 - (u ⬝ᵥ w) ^ 2 := by
  simp only [Matrix.det_fin_two, gramMatrix, Matrix.of_apply, Matrix.cons_val_zero,
    Matrix.cons_val_one, hu, hw, dotProduct_comm w u]
  ring

/-- For 2 unit vectors, `det G(u, w) = 0 ↔ u = w ∨ u = -w` (exact collinearity / mode collapse). -/
theorem gramMatrix_two_det_eq_zero_iff {d : ℕ} {u w : Fin d → ℝ}
    (hu : u ⬝ᵥ u = 1) (hw : w ⬝ᵥ w = 1) :
    (gramMatrix ![u, w]).det = 0 ↔ u = w ∨ u = -w := by
  rw [gramMatrix_two_det hu hw]
  constructor
  · intro h
    have hsq : (u ⬝ᵥ w) ^ 2 = 1 := by linarith
    rcases sq_eq_one_iff.mp hsq with hpos | hneg
    · left
      have hnorm : (u - w) ⬝ᵥ (u - w) = 0 := by
        rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm w u, hu, hw, hpos]
        ring
      have hall := (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
        mul_self_nonneg ((u - w) i)).mp hnorm
      funext i
      exact sub_eq_zero.mp (mul_self_eq_zero.mp (hall i (Finset.mem_univ i)))
    · right
      have hnorm : (u + w) ⬝ᵥ (u + w) = 0 := by
        rw [add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm w u, hu, hw, hneg]
        ring
      have hall := (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
        mul_self_nonneg ((u + w) i)).mp hnorm
      funext i
      exact eq_neg_of_add_eq_zero_left (mul_self_eq_zero.mp (hall i (Finset.mem_univ i)))
  · rintro (rfl | rfl)
    · rw [hu]; ring
    · simp [hw]

/-- Exact 3-vector Gram determinant expansion for unit vectors `u, v, w ∈ ℝ^d`:
`det G(u, v, w) = 1 - (u⬝v)² - (u⬝w)² - (v⬝w)² + 2(u⬝v)(u⬝w)(v⬝w)`. -/
theorem gramMatrix_three_det {d : ℕ} {u v w : Fin d → ℝ}
    (hu : u ⬝ᵥ u = 1) (hv : v ⬝ᵥ v = 1) (hw : w ⬝ᵥ w = 1) :
    (gramMatrix ![u, v, w]).det =
      1 - (u ⬝ᵥ v) ^ 2 - (u ⬝ᵥ w) ^ 2 - (v ⬝ᵥ w) ^ 2 +
        2 * (u ⬝ᵥ v) * (u ⬝ᵥ w) * (v ⬝ᵥ w) := by
  simp only [Matrix.det_fin_three, gramMatrix, Matrix.of_apply,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons, hu, hv, hw,
    dotProduct_comm v u, dotProduct_comm w u, dotProduct_comm w v]
  ring

/-- Concrete 3-vector Pauli diversity bounds `0 ≤ det G(u, v, w) ≤ 1` with `det = 1` iff
pairwise orthogonal. -/
theorem gramMatrix_three_bounds {d : ℕ} {u v w : Fin d → ℝ}
    (hu : u ⬝ᵥ u = 1) (hv : v ⬝ᵥ v = 1) (hw : w ⬝ᵥ w = 1) :
    0 ≤ (gramMatrix ![u, v, w]).det ∧
      (gramMatrix ![u, v, w]).det ≤ 1 ∧
      ((gramMatrix ![u, v, w]).det = 1 ↔ u ⬝ᵥ v = 0 ∧ u ⬝ᵥ w = 0 ∧ v ⬝ᵥ w = 0) := by
  have hunit : IsUnitEnsemble ![u, v, w] := by
    intro i
    fin_cases i <;> simp [hu, hv, hw]
  refine ⟨gramMatrix_det_nonneg _, gramMatrix_det_le_one hunit, ?_⟩
  rw [gramMatrix_det_eq_one_iff_orthogonal hunit]
  constructor
  · intro horth
    refine ⟨horth 0 1 (by decide), horth 0 2 (by decide), horth 1 2 (by decide)⟩
  · rintro ⟨huv, huw, hvw⟩ i j hij
    fin_cases i <;> fin_cases j
    all_goals first
      | exact (hij rfl).elim
      | simpa using huv
      | simpa using huw
      | simpa using hvw
      | simpa [dotProduct_comm] using huv
      | simpa [dotProduct_comm] using huw
      | simpa [dotProduct_comm] using hvw

end CosmicLossGeometry.Fermionic
