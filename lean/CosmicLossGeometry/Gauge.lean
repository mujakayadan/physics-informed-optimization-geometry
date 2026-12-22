module

public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Prod
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Prod
public import Mathlib.Analysis.Calculus.FDeriv.Linear
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.Tactic

/-!
# Scale-Gauge Symmetry, Balanced-Norm Gauge & Noether Conservation (`Gauge.lean`)

Formalizes the continuous weight-space scale-gauge geometry of positively
homogeneous (ReLU) neural networks:

1. **Positive Homogeneity & Exact Gauge Invariance**:
   - `relu (c * x) = c * relu x` for `c ≥ 0`.
   - For a two-layer ReLU network `f(W₂, W₁; x) = W₂ *ᵥ relu(W₁ *ᵥ x)` (and with
     hidden bias `b₁` under `(c⁻¹ W₂, c W₁, c b₁)`):
     * Per-neuron positive rescaling `(W₂ · diag(c⁻¹), diag(c) · W₁)` leaves `f` invariant.
     * Global positive rescaling `(c⁻¹ • W₂, c • W₁)` leaves `f` identically invariant.
2. **Balanced-Norm (Coulomb) Gauge Rebalancing**:
   - The optimal scale factor `c* = sqrt(‖W₂‖_F / ‖W₁‖_F)` preserves `f` identically,
     equalizes layer Frobenius norms `‖c* W₁‖_F = ‖(c*)⁻¹ W₂‖_F`, and uniquely minimizes
     the total weight decay energy `‖c W₁‖_F² + ‖c⁻¹ W₂‖_F²` over all `c > 0`
     (exact AM-GM equality).
3. **Gauge-Orbit Tangent Orthogonality & Noether Conservation**:
   - For any smooth scale-gauge-invariant loss `L(e^t W₁, e^{-t} W₂) = L(W₁, W₂)`,
     differentiating at `t = 0` proves `⟨∇_{W₁} L, W₁⟩ - ⟨∇_{W₂} L, W₂⟩ = 0`
     (the loss gradient is strictly orthogonal to the gauge-orbit tangent `(W₁, -W₂)`).
   - Along any continuous gradient-flow trajectory `Ẇ₁ = -∇_{W₁} L`, `Ẇ₂ = -∇_{W₂} L`,
     the Noether charge `Q(t) = ‖W₁(t)‖² - ‖W₂(t)‖²` has identically zero time derivative
     and is strictly conserved: `‖W₁(t)‖² - ‖W₂(t)‖² = ‖W₁(0)‖² - ‖W₂(0)‖²` for all `t ∈ ℝ`.
-/

@[expose] public section

namespace CosmicLossGeometry.Gauge

open Matrix

/-! ### Part 1: ReLU Positive Homogeneity & Two-Layer Scale-Gauge Invariance -/

/-- Rectified Linear Unit `ReLU(x) = max(0, x)`. -/
def relu (x : ℝ) : ℝ :=
  max 0 x

/-- `ReLU` is positively homogeneous of degree 1: `relu (c * x) = c * relu x` for `c ≥ 0`. -/
theorem relu_pos_hom {c : ℝ} (hc : 0 ≤ c) (x : ℝ) :
    relu (c * x) = c * relu x := by
  unfold relu
  rw [mul_max_of_nonneg 0 x hc, mul_zero]

/-- Two-layer ReLU network `f(W₂, W₁; x) = W₂ *ᵥ relu(W₁ *ᵥ x)`. -/
def twoLayerNet {d_in d_h d_out : ℕ}
    (W₂ : Matrix (Fin d_out) (Fin d_h) ℝ)
    (W₁ : Matrix (Fin d_h) (Fin d_in) ℝ)
    (x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  W₂ *ᵥ (fun j => relu ((W₁ *ᵥ x) j))

/-- Two-layer ReLU network with hidden bias `b₁`: `f(W₂, W₁, b₁; x) = W₂ *ᵥ relu(W₁ *ᵥ x + b₁)`. -/
def twoLayerNetWithBias {d_in d_h d_out : ℕ}
    (W₂ : Matrix (Fin d_out) (Fin d_h) ℝ)
    (W₁ : Matrix (Fin d_h) (Fin d_in) ℝ)
    (b₁ : Fin d_h → ℝ)
    (x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  W₂ *ᵥ (fun j => relu ((W₁ *ᵥ x) j + b₁ j))

/-- **Theorem 3.1a (Per-Neuron Diagonal Scale-Gauge Invariance)**:
Scaling hidden unit `j`'s incoming weights by `c j > 0` and outgoing weights by `(c j)⁻¹`
leaves the two-layer ReLU network output identically invariant. -/
theorem twoLayerNet_neuron_gauge_inv {d_in d_h d_out : ℕ}
    (W₂ : Matrix (Fin d_out) (Fin d_h) ℝ)
    (W₁ : Matrix (Fin d_h) (Fin d_in) ℝ)
    (c : Fin d_h → ℝ) (hc : ∀ j, 0 < c j) (x : Fin d_in → ℝ) :
    twoLayerNet (Matrix.of fun i j => (c j)⁻¹ * W₂ i j)
      (Matrix.of fun j k => c j * W₁ j k) x =
      twoLayerNet W₂ W₁ x := by
  funext i
  simp only [twoLayerNet, mulVec, dotProduct, Matrix.of_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hrow : (∑ k : Fin d_in, c j * W₁ j k * x k) = c j * ∑ k : Fin d_in, W₁ j k * x k := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => by ring
  rw [hrow, relu_pos_hom (hc j).le]
  have hne : c j ≠ 0 := (hc j).ne'
  field_simp [hne]

/-- **Theorem 3.1b (Global Scale-Gauge Invariance)**:
For every `c > 0`, `f(c⁻¹ W₂, c W₁; x) = f(W₂, W₁; x)`. -/
theorem twoLayerNet_scale_gauge_inv {d_in d_h d_out : ℕ}
    (W₂ : Matrix (Fin d_out) (Fin d_h) ℝ)
    (W₁ : Matrix (Fin d_h) (Fin d_in) ℝ)
    {c : ℝ} (hc : 0 < c) (x : Fin d_in → ℝ) :
    twoLayerNet (c⁻¹ • W₂) (c • W₁) x = twoLayerNet W₂ W₁ x := by
  have h := twoLayerNet_neuron_gauge_inv W₂ W₁ (fun _ => c) (fun _ => hc) x
  convert h using 2 <;> ext i j <;> simp

/-- **Theorem 3.1c (Global Scale-Gauge Invariance with Hidden Bias)**:
For every `c > 0`, `f(c⁻¹ W₂, c W₁, c b₁; x) = f(W₂, W₁, b₁; x)`. -/
theorem twoLayerNetWithBias_scale_gauge_inv {d_in d_h d_out : ℕ}
    (W₂ : Matrix (Fin d_out) (Fin d_h) ℝ)
    (W₁ : Matrix (Fin d_h) (Fin d_in) ℝ)
    (b₁ : Fin d_h → ℝ) {c : ℝ} (hc : 0 < c) (x : Fin d_in → ℝ) :
    twoLayerNetWithBias (c⁻¹ • W₂) (c • W₁) (c • b₁) x = twoLayerNetWithBias W₂ W₁ b₁ x := by
  funext i
  simp only [twoLayerNetWithBias, mulVec, dotProduct, Matrix.smul_apply, Pi.smul_apply, smul_eq_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hrow : (∑ k : Fin d_in, c * W₁ j k * x k) + c * b₁ j =
      c * ((∑ k : Fin d_in, W₁ j k * x k) + b₁ j) := by
    rw [mul_add, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun k _ => by ring
  rw [hrow, relu_pos_hom hc.le]
  field_simp [hc.ne']

/-! ### Part 2: Balanced-Norm (Coulomb) Gauge Rebalancing -/

/-- Squared Frobenius norm `‖A‖_F² = ∑_{i, j} A_{ij}²`. -/
def frobNormSq {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, (A i j) ^ 2

/-- Frobenius norm `‖A‖_F = √(‖A‖_F²)`. -/
noncomputable def frobNorm {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  Real.sqrt (frobNormSq A)

lemma frobNormSq_nonneg {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : 0 ≤ frobNormSq A := by
  unfold frobNormSq
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg (A i j)

lemma frobNormSq_eq_zero_iff {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    frobNormSq A = 0 ↔ A = 0 := by
  constructor
  · intro h
    unfold frobNormSq at h
    have hi := (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
      Finset.sum_nonneg fun j _ => sq_nonneg (A i j)).mp h
    ext i j
    have hj := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (A i j)).mp
      (hi i (Finset.mem_univ i)) j (Finset.mem_univ j)
    exact sq_eq_zero_iff.mp hj
  · rintro rfl
    simp [frobNormSq]

lemma frobNormSq_pos_of_ne_zero {m n : ℕ} {A : Matrix (Fin m) (Fin n) ℝ} (hA : A ≠ 0) :
    0 < frobNormSq A :=
  lt_of_le_of_ne (frobNormSq_nonneg A) (Ne.symm (mt (frobNormSq_eq_zero_iff A).mp hA))

lemma frobNorm_pos_of_ne_zero {m n : ℕ} {A : Matrix (Fin m) (Fin n) ℝ} (hA : A ≠ 0) :
    0 < frobNorm A :=
  Real.sqrt_pos.mpr (frobNormSq_pos_of_ne_zero hA)

lemma frobNorm_sq {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    (frobNorm A) ^ 2 = frobNormSq A :=
  Real.sq_sqrt (frobNormSq_nonneg A)

lemma frobNormSq_smul {m n : ℕ} (c : ℝ) (A : Matrix (Fin m) (Fin n) ℝ) :
    frobNormSq (c • A) = c ^ 2 * frobNormSq A := by
  unfold frobNormSq
  simp only [Matrix.smul_apply, smul_eq_mul, mul_pow]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]

/-- Optimal Balanced-Norm (Coulomb gauge) scale factor `c* = √(‖W₂‖_F / ‖W₁‖_F)`. -/
noncomputable def rebalanceFactor {d_in d_h d_out : ℕ}
    (W₂ : Matrix (Fin d_out) (Fin d_h) ℝ)
    (W₁ : Matrix (Fin d_h) (Fin d_in) ℝ) : ℝ :=
  Real.sqrt (frobNorm W₂ / frobNorm W₁)

lemma rebalanceFactor_pos {d_in d_h d_out : ℕ}
    {W₂ : Matrix (Fin d_out) (Fin d_h) ℝ} {W₁ : Matrix (Fin d_h) (Fin d_in) ℝ}
    (hW₂ : W₂ ≠ 0) (hW₁ : W₁ ≠ 0) :
    0 < rebalanceFactor W₂ W₁ :=
  Real.sqrt_pos.mpr (div_pos (frobNorm_pos_of_ne_zero hW₂) (frobNorm_pos_of_ne_zero hW₁))

/-- **Theorem 3.2a (Rebalancing Preserves Network Function)**:
Rebalancing by `c*` leaves `twoLayerNet` identically unchanged. -/
theorem rebalance_preserves_net {d_in d_h d_out : ℕ}
    {W₂ : Matrix (Fin d_out) (Fin d_h) ℝ} {W₁ : Matrix (Fin d_h) (Fin d_in) ℝ}
    (hW₂ : W₂ ≠ 0) (hW₁ : W₁ ≠ 0) (x : Fin d_in → ℝ) :
    twoLayerNet ((rebalanceFactor W₂ W₁)⁻¹ • W₂) (rebalanceFactor W₂ W₁ • W₁) x =
      twoLayerNet W₂ W₁ x :=
  twoLayerNet_scale_gauge_inv W₂ W₁ (rebalanceFactor_pos hW₂ hW₁) x

/-- **Theorem 3.2b (Exact Norm Balancing)**:
At `c = c*`, the two layers have equal Frobenius norms, both equal to `√(‖W₁‖_F ‖W₂‖_F)`. -/
theorem rebalance_balances_norms {d_in d_h d_out : ℕ}
    {W₂ : Matrix (Fin d_out) (Fin d_h) ℝ} {W₁ : Matrix (Fin d_h) (Fin d_in) ℝ}
    (hW₂ : W₂ ≠ 0) (hW₁ : W₁ ≠ 0) :
    frobNormSq (rebalanceFactor W₂ W₁ • W₁) = frobNorm W₁ * frobNorm W₂ ∧
      frobNormSq ((rebalanceFactor W₂ W₁)⁻¹ • W₂) = frobNorm W₁ * frobNorm W₂ := by
  have h1 : 0 < frobNorm W₁ := frobNorm_pos_of_ne_zero hW₁
  have h2 : 0 < frobNorm W₂ := frobNorm_pos_of_ne_zero hW₂
  have hc2 : (rebalanceFactor W₂ W₁) ^ 2 = frobNorm W₂ / frobNorm W₁ :=
    Real.sq_sqrt (div_nonneg h2.le h1.le)
  constructor
  · rw [frobNormSq_smul, hc2, ← frobNorm_sq W₁]
    field_simp [h1.ne']
  · rw [frobNormSq_smul, inv_pow, hc2, ← frobNorm_sq W₂]
    field_simp [h1.ne', h2.ne']

/-- **Theorem 3.2c (AM-GM Energy Minimality of Balanced-Norm Gauge)**:
For every `c > 0`, the balanced-norm gauge `c*` achieves the global minimum of
`‖c W₁‖_F² + ‖c⁻¹ W₂‖_F²`, with equality if and only if `c = c*` (i.e. `‖c W₁‖_F = ‖c⁻¹ W₂‖_F`). -/
theorem rebalance_minimizes_total_norm_sq {d_in d_h d_out : ℕ}
    {W₂ : Matrix (Fin d_out) (Fin d_h) ℝ} {W₁ : Matrix (Fin d_h) (Fin d_in) ℝ}
    (hW₂ : W₂ ≠ 0) (hW₁ : W₁ ≠ 0) {c : ℝ} (hc : 0 < c) :
    frobNormSq (rebalanceFactor W₂ W₁ • W₁) + frobNormSq ((rebalanceFactor W₂ W₁)⁻¹ • W₂) ≤
      frobNormSq (c • W₁) + frobNormSq (c⁻¹ • W₂) := by
  rcases rebalance_balances_norms hW₂ hW₁ with ⟨hl, hr⟩
  rw [hl, hr, frobNormSq_smul, frobNormSq_smul, ← frobNorm_sq W₁, ← frobNorm_sq W₂]
  have hsq : 0 ≤ (c * frobNorm W₁ - c⁻¹ * frobNorm W₂) ^ 2 := sq_nonneg _
  have hcancel : c * frobNorm W₁ * (c⁻¹ * frobNorm W₂) = frobNorm W₁ * frobNorm W₂ := by
    have hcne : c ≠ 0 := hc.ne'
    field_simp [hcne]
  nlinarith

/-- Equality holds in `rebalance_minimizes_total_norm_sq` iff `c = rebalanceFactor W₂ W₁`. -/
theorem rebalance_minimizes_eq_iff {d_in d_h d_out : ℕ}
    {W₂ : Matrix (Fin d_out) (Fin d_h) ℝ} {W₁ : Matrix (Fin d_h) (Fin d_in) ℝ}
    (hW₂ : W₂ ≠ 0) (hW₁ : W₁ ≠ 0) {c : ℝ} (hc : 0 < c) :
    frobNormSq (c • W₁) + frobNormSq (c⁻¹ • W₂) =
        frobNormSq (rebalanceFactor W₂ W₁ • W₁) + frobNormSq ((rebalanceFactor W₂ W₁)⁻¹ • W₂) ↔
      c = rebalanceFactor W₂ W₁ := by
  have h1 : 0 < frobNorm W₁ := frobNorm_pos_of_ne_zero hW₁
  have h2 : 0 < frobNorm W₂ := frobNorm_pos_of_ne_zero hW₂
  have hcstar : 0 < rebalanceFactor W₂ W₁ := rebalanceFactor_pos hW₂ hW₁
  rcases rebalance_balances_norms hW₂ hW₁ with ⟨hl, hr⟩
  constructor
  · intro heq
    rw [hl, hr, frobNormSq_smul, frobNormSq_smul, ← frobNorm_sq W₁, ← frobNorm_sq W₂] at heq
    have hdiff : (c * frobNorm W₁ - c⁻¹ * frobNorm W₂) ^ 2 = 0 := by
      have hcancel : c * frobNorm W₁ * (c⁻¹ * frobNorm W₂) = frobNorm W₁ * frobNorm W₂ := by
        field_simp [hc.ne']
      nlinarith
    have hzero : c * frobNorm W₁ = c⁻¹ * frobNorm W₂ := sub_eq_zero.mp (sq_eq_zero_iff.mp hdiff)
    have hcsq : c ^ 2 = (rebalanceFactor W₂ W₁) ^ 2 := by
      rw [rebalanceFactor, Real.sq_sqrt (div_nonneg h2.le h1.le)]
      have : c ^ 2 * frobNorm W₁ = frobNorm W₂ := by
        calc
          c ^ 2 * frobNorm W₁ = c * (c * frobNorm W₁) := by ring
          _ = c * (c⁻¹ * frobNorm W₂) := by rw [hzero]
          _ = frobNorm W₂ := by field_simp [hc.ne']
      exact (eq_div_iff h1.ne').mpr this
    nlinarith
  · rintro rfl
    rfl

/-! ### Part 3: Gauge-Orbit Tangent Orthogonality & Continuous Noether Conservation -/

section Noether

variable {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂]

/-- Inner product linear functional `d ↦ G₁ ⬝ᵥ d.1 + G₂ ⬝ᵥ d.2` representing
the Fréchet derivative of a smooth loss `L` with Euclidean gradient `(G₁, G₂)`. -/
noncomputable def gradCLM (G₁ : ι₁ → ℝ) (G₂ : ι₂ → ℝ) :
    ((ι₁ → ℝ) × (ι₂ → ℝ)) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun d => G₁ ⬝ᵥ d.1 + G₂ ⬝ᵥ d.2
      map_add' := fun a b => by
        simp only [Prod.fst_add, Prod.snd_add, dotProduct_add]
        ring
      map_smul' := fun r a => by
        simp only [Prod.smul_fst, Prod.smul_snd, dotProduct_smul, smul_eq_mul, RingHom.id_apply]
        ring }

@[simp]
lemma gradCLM_apply (G₁ : ι₁ → ℝ) (G₂ : ι₂ → ℝ) (d : (ι₁ → ℝ) × (ι₂ → ℝ)) :
    gradCLM G₁ G₂ d = G₁ ⬝ᵥ d.1 + G₂ ⬝ᵥ d.2 := by
  simp [gradCLM]

lemma hasDerivAt_smul_const {ι : Type*} [Fintype ι] {f : ℝ → ℝ} {f' t : ℝ}
    (hf : HasDerivAt f f' t) (v : ι → ℝ) :
    HasDerivAt (fun s => f s • v) (f' • v) t := by
  rw [hasDerivAt_pi]
  intro i
  simpa [mul_comm] using hf.mul_const (v i)

/-- **Theorem 3.3a (Gauge-Orbit Tangent Orthogonality)**:
If a loss `L` is invariant along the continuous scale-gauge orbit
`t ↦ (e^t W₁, e^{-t} W₂)` and has gradient `(G₁, G₂)` at `(W₁, W₂)`, then the
directional derivative along the orbit tangent `(W₁, -W₂)` vanishes identically:
`G₁ ⬝ᵥ W₁ - G₂ ⬝ᵥ W₂ = 0`. -/
theorem gauge_orbit_tangent_orthogonality
    {L : (ι₁ → ℝ) × (ι₂ → ℝ) → ℝ}
    {W₁ G₁ : ι₁ → ℝ} {W₂ G₂ : ι₂ → ℝ}
    (hinv : ∀ t : ℝ, L (Real.exp t • W₁, Real.exp (-t) • W₂) = L (W₁, W₂))
    (hgrad : HasFDerivAt L (gradCLM G₁ G₂) (W₁, W₂)) :
    G₁ ⬝ᵥ W₁ - G₂ ⬝ᵥ W₂ = 0 := by
  have h1 : HasDerivAt (fun t : ℝ => Real.exp t • W₁) W₁ (0 : ℝ) := by
    have hexp : HasDerivAt Real.exp 1 (0 : ℝ) := by simpa using Real.hasDerivAt_exp (0 : ℝ)
    simpa using hasDerivAt_smul_const hexp W₁
  have h2 : HasDerivAt (fun t : ℝ => Real.exp (-t) • W₂) (-W₂) (0 : ℝ) := by
    have hneg : HasDerivAt (fun t : ℝ => Real.exp (-t)) (-1) (0 : ℝ) := by
      simpa using (hasDerivAt_neg (0 : ℝ)).exp
    simpa using hasDerivAt_smul_const hneg W₂
  have horbit :
      HasDerivAt (fun t : ℝ => (Real.exp t • W₁, Real.exp (-t) • W₂)) (W₁, -W₂) (0 : ℝ) :=
    h1.prodMk h2
  have h0 : (Real.exp (0 : ℝ) • W₁, Real.exp (-(0 : ℝ)) • W₂) = (W₁, W₂) := by simp
  have hcomp : HasDerivAt (fun t : ℝ => L (Real.exp t • W₁, Real.exp (-t) • W₂))
      (gradCLM G₁ G₂ (W₁, -W₂)) (0 : ℝ) := by
    rw [← h0] at hgrad
    exact hgrad.comp_hasDerivAt (0 : ℝ) horbit
  have hconst : HasDerivAt (fun t : ℝ => L (Real.exp t • W₁, Real.exp (-t) • W₂)) 0 (0 : ℝ) := by
    have hfun : (fun t : ℝ => L (Real.exp t • W₁, Real.exp (-t) • W₂)) = fun _ => L (W₁, W₂) :=
      funext hinv
    rw [hfun]
    exact hasDerivAt_const (0 : ℝ) (L (W₁, W₂))
  have heq := hcomp.unique hconst
  simp only [gradCLM_apply, dotProduct_neg] at heq
  linarith

lemma hasDerivAt_sqNorm {ι : Type*} [Fintype ι] {W W' : ℝ → (ι → ℝ)} {t : ℝ}
    (hW : HasDerivAt W (W' t) t) :
    HasDerivAt (fun s => W s ⬝ᵥ W s) (2 * (W t ⬝ᵥ W' t)) t := by
  have hcoord : ∀ i : ι, HasDerivAt (fun s => W s i * W s i) (2 * (W t i * W' t i)) t := by
    intro i
    have hi : HasDerivAt (fun s => W s i) (W' t i) t := (hasDerivAt_pi.mp hW) i
    convert hi.mul hi using 1
    ring
  have hsum := HasDerivAt.fun_sum (u := (Finset.univ : Finset ι)) fun i _ => hcoord i
  have hval : 2 * (W t ⬝ᵥ W' t) = ∑ i : ι, 2 * (W t i * W' t i) := by
    unfold dotProduct
    rw [Finset.mul_sum]
  rw [hval]
  exact hsum

/-- **Theorem 3.3b (Continuous Noether Conservation Law)**:
Under continuous gradient flow `Ẇ₁ = -G₁`, `Ẇ₂ = -G₂` of any smooth
scale-gauge-invariant loss `L`, the squared-norm imbalance
`Q(t) = ‖W₁(t)‖² - ‖W₂(t)‖²` is strictly conserved for all `t ∈ ℝ`. -/
theorem gradient_flow_noether_conservation
    {L : (ι₁ → ℝ) × (ι₂ → ℝ) → ℝ}
    {W₁ G₁ : ℝ → (ι₁ → ℝ)} {W₂ G₂ : ℝ → (ι₂ → ℝ)}
    (hinv : ∀ (w₁ : ι₁ → ℝ) (w₂ : ι₂ → ℝ) (s : ℝ),
      L (Real.exp s • w₁, Real.exp (-s) • w₂) = L (w₁, w₂))
    (hgrad : ∀ t : ℝ, HasFDerivAt L (gradCLM (G₁ t) (G₂ t)) (W₁ t, W₂ t))
    (hflow₁ : ∀ t : ℝ, HasDerivAt W₁ (-(G₁ t)) t)
    (hflow₂ : ∀ t : ℝ, HasDerivAt W₂ (-(G₂ t)) t)
    (t : ℝ) :
    W₁ t ⬝ᵥ W₁ t - W₂ t ⬝ᵥ W₂ t = W₁ 0 ⬝ᵥ W₁ 0 - W₂ 0 ⬝ᵥ W₂ 0 := by
  let Q : ℝ → ℝ := fun s => W₁ s ⬝ᵥ W₁ s - W₂ s ⬝ᵥ W₂ s
  have hderiv : ∀ s : ℝ, HasDerivAt Q 0 s := by
    intro s
    have hd1 := hasDerivAt_sqNorm (W' := fun r => -(G₁ r)) (hflow₁ s)
    have hd2 := hasDerivAt_sqNorm (W' := fun r => -(G₂ r)) (hflow₂ s)
    have hsub := hd1.sub hd2
    have horth := gauge_orbit_tangent_orthogonality (hinv (W₁ s) (W₂ s)) (hgrad s)
    convert hsub using 1
    simp only [dotProduct_neg, dotProduct_comm (W₁ s) (G₁ s), dotProduct_comm (W₂ s) (G₂ s)]
    linarith
  have hdiff : Differentiable ℝ Q := fun s => (hderiv s).differentiableAt
  have hzero : ∀ s : ℝ, deriv Q s = 0 := fun s => (hderiv s).deriv
  exact is_const_of_deriv_eq_zero hdiff hzero t 0

end Noether

end CosmicLossGeometry.Gauge
