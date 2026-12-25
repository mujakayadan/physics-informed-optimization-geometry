module

public import CosmicLossGeometry.Gauge
public import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# Local gauge projection and horizontal steering

All vectors belong to one real inner-product block. The gauge generators must be
pairwise orthogonal, as happens for disjoint hidden-unit scaling actions. They
may vanish. "Horizontal" means orthogonal to the specified generators in this
metric. The signed gradient component need not point downhill.
-/

@[expose] public section

noncomputable section

namespace CosmicLossGeometry.Symmetry

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]

/-- The directional derivative vanishes on a differentiable constant-loss orbit. -/
theorem orbit_orthogonal {loss : E → ℝ} {path : ℝ → E} {s g : E} {D : E →L[ℝ] ℝ}
    (horbit : HasDerivAt path s 0)
    (hinv : ∀ t, loss (path t) = loss (path 0))
    (hd : HasFDerivAt loss D (path 0))
    (hg : ∀ z, D z = ⟪g, z⟫) : ⟪g, s⟫ = 0 := by
  have h : HasDerivAt (fun t => loss (path t)) (D s) 0 :=
    hd.comp_hasDerivAt 0 horbit
  rw [show (fun t => loss (path t)) = (fun _ : ℝ => loss (path 0)) from funext hinv] at h
  rw [← hg]
  exact h.unique (hasDerivAt_const (0 : ℝ) (loss (path 0)))

/-- Projection onto the span of one vector. The zero span takes the zero projection. -/
def along (x v : E) : E := (⟪x, v⟫ / ⟪x, x⟫) • x

@[simp] theorem along_zero (v : E) : along 0 v = 0 := by simp [along]

theorem along_slope (x v : E) : ⟪x, along x v⟫ = ⟪x, v⟫ := by
  by_cases h : x = 0
  · simp [h]
  rw [along, real_inner_smul_right, div_mul_cancel₀ _ (inner_self_ne_zero.mpr h)]

/-- Unnormalized gauge generators for a single block. -/
structure Frame (ι E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  axis : ι → E
  orth : ∀ i j, i ≠ j → ⟪axis i, axis j⟫ = 0

namespace Frame

variable (S : Frame ι E)

/-- Sum of mutually orthogonal line projections. -/
def vertical (v : E) : E := ∑ i, along (S.axis i) v

def horizontal (v : E) : E := v - S.vertical v

def normal (g v : E) : E := along (S.horizontal g) v

def residual (g v : E) : E := S.horizontal v - S.normal g v

theorem axis_vertical (v : E) (i : ι) : ⟪S.axis i, S.vertical v⟫ = ⟪S.axis i, v⟫ := by
  rw [vertical, inner_sum, Finset.sum_eq_single i]
  · exact along_slope _ _
  · intro j _ h
    rw [along, real_inner_smul_right, S.orth i j h.symm, mul_zero]
  · simp

theorem axis_horizontal (v : E) (i : ι) : ⟪S.axis i, S.horizontal v⟫ = 0 := by
  rw [horizontal, inner_sub_right, S.axis_vertical, sub_self]

theorem vertical_orthogonal {w : E} (hw : ∀ i, ⟪S.axis i, w⟫ = 0) (v : E) :
    ⟪S.vertical v, w⟫ = 0 := by
  simp [vertical, sum_inner, along, real_inner_smul_left, hw]

theorem vertical_vanishes {v : E} (hv : ∀ i, ⟪S.axis i, v⟫ = 0) : S.vertical v = 0 := by
  simp [vertical, along, hv]

theorem axis_normal (g v : E) (i : ι) : ⟪S.axis i, S.normal g v⟫ = 0 := by
  rw [normal, along, real_inner_smul_right, S.axis_horizontal, mul_zero]

theorem axis_residual (g v : E) (i : ι) : ⟪S.axis i, S.residual g v⟫ = 0 := by
  rw [residual, inner_sub_right, S.axis_horizontal, S.axis_normal, sub_zero]

theorem residual_tangent (g v : E) : ⟪S.horizontal g, S.residual g v⟫ = 0 := by
  have h := S.vertical_orthogonal (S.axis_horizontal g) v
  rw [real_inner_comm] at h
  rw [residual, inner_sub_right, normal, along_slope]
  change ⟪S.horizontal g, v - S.vertical v⟫ - _ = 0
  rw [inner_sub_right, h, sub_zero, sub_self]

theorem reconstruct (g v : E) : S.normal g v + S.vertical v + S.residual g v = v := by
  unfold residual horizontal
  abel

theorem pairwise_orthogonal (g v : E) :
    ⟪S.vertical v, S.normal g v⟫ = 0 ∧
    ⟪S.vertical v, S.residual g v⟫ = 0 ∧
    ⟪S.normal g v, S.residual g v⟫ = 0 := by
  refine ⟨S.vertical_orthogonal (S.axis_normal g v) v,
    S.vertical_orthogonal (S.axis_residual g v) v, ?_⟩
  rw [normal, along, real_inner_smul_left, S.residual_tangent, mul_zero]

private lemma orthogonal_energy {x y : E} (h : ⟪x, y⟫ = 0) :
    ‖x + y‖^2 = ‖x‖^2 + ‖y‖^2 := by
  simpa only [pow_two] using norm_add_sq_eq_norm_sq_add_norm_sq_real h

theorem pythagoras (g v : E) :
    ‖v‖^2 = ‖S.normal g v‖^2 + ‖S.vertical v‖^2 + ‖S.residual g v‖^2 := by
  obtain ⟨h₁, h₂, h₃⟩ := S.pairwise_orthogonal g v
  rw [real_inner_comm] at h₁
  have h : ⟪S.normal g v + S.vertical v, S.residual g v⟫ = 0 := by
    rw [inner_add_left, h₂, h₃, add_zero]
  rw [← orthogonal_energy h₁,
    ← orthogonal_energy h, S.reconstruct]

/-- A horizontal vector orthogonal to the horizontal gradient has zero first-order work. -/
theorem tangent_slope {g w : E} (hw : ∀ i, ⟪S.axis i, w⟫ = 0)
    (ht : ⟪S.horizontal g, w⟫ = 0) : ⟪g, w⟫ = 0 := by
  rwa [horizontal, inner_sub_left, S.vertical_orthogonal hw, sub_zero] at ht

theorem residual_slope (g v : E) : ⟪g, S.residual g v⟫ = 0 :=
  S.tangent_slope (S.axis_residual g v) (S.residual_tangent g v)

/-- The cost of dropping the symmetry component for an arbitrary gradient. -/
theorem normal_slope (g v : E) : ⟪g, S.normal g v⟫ = ⟪g, v⟫ - ⟪g, S.vertical v⟫ := by
  have h := congrArg (fun z => ⟪g, z⟫) (S.reconstruct g v)
  simp only [inner_add_right, S.residual_slope, add_zero] at h
  exact eq_sub_of_add_eq h

/-- Identity on the gradient direction and a linear combination within the
horizontal tangent space. The coefficients need not describe a rotation. -/
def steer (g v w : E) (a b : ℝ) : E := S.normal g v + (a • S.residual g v + b • w)

theorem steer_slope {g w : E} (hw : ∀ i, ⟪S.axis i, w⟫ = 0)
    (ht : ⟪S.horizontal g, w⟫ = 0) (v : E) (a b : ℝ) :
    ⟪g, S.steer g v w a b⟫ = ⟪g, v⟫ - ⟪g, S.vertical v⟫ := by
  rw [steer, inner_add_right, inner_add_right, real_inner_smul_right, real_inner_smul_right,
    S.residual_slope, S.tangent_slope hw ht, mul_zero, mul_zero, add_zero, add_zero, S.normal_slope]

theorem steer_exact {g w : E} (hg : ∀ i, ⟪S.axis i, g⟫ = 0)
    (hw : ∀ i, ⟪S.axis i, w⟫ = 0) (ht : ⟪S.horizontal g, w⟫ = 0)
    (v : E) (a b : ℝ) : ⟪g, S.steer g v w a b⟫ = ⟪g, v⟫ := by
  rw [S.steer_slope hw ht, real_inner_comm (S.vertical v) g, S.vertical_orthogonal hg, sub_zero]

theorem steer_horizontal {w : E} (hw : ∀ i, ⟪S.axis i, w⟫ = 0)
    (g v : E) (a b : ℝ) (i : ι) : ⟪S.axis i, S.steer g v w a b⟫ = 0 := by
  simp [steer, inner_add_right, real_inner_smul_right, S.axis_normal, S.axis_residual, hw]

/-- For two orthogonal, equal-length tangent vectors, an ordinary plane
rotation retains exactly the horizontal part of the proposed step energy. -/
theorem steer_energy {g v w : E} {a b : ℝ} (ht : ⟪S.horizontal g, w⟫ = 0)
    (ho : ⟪S.residual g v, w⟫ = 0) (hn : ‖w‖ = ‖S.residual g v‖)
    (hab : a^2 + b^2 = 1) :
    ‖S.steer g v w a b‖^2 = ‖v‖^2 - ‖S.vertical v‖^2 := by
  have h : ⟪S.normal g v, a • S.residual g v + b • w⟫ = 0 := by
    simp [normal, along, inner_add_right, real_inner_smul_left, real_inner_smul_right,
      ht, S.residual_tangent]
  have h' : ⟪a • S.residual g v, b • w⟫ = 0 := by
    simp [real_inner_smul_left, real_inner_smul_right, ho]
  rw [steer, orthogonal_energy h,
    orthogonal_energy h', norm_smul, norm_smul, hn,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs, S.pythagoras g v]
  linear_combination ‖S.residual g v‖^2 * hab

theorem cayley_coefficients (t : ℝ) :
    ((1 - t^2) / (1 + t^2))^2 + (2*t / (1 + t^2))^2 = 1 := by
  have h : 1 + t^2 ≠ 0 := by positivity
  field_simp
  ring

variable {κ : Type*} [Fintype κ]

/-- Summed sample slopes cancel when the sample gradients sum to a multiple
of the gradient used for splitting. This includes sum and mean losses. -/
theorem sample_slope_sum {g : E} {samples : κ → E} {c : ℝ}
    (hbatch : (∑ i, samples i) = c • g) (v : E) :
    (∑ i, ⟪samples i, S.residual g v⟫) = 0 := by
  rw [← sum_inner, hbatch, real_inner_smul_left, S.residual_slope, mul_zero]

/-- A nontrivial batch-tangent residual trades first-order loss across samples.
The signs concern directional derivatives, not finite changes in sample loss. -/
theorem sample_slope_signs {g v : E} {samples : κ → E} {c : ℝ}
    (hbatch : (∑ i, samples i) = c • g)
    (hne : ∃ i, ⟪samples i, S.residual g v⟫ ≠ 0) :
    (∃ i, 0 < ⟪samples i, S.residual g v⟫) ∧
    (∃ j, ⟪samples j, S.residual g v⟫ < 0) := by
  have hsum := S.sample_slope_sum hbatch v
  obtain ⟨k, hk⟩ := hne
  constructor
  · by_contra h
    push Not at h
    exact hk ((Finset.sum_eq_zero_iff_of_nonpos (fun i _ => h i)).mp hsum k (Finset.mem_univ k))
  · by_contra h
    push Not at h
    exact hk ((Finset.sum_eq_zero_iff_of_nonneg (fun i _ => h i)).mp hsum k (Finset.mem_univ k))

end Frame
end CosmicLossGeometry.Symmetry
end
