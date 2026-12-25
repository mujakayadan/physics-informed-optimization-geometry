module

public import CosmicLossGeometry.Symmetry
import Mathlib.Tactic

/-!
# Reference-directed residual exploration

The primary gradient fixes the normal and a finite orthogonal gauge family
fixes the vertical space. A second gradient selects a residual in the
remaining ball. Keeping the original vertical component makes the primary
slope identity independent of exact gauge invariance.
-/

@[expose] public section

noncomputable section

namespace CosmicLossGeometry.Symmetry.Frame

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]
variable (S : Frame ι E)

/-- Tangency to the minibatch loss together with orthogonality to all gauges. -/
def Admissible (g w : E) : Prop :=
  (∀ i, ⟪S.axis i, w⟫ = 0) ∧ ⟪S.horizontal g, w⟫ = 0

theorem residual_admissible (g v : E) : S.Admissible g (S.residual g v) :=
  ⟨S.axis_residual g v, S.residual_tangent g v⟩

theorem projected_work {g w : E} (hw : S.Admissible g w) (k : E) :
    ⟪S.residual g k, w⟫ = ⟪k, w⟫ := by
  rw [residual, inner_sub_left, normal, along, real_inner_smul_left, hw.2, mul_zero,
    sub_zero, horizontal, inner_sub_left, S.vertical_orthogonal hw.1, sub_zero]

/-- The null reference projection is a tie. Keep the existing residual. -/
def target (g k v : E) : E :=
  if ‖S.residual g k‖ = 0 then S.residual g v
  else (-(‖S.residual g v‖ / ‖S.residual g k‖)) • S.residual g k

theorem target_admissible (g k v : E) : S.Admissible g (S.target g k v) := by
  unfold target
  split
  · exact S.residual_admissible g v
  · simp [Admissible, real_inner_smul_right, S.axis_residual, S.residual_tangent]

theorem target_norm (g k v : E) : ‖S.target g k v‖ = ‖S.residual g v‖ := by
  unfold target
  split
  · rfl
  · rename_i h
    rw [norm_smul, norm_neg, Real.norm_eq_abs, abs_of_nonneg (by positivity),
      div_mul_cancel₀ _ h]

theorem target_work (g k v : E) :
    ⟪k, S.target g k v⟫ = -(‖S.residual g k‖ * ‖S.residual g v‖) := by
  rw [← S.projected_work (S.target_admissible g k v) k]
  unfold target
  split
  · rename_i h
    rw [norm_eq_zero.mp h, inner_zero_left, norm_zero, zero_mul, neg_zero]
  · rename_i h
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp

/-- Optimal first-order reference work over the admissible residual ball. -/
theorem target_optimal {g v w : E} (hw : S.Admissible g w)
    (hball : ‖w‖ ≤ ‖S.residual g v‖) (k : E) :
    ⟪k, S.target g k v⟫ ≤ ⟪k, w⟫ := by
  rw [S.target_work, ← S.projected_work hw k]
  exact (neg_le_neg (mul_le_mul_of_nonneg_left hball (norm_nonneg _))).trans
    (neg_le_of_abs_le (abs_real_inner_le_norm _ _))

def blend (g k v : E) (a : ℝ) : E :=
  (1 - a) • S.residual g v + a • S.target g k v

def guided (g k v : E) (a : ℝ) : E :=
  v + S.blend g k v a - S.residual g v

theorem blend_admissible (g k v : E) (a : ℝ) : S.Admissible g (S.blend g k v a) := by
  have ht := S.target_admissible g k v
  simp [Admissible, blend, inner_add_right, real_inner_smul_right,
    S.axis_residual, S.residual_tangent, ht.1, ht.2]

theorem blend_norm (g k v : E) {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) :
    ‖S.blend g k v a‖ ≤ ‖S.residual g v‖ := by
  unfold blend
  apply (norm_add_le _ _).trans
  rw [norm_smul, norm_smul, S.target_norm, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_nonneg ha.1, abs_of_nonneg (sub_nonneg.mpr ha.2)]
  exact le_of_eq (by ring)

theorem guided_primary (g k v : E) (a : ℝ) : ⟪g, S.guided g k v a⟫ = ⟪g, v⟫ := by
  have h := S.blend_admissible g k v a
  rw [guided, inner_sub_right, inner_add_right, S.tangent_slope h.1 h.2, S.residual_slope,
    add_zero, sub_zero]

theorem guided_axis (g k v : E) (a : ℝ) (i : ι) :
    ⟪S.axis i, S.guided g k v a⟫ = ⟪S.axis i, v⟫ := by
  rw [guided, inner_sub_right, inner_add_right, (S.blend_admissible g k v a).1,
    S.axis_residual, add_zero, sub_zero]

theorem guided_reference (g k v : E) {a : ℝ} (ha : 0 ≤ a) :
    ⟪k, S.guided g k v a⟫ ≤ ⟪k, v⟫ := by
  have h := S.target_optimal (S.residual_admissible g v) (le_refl _) k
  rw [guided, inner_sub_right, inner_add_right, blend, inner_add_right,
    real_inner_smul_right, real_inner_smul_right]
  linarith only [mul_le_mul_of_nonneg_left h ha]

theorem guided_delta (g k v : E) (a : ℝ) :
    S.guided g k v a - v = a • (S.target g k v - S.residual g v) := by
  rw [guided, blend, sub_smul, one_smul, smul_sub]
  abel

theorem delta_admissible (g k v : E) (a : ℝ) :
    S.Admissible g (S.guided g k v a - v) := by
  have ht := S.target_admissible g k v
  simp [Admissible, S.guided_delta, real_inner_smul_right, inner_sub_right,
    S.axis_residual, S.residual_tangent, ht.1, ht.2]

/-- Linear improvement predicted on the reference batch, before interpolation. -/
def gain (g k v : E) : ℝ := ‖S.residual g k‖ * ‖S.residual g v‖ + ⟪k, S.residual g v⟫

theorem gain_nonneg (g k v : E) : 0 ≤ S.gain g k v := by
  have h := S.target_optimal (S.residual_admissible g v) (le_refl _) k
  rw [S.target_work] at h
  unfold gain
  linarith

theorem reference_delta (g k v : E) (a : ℝ) :
    ⟪k, S.guided g k v a - v⟫ = -a * S.gain g k v := by
  rw [S.guided_delta, real_inner_smul_right, inner_sub_right, S.target_work, gain]
  ring

/-- Chord interpolation sacrifices energy in the interior but preserves it at both ends. -/
theorem guided_energy (g k v : E) (a : ℝ) :
    ‖S.guided g k v a‖^2 = ‖v‖^2 -
      a * (1 - a) * ‖S.target g k v - S.residual g v‖^2 := by
  have ht := S.projected_work (S.target_admissible g k v) v
  have hr := S.projected_work (S.residual_admissible g v) v
  have heq : S.guided g k v a = v + a • (S.target g k v - S.residual g v) := by
    rw [← S.guided_delta]
    abel
  rw [heq, norm_add_sq_real, real_inner_smul_right, inner_sub_right, ← ht, ← hr,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, norm_sub_sq_real,
    S.target_norm, real_inner_comm (S.target g k v), real_inner_self_eq_norm_sq]
  ring

theorem guided_norm (g k v : E) {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) :
    ‖S.guided g k v a‖ ≤ ‖v‖ := by
  have h : ‖S.guided g k v a‖^2 ≤ ‖v‖^2 := by
    rw [S.guided_energy]
    exact sub_le_self _ (mul_nonneg (mul_nonneg ha.1 (sub_nonneg.mpr ha.2)) (sq_nonneg _))
  nlinarith [norm_nonneg v]

/-- The unseen gradient may differ arbitrarily in normal and gauge components.
Only its projected discrepancy enters this deterministic slope bound. -/
theorem transfer_bound (g k v z : E) (a : ℝ) :
    ⟪z, S.guided g k v a - v⟫ ≤
      -a * S.gain g k v + ‖S.residual g (z - k)‖ * ‖S.guided g k v a - v‖ := by
  have h := real_inner_le_norm (S.residual g (z - k)) (S.guided g k v a - v)
  rw [S.projected_work (S.delta_admissible g k v a), inner_sub_left, S.reference_delta] at h
  linarith only [h]

theorem transfer_strict (g k v z : E) (a : ℝ)
    (h : ‖S.residual g (z - k)‖ * ‖S.guided g k v a - v‖ < a * S.gain g k v) :
    ⟪z, S.guided g k v a⟫ < ⟪z, v⟫ := by
  have ht := S.transfer_bound g k v z a
  rw [inner_sub_right] at ht
  linarith only [ht, h]

private lemma supporting_halfspace {x y : E} (h : ‖y‖ ≤ ‖x‖) : ⟪x, y - x⟫ ≤ 0 := by
  rw [inner_sub_right, sub_nonpos, real_inner_self_eq_norm_sq, pow_two]
  exact (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left h (norm_nonneg _))

/-- An interpolated turn minimizes reference work among residuals meeting both
the attained length and the attained distance-from-initial budgets. -/
theorem blend_optimal {g k v w : E} {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1)
    (hw : S.Admissible g w) (hsize : ‖w‖ ≤ ‖S.blend g k v a‖)
    (hturn : ‖w - S.residual g v‖ ≤ ‖S.blend g k v a - S.residual g v‖) :
    ⟪k, S.blend g k v a⟫ ≤ ⟪k, w⟫ := by
  have hu := S.blend_admissible g k v a
  rw [← S.projected_work hu k, ← S.projected_work hw k]
  rcases ha.1.eq_or_lt with h | ha'
  · subst a
    simp [blend] at hturn ⊢
    rw [sub_eq_zero.mp hturn]
  by_cases hzero : ‖S.residual g k‖ = 0
  · simp [norm_eq_zero.mp hzero]
  by_cases hr : ‖S.residual g v‖ = 0
  · have hb := S.blend_norm g k v ha
    rw [hr] at hb
    replace hb := norm_eq_zero.mp (le_antisymm hb (norm_nonneg _))
    simp [hb] at hsize
    simp [hb, hsize]
  have h₁ := supporting_halfspace hsize
  have h₂ := supporting_halfspace hturn
  rw [sub_sub_sub_cancel_right] at h₂
  let u := S.blend g k v a
  let r := S.residual g v
  have combo : a • S.target g k v = a • u + (1 - a) • (u - r) := by
    rw [smul_sub, ← add_sub_assoc, ← add_smul, add_sub_cancel, one_smul]
    unfold u r blend
    abel
  have hc : ⟪a • S.target g k v, w - u⟫ ≤ 0 := by
    rw [combo, inner_add_left, real_inner_smul_left, real_inner_smul_left]
    exact add_nonpos (mul_nonpos_of_nonneg_of_nonpos ha.1 h₁)
      (mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr ha.2) h₂)
  have hpos : 0 < ‖S.residual g v‖ / ‖S.residual g k‖ :=
    div_pos (lt_of_le_of_ne (norm_nonneg _) (Ne.symm hr)) (lt_of_le_of_ne (norm_nonneg _) (Ne.symm hzero))
  rw [real_inner_smul_left, target, ite_eq_right hzero, real_inner_smul_left,
    neg_mul, mul_neg, neg_nonpos, ← mul_assoc] at hc
  exact sub_nonneg.mp (by rw [← inner_sub_right]; exact nonneg_of_mul_nonneg_right hc (mul_pos ha' hpos))

/-- Reflection of a residual about the original residual axis. -/
def mirror (r u : E) : E := (2 : ℝ) • along r u - u

theorem mirror_norm (r u : E) : ‖mirror r u‖ = ‖u‖ := by
  have h : ⟪along r u, along r u⟫ = ⟪along r u, u⟫ := by
    have aux (c : ℝ) : ⟪c • r, along r u⟫ = ⟪c • r, u⟫ := by
      rw [real_inner_smul_left, real_inner_smul_left, along_slope]
    exact aux _
  rw [real_inner_self_eq_norm_sq] at h
  have he : ‖mirror r u‖^2 = ‖u‖^2 := by
    rw [mirror, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0:ℝ) < 2),
      real_inner_smul_left, mul_pow, h]
    ring
  nlinarith [norm_nonneg (mirror r u), norm_nonneg u]

theorem mirror_travel (r u : E) : ‖mirror r u - r‖ = ‖u - r‖ := by
  have h : ⟪r, mirror r u⟫ = ⟪r, u⟫ := by
    rw [mirror, inner_sub_right, real_inner_smul_right, along_slope]
    ring
  have he : ‖mirror r u - r‖^2 = ‖u - r‖^2 := by
    rw [norm_sub_sq_real, norm_sub_sq_real, mirror_norm, real_inner_comm r (mirror r u), h,
      real_inner_comm r u]
  nlinarith [norm_nonneg (mirror r u - r), norm_nonneg (u - r)]

theorem guide_le_mirror (g k v : E) {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) :
    ⟪k, S.blend g k v a⟫ ≤ ⟪k, mirror (S.residual g v) (S.blend g k v a)⟫ := by
  refine S.blend_optimal ha ?_ (mirror_norm _ _).le (mirror_travel _ _).le
  have hu := S.blend_admissible g k v a
  simp [Admissible, mirror, along, inner_sub_right, real_inner_smul_right,
    S.axis_residual, S.residual_tangent, hu.1, hu.2]

/-- The length-only control follows the proposal's original residual direction. -/
def shrink (r u : E) : E := (‖u‖ / ‖r‖) • r

theorem shrink_norm {r u : E} (h : ‖u‖ ≤ ‖r‖) : ‖shrink r u‖ = ‖u‖ := by
  by_cases hz : ‖r‖ = 0
  · rw [hz] at h
    simp [shrink, norm_eq_zero.mp hz, le_antisymm h (norm_nonneg _)]
  rw [shrink, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), div_mul_cancel₀ _ hz]

theorem shrink_travel {r u : E} (h : ‖u‖ ≤ ‖r‖) : ‖shrink r u - r‖ ≤ ‖u - r‖ := by
  by_cases hz : ‖r‖ = 0
  · simp [shrink, norm_eq_zero.mp hz]
  have hp : 0 < ‖r‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hz)
  rw [norm_sub_rev (shrink r u), shrink, show r - (‖u‖ / ‖r‖) • r =
    (1 - ‖u‖ / ‖r‖) • r by rw [sub_smul, one_smul], norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (sub_nonneg.mpr ((div_le_one hp).mpr h)), sub_mul, one_mul,
    div_mul_cancel₀ _ hz, norm_sub_rev u]
  exact norm_sub_norm_le r u

theorem guide_le_shrink (g k v : E) {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) :
    ⟪k, S.blend g k v a⟫ ≤ ⟪k, shrink (S.residual g v) (S.blend g k v a)⟫ := by
  have h := S.blend_norm g k v ha
  refine S.blend_optimal ha ?_ (shrink_norm h).le (shrink_travel h)
  simp [Admissible, shrink, real_inner_smul_right, S.axis_residual, S.residual_tangent]

/-- No unconditional unseen-gradient improvement is possible for a nonzero turn.
The linear loss with gradient equal to the correction strictly prefers the baseline. -/
theorem transfer_counterexample (g k v : E) (a : ℝ) (hne : S.guided g k v a ≠ v) :
    ∃ z : E, ⟪z, v⟫ < ⟪z, S.guided g k v a⟫ := by
  refine ⟨S.guided g k v a - v, ?_⟩
  rw [← sub_pos, ← inner_sub_right, real_inner_self_eq_norm_sq]
  exact pow_pos (norm_pos_iff.mpr (sub_ne_zero.mpr hne)) _

/-- The oracle uses the evaluation gradient itself to select its residual.
The same interpolation amount and the same starting proposal apply on both sides. -/
theorem oracle_regret (g k v z : E) {a : ℝ} (ha : 0 ≤ a) :
    0 ≤ ⟪z, S.guided g k v a⟫ - ⟪z, S.guided g z v a⟫ ∧
    ⟪z, S.guided g k v a⟫ - ⟪z, S.guided g z v a⟫ ≤
      2 * a * ‖S.residual g v‖ * ‖S.residual g (z - k)‖ := by
  have hk := S.target_admissible g k v
  have hz := S.target_admissible g z v
  have horacle := S.target_optimal hk (S.target_norm g k v).le z
  have href := S.target_optimal hz (S.target_norm g z v).le k
  have hd : S.Admissible g (S.target g k v - S.target g z v) := by
    simp [Admissible, inner_sub_right, hk.1, hk.2, hz.1, hz.2]
  have hdist : ‖S.target g k v - S.target g z v‖ ≤ 2 * ‖S.residual g v‖ := by
    apply (norm_sub_le _ _).trans
    rw [S.target_norm, S.target_norm, two_mul]
  have h := (real_inner_le_norm (S.residual g (z - k)) (S.target g k v - S.target g z v)).trans
    (mul_le_mul_of_nonneg_left hdist (norm_nonneg _))
  rw [S.projected_work hd, inner_sub_left, inner_sub_right, inner_sub_right] at h
  have hregret : ⟪z, S.guided g k v a⟫ - ⟪z, S.guided g z v a⟫ =
      a * (⟪z, S.target g k v⟫ - ⟪z, S.target g z v⟫) := by
    simp only [guided, blend, inner_sub_right, inner_add_right, real_inner_smul_right]
    ring
  rw [hregret]
  refine ⟨mul_nonneg ha (sub_nonneg.mpr horacle), ?_⟩
  have hub : ⟪z, S.target g k v⟫ - ⟪z, S.target g z v⟫ ≤
      ‖S.residual g (z - k)‖ * (2 * ‖S.residual g v‖) := by
    linarith only [href, h]
  exact (mul_le_mul_of_nonneg_left hub ha).trans (le_of_eq (by ring))

variable {κ : Type*} [Fintype κ]

/-- Finite conditional expectation at fixed proposal, primary gradient, evaluation
gradient, frame and interpolation weight. No unbiasedness assumption is needed. -/
theorem expected_oracle_regret (g v z : E) (k : κ → E) (weight : κ → ℝ)
    (hpos : ∀ i, 0 ≤ weight i) (hmass : ∑ i, weight i = 1) {a : ℝ} (ha : 0 ≤ a) :
    (∑ i, weight i * ⟪z, S.guided g (k i) v a⟫) - ⟪z, S.guided g z v a⟫ ≤
      2 * a * ‖S.residual g v‖ * (∑ i, weight i * ‖S.residual g (z - k i)‖) := by
  calc
    _ = ∑ i, weight i * (⟪z, S.guided g (k i) v a⟫ - ⟪z, S.guided g z v a⟫) := by
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hmass, one_mul]
    _ ≤ ∑ i, (2 * a * ‖S.residual g v‖) * (weight i * ‖S.residual g (z - k i)‖) := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [mul_left_comm (2 * a * ‖S.residual g v‖)]
      exact mul_le_mul_of_nonneg_left (S.oracle_regret g (k i) v z ha).2 (hpos i)
    _ = _ := (Finset.mul_sum ..).symm

/-- A sufficient margin on the population-aligned gain over the mean projected error
for strict expected first-order improvement relative to the unmodified proposal. -/
theorem expected_transfer_strict (g v z : E) (k : κ → E) (weight : κ → ℝ)
    (hpos : ∀ i, 0 ≤ weight i) (hmass : ∑ i, weight i = 1) {a : ℝ} (ha : 0 < a)
    (hmargin : 2 * ‖S.residual g v‖ * (∑ i, weight i * ‖S.residual g (z - k i)‖) <
      S.gain g z v) :
    (∑ i, weight i * ⟪z, S.guided g (k i) v a⟫) < ⟪z, v⟫ := by
  have hb := S.expected_oracle_regret g v z k weight hpos hmass ha.le
  have he := S.reference_delta g z v a
  rw [inner_sub_right] at he
  linarith only [hb, he, mul_lt_mul_of_pos_left hmargin ha]

private lemma weighted_mean_le_rms (f weight : κ → ℝ)
    (hpos : ∀ i, 0 ≤ weight i) (hmass : ∑ i, weight i = 1) :
    (∑ i, weight i * f i) ≤ Real.sqrt (∑ i, weight i * f i ^ 2) := by
  let m := ∑ i, weight i * f i
  have h : 0 ≤ (∑ i, weight i * f i ^ 2) - m ^ 2 := by
    calc
      0 ≤ ∑ i, weight i * (f i - m) ^ 2 :=
        Finset.sum_nonneg fun i _ => mul_nonneg (hpos i) (sq_nonneg _)
      _ = ∑ i, (weight i * f i ^ 2 - (weight i * f i) * (2 * m) + weight i * m ^ 2) :=
        Finset.sum_congr rfl fun _ _ => by ring
      _ = _ := by
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul,
          hmass]
        change _ - m * (2 * m) + 1 * m ^ 2 = _
        ring
  exact Real.le_sqrt_of_sq_le (sub_nonneg.mp h)

/-- The root mean square projected discrepancy also suffices. This is valid for
any finite reference distribution, including biased or dependent draws. -/
theorem rms_transfer_strict (g v z : E) (k : κ → E) (weight : κ → ℝ)
    (hpos : ∀ i, 0 ≤ weight i) (hmass : ∑ i, weight i = 1) {a : ℝ} (ha : 0 < a)
    (hmargin : 2 * ‖S.residual g v‖ *
      Real.sqrt (∑ i, weight i * ‖S.residual g (z - k i)‖ ^ 2) < S.gain g z v) :
    (∑ i, weight i * ⟪z, S.guided g (k i) v a⟫) < ⟪z, v⟫ := by
  apply S.expected_transfer_strict g v z k weight hpos hmass ha
  exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left
    (weighted_mean_le_rms (fun i => ‖S.residual g (z - k i)‖) weight hpos hmass)
    (by positivity)) hmargin

end CosmicLossGeometry.Symmetry.Frame
end
