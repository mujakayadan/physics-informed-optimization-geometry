module

public import CosmicLossGeometry.Continuation
public import CosmicLossGeometry.FoliationPrecond
import Mathlib.Tactic

/-!
# Residual stability by two-sided magnetic rotations

The residual turns in a tangent plane with its gauge and normal components
retained. A scalar foliation lapse controls the Cayley parameter. A maximin
decision uses the signs of gains at two checkpoints. No claim about the
intervening or subsequent losses follows without additional control of drift.
-/

@[expose] public section

noncomputable section

namespace CosmicLossGeometry.Symmetry.Frame.Stability

open scoped RealInnerProductSpace

/-- The scalar specialization of the foliation speed control. -/
def lapse (u : ℝ) : ℝ := FoliationPrecond.foliationLapse 1 (fun _ : Unit => u)

theorem lapse_eq (u : ℝ) : lapse u = 1 / Real.sqrt (1 + u^2) := by
  simp [lapse, FoliationPrecond.foliationLapse, FoliationPrecond.sqNorm,
    dotProduct, pow_two]

theorem lapse_range (u : ℝ) : lapse u ∈ Set.Ioc (0 : ℝ) 1 :=
  ⟨FoliationPrecond.foliationLapse_pos one_pos _,
   FoliationPrecond.foliationLapse_le_one one_pos _⟩

inductive Direction where
  | base
  | plus
  | minus
  deriving DecidableEq

/-- Signed half-angle tangent. The baseline corresponds to the identity. -/
def parameter (cap u : ℝ) : Direction → ℝ
  | .base => 0
  | .plus => cap * lapse u
  | .minus => -(cap * lapse u)

theorem parameter_bound {cap : ℝ} (hc : 0 ≤ cap) (u : ℝ) (d : Direction) :
    |parameter cap u d| ≤ cap := by
  obtain ⟨hl, hu⟩ := lapse_range u
  have h := mul_le_of_le_one_right hc hu
  cases d <;> simp [parameter, abs_of_nonneg (mul_nonneg hc hl.le), h, hc]

section Geometry

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]
variable (S : Frame ι E) (g v : E) (J : E → E)

/-- Remove any remaining radial component after projecting into the
admissible plane. This also works when the seed operator is not skew. -/
def transverse : E :=
  let r := S.residual g v
  let p := S.residual g (J r)
  p - along r p

theorem transverse_orthogonal :
    ⟪S.residual g v, transverse S g v J⟫ = 0 := by
  simp only [transverse, inner_sub_right, along_slope, sub_self]

theorem transverse_admissible : S.Admissible g (transverse S g v J) := by
  simp [Admissible, transverse, along, inner_sub_right, real_inner_smul_right,
    S.axis_residual, S.residual_tangent]

/-- For a skew operator the final radial rejection is algebraically redundant. -/
theorem projected_skew (hJ : ∀ x y, ⟪J x, y⟫ = -⟪x, J y⟫) :
    transverse S g v J = S.residual g (J (S.residual g v)) := by
  let r := S.residual g v
  have h : ⟪r, S.residual g (J r)⟫ = 0 := by
    rw [real_inner_comm, S.projected_work (S.residual_admissible g v)]
    have hz := hJ r r
    rw [real_inner_comm (J r) r] at hz
    change ⟪J r, r⟫ = 0
    linarith
  change S.residual g (J r) - along r (S.residual g (J r)) = _
  rw [along, h, zero_div, zero_smul, sub_zero]

def companion : E :=
  (‖S.residual g v‖ / ‖transverse S g v J‖) • transverse S g v J

theorem companion_norm (hne : ‖transverse S g v J‖ ≠ 0) :
    ‖companion S g v J‖ = ‖S.residual g v‖ := by
  rw [companion, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity),
    div_mul_cancel₀ _ hne]

theorem companion_admissible : S.Admissible g (companion S g v J) := by
  have ha := transverse_admissible S g v J
  simp [Admissible, companion, real_inner_smul_right, ha.1, ha.2]

theorem companion_orthogonal : ⟪S.residual g v, companion S g v J⟫ = 0 := by
  rw [companion, real_inner_smul_right, transverse_orthogonal, mul_zero]

/-- Failure to find a nonzero transverse axis leaves the entire proposal intact. -/
def turn (t : ℝ) : E :=
  if ‖transverse S g v J‖ = 0 then v
  else S.vertical v + S.steer g v (companion S g v J)
    ((1 - t^2) / (1 + t^2)) (2*t / (1 + t^2))

theorem turn_zero : turn S g v J 0 = v := by
  unfold turn
  split
  · rfl
  · simp only [steer, zero_pow (by decide : 2 ≠ 0), sub_zero, add_zero, div_one,
      mul_zero, one_smul, zero_smul]
    rw [← add_assoc, add_comm (S.vertical v), S.reconstruct]

theorem primary (t : ℝ) : ⟪g, turn S g v J t⟫ = ⟪g, v⟫ := by
  have ha := companion_admissible S g v J
  unfold turn
  split
  · rfl
  · rw [inner_add_right, S.steer_slope ha.1 ha.2, add_sub_cancel]

theorem gauge (t : ℝ) (i : ι) : ⟪S.axis i, turn S g v J t⟫ = ⟪S.axis i, v⟫ := by
  unfold turn
  split
  · rfl
  · rw [inner_add_right, S.axis_vertical,
      S.steer_horizontal (companion_admissible S g v J).1, add_zero]

theorem energy (t : ℝ) : ‖turn S g v J t‖ = ‖v‖ := by
  have ha := companion_admissible S g v J
  unfold turn
  split
  · rfl
  · rename_i hne
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    rw [norm_add_sq_real, S.vertical_orthogonal (S.steer_horizontal ha.1 _ _ _ _),
      S.steer_energy ha.2 (companion_orthogonal S g v J)
        (companion_norm S g v J hne) (Frame.cayley_coefficients t)]
    ring

end Geometry

section Selection

/-- Gains at two checkpoints relative to the common baseline. -/
structure Gains where
  early : Direction → ℝ
  late : Direction → ℝ
  base_early : early .base = 0
  base_late : late .base = 0

namespace Gains

def floorGain (p : Gains) (d : Direction) : ℝ := min (p.early d) (p.late d)

theorem floor_base (p : Gains) : p.floorGain .base = 0 := by
  simp [floorGain, p.base_early, p.base_late]

/-- Prefer the positive rotation on a positive tie. Otherwise keep the
base proposal whenever neither orientation has two positive gains. -/
def pick (p : Gains) : Direction :=
  if max (p.floorGain .plus) (p.floorGain .minus) ≤ 0 then .base
  else if p.floorGain .minus ≤ p.floorGain .plus then .plus else .minus

theorem optimal (p : Gains) (d : Direction) : p.floorGain d ≤ p.floorGain p.pick := by
  unfold pick
  split
  · rename_i h
    rw [p.floor_base]
    obtain ⟨hp, hm⟩ := max_le_iff.mp h
    cases d <;> simp [p.floor_base, hp, hm]
  · rename_i h
    split
    · rename_i hpm
      rw [max_eq_left hpm] at h
      cases d <;> simp [p.floor_base, hpm, (lt_of_not_ge h).le]
    · rename_i hmp
      have hh := (lt_of_not_ge hmp).le
      rw [max_eq_right hh] at h
      cases d <;> simp [p.floor_base, hh, (lt_of_not_ge h).le]

theorem accepted (p : Gains) (ha : p.pick ≠ .base) :
    0 < p.early p.pick ∧ 0 < p.late p.pick := by
  rw [← lt_min_iff]
  change 0 < p.floorGain p.pick
  by_contra! h
  have hz := max_le ((p.optimal .plus).trans h) ((p.optimal .minus).trans h)
  exact ha (ite_eq_left hz)

variable {p q : Gains} {ε : ℝ}

/-- Deterministic per-direction error. No independence is required. -/
def Accurate (p q : Gains) (ε : ℝ) : Prop :=
  ∀ d, |p.early d - q.early d| ≤ ε ∧ |p.late d - q.late d| ≤ ε

theorem floor_error (h : Accurate p q ε) (d : Direction) :
    |p.floorGain d - q.floorGain d| ≤ ε := by
  obtain ⟨he, hl⟩ := h d
  obtain ⟨hea, heb⟩ := abs_le.mp he
  obtain ⟨hla, hlb⟩ := abs_le.mp hl
  rw [abs_le]
  unfold floorGain
  constructor
  · rw [le_sub_iff_add_le, le_min_iff]
    constructor
    · linarith [min_le_left (q.early d) (q.late d)]
    · linarith [min_le_right (q.early d) (q.late d)]
  · rw [sub_le_comm, le_min_iff]
    constructor
    · linarith [min_le_left (p.early d) (p.late d)]
    · linarith [min_le_right (p.early d) (p.late d)]

theorem margin (h : Accurate p q ε) (hm : ε < p.floorGain p.pick) :
    0 < q.early p.pick ∧ 0 < q.late p.pick := by
  have he := (abs_le.mp (floor_error h p.pick)).2
  rw [← lt_min_iff]
  change 0 < q.floorGain p.pick
  linarith

/-- Compare against every oracle orientation, including abstention. -/
theorem regret (h : Accurate p q ε) (d : Direction) :
    q.floorGain d - q.floorGain p.pick ≤ 2 * ε := by
  linarith [(abs_le.mp (floor_error h d)).1,
    (abs_le.mp (floor_error h p.pick)).2, p.optimal d]

/-- The predicted minimum also controls gains after the late checkpoint
if subsequent variation is small. Only the selected direction needs a
late error bound. -/
theorem persistence (p : Gains) (gain : ℕ → ℝ) (late extra : ℕ)
    (he : |p.late p.pick - gain late| ≤ ε) :
    p.floorGain p.pick - ε - Continuation.drift gain late extra ≤ gain (late + extra) := by
  have hf := Continuation.forecast_error (p.late p.pick) gain late extra
  unfold floorGain
  linarith [le_abs_self (p.late p.pick - gain (late + extra)),
    min_le_right (p.early p.pick) (p.late p.pick)]

theorem positive_tie (p : Gains) (he : p.floorGain .plus = p.floorGain .minus)
    (hp : 0 < p.floorGain .plus) : p.pick = .plus := by
  simp [pick, ← he, not_le.mpr hp]

theorem abstain (p : Gains) (hp : p.floorGain .plus ≤ 0) (hm : p.floorGain .minus ≤ 0) :
    p.pick = .base :=
  ite_eq_left (max_le hp hm)

end Gains

end Selection

section Policy

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]
variable (S : Frame ι E) (g k v : E) (J : E → E) (cap : ℝ) (p : Gains)

/-- A common orientation for the block family and a local reliability mask.
The auxiliary gradient enters the lapse through its norm ratio. -/
def proposal (valid : Bool) : E :=
  if valid then turn S g v J (parameter cap (‖k‖ / ‖g‖) p.pick) else v

theorem kept_base (hp : p.pick = .base) (valid : Bool) :
    proposal S g k v J cap p valid = v := by
  simp [proposal, hp, parameter, turn_zero]

theorem selected_invariants (valid : Bool) :
    let u := proposal S g k v J cap p valid
    ‖u‖ = ‖v‖ ∧ ⟪g, u⟫ = ⟪g, v⟫ ∧ ∀ i, ⟪S.axis i, u⟫ = ⟪S.axis i, v⟫ := by
  cases valid <;> simp [proposal, energy, primary, gauge]

/-- Exact squared length of a turn, using the same shift and swing as
the implementation. Both orientations therefore spend the same energy. -/
theorem turn_distance (t : ℝ) (hne : ‖transverse S g v J‖ ≠ 0) :
    ‖turn S g v J t - v‖^2 = 4 * t^2 / (1 + t^2) * ‖S.residual g v‖^2 := by
  let a := (1 - t^2) / (1 + t^2)
  let b := 2*t / (1 + t^2)
  have h : turn S g v J t - v =
      (a - 1) • S.residual g v + b • companion S g v J := by
    rw [turn, ite_eq_right hne, steer, sub_smul, one_smul]
    change S.vertical v + (S.normal g v + (a • S.residual g v + b • companion S g v J)) -
      v = _
    linear_combination (norm := abel) (S.reconstruct g v)
  rw [h, norm_add_sq_real, real_inner_smul_left, real_inner_smul_right,
    companion_orthogonal, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    mul_pow, mul_pow, sq_abs, sq_abs, companion_norm S g v J hne]
  unfold a b
  have ht : 1 + t^2 ≠ 0 := by positivity
  field_simp
  ring

end Policy

end CosmicLossGeometry.Symmetry.Frame.Stability
end
