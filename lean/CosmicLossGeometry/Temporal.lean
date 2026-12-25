module

public import CosmicLossGeometry.Residual
import Mathlib.Tactic

/-!
# Residual steering from temporal agreement

Each block reprojects the past in its current frame. Local comparisons hold
at visited states. The terminal comparison additionally requires control of
the unsteered continuation value, which can include the optimizer state.
-/

@[expose] public section

noncomputable section

namespace CosmicLossGeometry.Symmetry.Frame.Temporal

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]

/-- History immediately before observing the reference gradient at time t. -/
def history (ρ : ℝ) (k : ℕ → E) : ℕ → E
  | 0 => 0
  | t + 1 => ρ • history ρ k t + (1 - ρ) • k t

theorem history_causal (ρ : ℝ) (k k' : ℕ → E) (t : ℕ)
    (heq : ∀ i < t, k i = k' i) : history ρ k t = history ρ k' t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [history, history, ih (fun i hi => heq i (by omega)), heq t (by omega)]

/-- Positive cosine with zero value on a degenerate pair by division in ℝ. -/
def agreement (p h : E) : ℝ := max 0 (⟪p, h⟫ / (‖p‖ * ‖h‖))

theorem agreement_off (p h : E) (hneg : ⟪p, h⟫ ≤ 0) : agreement p h = 0 :=
  max_eq_left (div_nonpos_of_nonpos_of_nonneg hneg (by positivity))

theorem agreement_zero (p h : E) (hz : ‖p‖ = 0 ∨ ‖h‖ = 0) : agreement p h = 0 := by
  rcases hz with hp | hh
  · simp [agreement, hp]
  · simp [agreement, hh]

theorem agreement_range (p h : E) : agreement p h ∈ Set.Icc (0 : ℝ) 1 := by
  refine ⟨le_max_left _ _, max_le zero_le_one ?_⟩
  rcases (show 0 ≤ ‖p‖ * ‖h‖ by positivity).eq_or_lt with hz | hpos
  · rw [← hz, div_zero]
    exact zero_le_one
  · exact (div_le_one hpos).mpr (real_inner_le_norm p h)

/-- One block at one time. The cap may be set to zero by a numerical mask. -/
structure Step (ι E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  frame : Frame ι E
  g : E
  k : E
  v : E
  past : E
  cap : ℝ
  bounds : cap ∈ Set.Icc (0 : ℝ) 1

namespace Step

variable (d : Step ι E)

def strength : ℝ :=
  d.cap * agreement (d.frame.residual d.g d.k) (d.frame.residual d.g d.past)

def proposal : E := d.frame.guided d.g d.k d.v d.strength

def delta : E := d.proposal - d.v

def reward : ℝ := d.strength * d.frame.gain d.g d.k d.v

def mismatch (z : E) : ℝ := ‖d.frame.residual d.g (z - d.k)‖ * ‖d.delta‖

theorem strength_bounds : d.strength ∈ Set.Icc (0 : ℝ) d.cap := by
  have h := agreement_range (d.frame.residual d.g d.k) (d.frame.residual d.g d.past)
  exact ⟨mul_nonneg d.bounds.1 h.1, mul_le_of_le_one_right d.bounds.1 h.2⟩

theorem primary : ⟪d.g, d.proposal⟫ = ⟪d.g, d.v⟫ :=
  d.frame.guided_primary _ _ _ _

theorem axis (i : ι) : ⟪d.frame.axis i, d.proposal⟫ = ⟪d.frame.axis i, d.v⟫ :=
  d.frame.guided_axis _ _ _ _ _

theorem energy : ‖d.proposal‖ ≤ ‖d.v‖ :=
  d.frame.guided_norm _ _ _ ⟨d.strength_bounds.1, d.strength_bounds.2.trans d.bounds.2⟩

theorem reference : ⟪d.k, d.proposal⟫ ≤ ⟪d.k, d.v⟫ :=
  d.frame.guided_reference _ _ _ d.strength_bounds.1

theorem reference_change : ⟪d.k, d.delta⟫ = -d.reward := by
  rw [delta, proposal, Frame.reference_delta, reward, neg_mul]

theorem transfer (z : E) : ⟪z, d.delta⟫ ≤ d.mismatch z - d.reward := by
  rw [sub_eq_neg_add, reward, ← neg_mul]
  exact d.frame.transfer_bound _ _ _ _ _

end Step

/-- Each index can encode a time, channel and sample path. The strength may
depend on the current reference, even under arbitrary temporal dependence. -/
theorem weighted_transfer {I : Type*} (s : Finset I) (d : I → Step ι E)
    (z : I → E) (w : I → ℝ) (hw : ∀ i ∈ s, 0 ≤ w i) :
    (∑ i ∈ s, w i * ⟪z i, (d i).delta⟫) ≤
      (∑ i ∈ s, w i * (d i).mismatch (z i)) - ∑ i ∈ s, w i * (d i).reward := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i hi => ?_
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left ((d i).transfer _) (hw i hi)

theorem weighted_strict {I : Type*} (s : Finset I) (d : I → Step ι E)
    (z : I → E) (w : I → ℝ) (hw : ∀ i ∈ s, 0 ≤ w i)
    (h : (∑ i ∈ s, w i * (d i).mismatch (z i)) < ∑ i ∈ s, w i * (d i).reward) :
    (∑ i ∈ s, w i * ⟪z i, (d i).proposal⟫) < ∑ i ∈ s, w i * ⟪z i, (d i).v⟫ := by
  have ht := (weighted_transfer s d z w hw).trans_lt (sub_neg.mpr h)
  simp only [Step.delta, inner_sub_right, mul_sub, Finset.sum_sub_distrib] at ht
  exact sub_neg.mp ht

/-- Linear benefit of a full-strength turn on an arbitrary evaluation gradient. -/
def Step.fullBenefit (d : Step ι E) (z : E) : ℝ :=
  ⟪z, d.frame.residual d.g d.v - d.frame.target d.g d.k d.v⟫

/-- At the same states, the advantage over a matched constant coefficient
is an unnormalized covariance. One can use each channel-epoch as a group.
The centering constant m can be the mean full-strength benefit. -/
theorem timing_identity {I : Type*} (s : Finset I) (d : I → Step ι E)
    (z : I → E) (b m : ℝ) (h : ∑ i ∈ s, ((d i).strength - b) = 0) :
    (∑ i ∈ s, ⟪z i, (d i).frame.guided (d i).g (d i).k (d i).v b - (d i).proposal⟫) =
      ∑ i ∈ s, ((d i).strength - b) * ((d i).fullBenefit (z i) - m) := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, h, zero_mul, sub_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Step.proposal, ← sub_sub_sub_cancel_right _ _ (d i).v,
    Frame.guided_delta, Frame.guided_delta, Step.fullBenefit]
  simp only [inner_sub_right, real_inner_smul_right]
  ring

variable {X C : Type*} [Fintype C]

/-- Telescope the loss of hybrid trajectories with t steered steps followed
by an unsteered suffix. Both paths start at the same full state. -/
theorem continuation_identity (n : ℕ) (base : ℕ → X → X) (x y : ℕ → X)
    (value : ℕ → X → ℝ) (loss : X → ℝ) (hinit : x 0 = y 0)
    (hy : ∀ t < n, y (t+1) = base t (y t))
    (hbase : ∀ t < n, ∀ u, value t u = value (t+1) (base t u))
    (hend : value n = loss) :
    loss (x n) - loss (y n) =
      ∑ t ∈ Finset.range n, (value (t+1) (x (t+1)) - value (t+1) (base t (x t))) := by
  have hconstant : ∀ t ≤ n, value t (y t) = value 0 (y 0) := by
    intro t
    induction t with
    | zero => exact fun _ => rfl
    | succ t ih =>
      intro ht
      rw [hy t ht, ← hbase t ht, ih (by omega)]
  have htel := Finset.sum_range_sub (fun t => value t (x t)) n
  rw [← hend, hconstant n le_rfl, ← hinit, ← htel]
  refine Finset.sum_congr rfl fun t ht => ?_
  rw [hbase t (Finset.mem_range.mp ht) (x t)]

/-- The injection can update many disjoint channels together. The remainder
must bound the joint continuation-value error, including cross-channel terms.
The linear coefficients z need not equal the current validation gradients. -/
theorem terminal_bound (n : ℕ) (base : ℕ → X → X) (x y : ℕ → X)
    (value : ℕ → X → ℝ) (loss : X → ℝ) (hinit : x 0 = y 0)
    (hy : ∀ t < n, y (t+1) = base t (y t))
    (hbase : ∀ t < n, ∀ u, value t u = value (t+1) (base t u))
    (hend : value n = loss)
    (d : ℕ → C → Step ι E) (z : ℕ → C → E) (rem : ℕ → ℝ)
    (inject : ℕ → (C → E) → X)
    (hzero : ∀ t < n, inject t 0 = base t (x t))
    (hx : ∀ t < n, inject t (fun c => (d t c).delta) = x (t+1))
    (htaylor : ∀ t < n,
      value (t+1) (inject t (fun c => (d t c).delta)) - value (t+1) (inject t 0) ≤
        rem t + ∑ c, ⟪z t c, (d t c).delta⟫) :
    loss (x n) - loss (y n) ≤
      (∑ t ∈ Finset.range n, (rem t + ∑ c, (d t c).mismatch (z t c))) -
        ∑ t ∈ Finset.range n, ∑ c, (d t c).reward := by
  rw [continuation_identity n base x y value loss hinit hy hbase hend,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun t ht => ?_
  have ht' := Finset.mem_range.mp ht
  rw [← hx t ht', ← hzero t ht', add_sub_assoc, ← Finset.sum_sub_distrib]
  exact (htaylor t ht').trans (add_le_add le_rfl
    (Finset.sum_le_sum fun c _ => (d t c).transfer _))

end CosmicLossGeometry.Symmetry.Frame.Temporal
end
