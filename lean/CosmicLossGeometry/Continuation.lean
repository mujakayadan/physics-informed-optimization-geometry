module

public import CosmicLossGeometry.Temporal
import Mathlib.Tactic

/-!
# Selection by paired continuations

A state includes parameters, optimizer slots, buffers and any randomness.
The two alternatives replay a common sequence of base updates. Only the
short proxy score chooses a branch. Longer held-out scores enter the
analysis alone. No distributional assumptions are used.
-/

@[expose] public section

noncomputable section

namespace CosmicLossGeometry.Symmetry.Frame.Continuation

open scoped RealInnerProductSpace

variable {X : Type*}

/-- Strict acceptance. A tie keeps the baseline. -/
def choose (p : ℝ) (b c : X) : X := if 0 < p then c else b

/-- Gain of the selected branch for an evaluation gain q. -/
def realized (p q : ℝ) : ℝ := choose p 0 q

theorem choose_map {Y : Type*} (f : X → Y) (p : ℝ) (b c : X) :
    f (choose p b c) = choose p (f b) (f c) := by
  unfold choose
  split <;> rfl

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι]

section Geometry

variable (S : Frame ι E) (g k v : E) (p : ℝ)

/-- A common score can gate all disjoint blocks of a candidate. -/
theorem primary (a : ℝ) :
    ⟪g, choose p v (S.guided g k v a)⟫ = ⟪g, v⟫ := by
  unfold choose
  split
  · exact S.guided_primary _ _ _ _
  · rfl

theorem gauge (a : ℝ) (i : ι) :
    ⟪S.axis i, choose p v (S.guided g k v a)⟫ = ⟪S.axis i, v⟫ := by
  unfold choose
  split
  · exact S.guided_axis _ _ _ _ _
  · rfl

theorem energy {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) :
    ‖choose p v (S.guided g k v a)‖ ≤ ‖v‖ := by
  unfold choose
  split
  · exact S.guided_norm _ _ _ ha
  · exact le_rfl

theorem reference {a : ℝ} (ha : 0 ≤ a) :
    ⟪k, choose p v (S.guided g k v a)⟫ ≤ ⟪k, v⟫ := by
  unfold choose
  split
  · exact S.guided_reference _ _ _ ha
  · exact le_rfl

end Geometry

/-- Starting at index t, replay h updates from state u. -/
def rollout (step : ℕ → X → X) (t : ℕ) (u : X) : ℕ → X
  | 0 => u
  | h+1 => step (t+h) (rollout step t u h)

/-- Baseline loss minus candidate loss after common future updates. -/
def score (step : ℕ → X → X) (t : ℕ) (b c : X) (loss : X → ℝ) (h : ℕ) : ℝ :=
  loss (rollout step t b h) - loss (rollout step t c h)

section Scores

variable (step : ℕ → X → X) (t : ℕ) (b c : X) (proxy test : X → ℝ) (h : ℕ)

theorem selected_gain (p : ℝ) :
    score step t b (choose p b c) test h = realized p (score step t b c test h) := by
  unfold realized choose
  split
  · rfl
  · simp [score]

theorem predicted_gain :
    score step t b (choose (score step t b c proxy h) b c) proxy h =
      max 0 (score step t b c proxy h) := by
  rw [selected_gain]
  unfold realized choose
  split
  · rename_i hp
    exact (max_eq_right hp.le).symm
  · rename_i hp
    exact (max_eq_left (le_of_not_gt hp)).symm

/-- A common loss offset in the two short rollouts cancels exactly. -/
theorem proxy_error :
    score step t b c proxy h - score step t b c test h =
      (proxy (rollout step t b h) - test (rollout step t b h)) -
      (proxy (rollout step t c h) - test (rollout step t c h)) := by
  unfold score
  ring

end Scores

/-- Positive predicted margin beyond the error certifies a true improvement. -/
theorem positive_margin {p q ε : ℝ} (he : |p - q| ≤ ε) (hp : ε < p) :
    0 < realized p q := by
  have hp' := (abs_nonneg _).trans_lt (he.trans_lt hp)
  rw [realized, choose, ite_eq_left hp']
  linarith [(abs_le.mp he).2]

theorem negative_margin {p q ε : ℝ} (he : |p - q| ≤ ε) (hp : p < -ε) :
    q < 0 ∧ realized p q = 0 := by
  have hn := (abs_nonneg _).trans he
  have hp' : p ≤ 0 := by linarith
  rw [realized, choose, ite_eq_right (not_lt.mpr hp')]
  exact ⟨by linarith [(abs_le.mp he).1], rfl⟩

/-- Regret against an oracle choosing the better of these same two states. -/
theorem regret (p q : ℝ) :
    max 0 q - realized p q ≤ |p - q| := by
  have hu := le_abs_self (p - q)
  have hl := neg_le_abs (p - q)
  unfold realized choose
  split <;> rw [max_def] <;> split <;> linarith [abs_nonneg (p - q)]

/-- Sum of absolute changes in held-out gain after the lookahead window. -/
def drift (gain : ℕ → ℝ) (h d : ℕ) : ℝ :=
  ∑ i ∈ Finset.range d, |gain (h+i+1) - gain (h+i)|

theorem drift_bound (gain : ℕ → ℝ) (h d : ℕ) :
    |gain (h+d) - gain h| ≤ drift gain h d := by
  induction d with
  | zero => simp [drift]
  | succ d ih =>
    rw [drift, Finset.sum_range_succ, ← drift, ← Nat.add_assoc]
    calc
      _ = |(gain (h+d) - gain h) + (gain (h+d+1) - gain (h+d))| := by
        congr 1
        ring
      _ ≤ _ := (abs_add_le _ _).trans (add_le_add_left ih _)

theorem drift_budget (gain : ℕ → ℝ) (h d : ℕ) (bound : ℕ → ℝ)
    (hb : ∀ i < d, |gain (h+i+1) - gain (h+i)| ≤ bound i) :
    drift gain h d ≤ ∑ i ∈ Finset.range d, bound i :=
  Finset.sum_le_sum fun i hi => hb i (Finset.mem_range.mp hi)

/-- A proxy discrepancy at the forecast horizon and subsequent drift
control the error against the final held-out gain. -/
theorem forecast_error (p : ℝ) (gain : ℕ → ℝ) (h d : ℕ) :
    |p - gain (h+d)| ≤ |p - gain h| + drift gain h d := by
  have hb := drift_bound gain h d
  rw [abs_sub_comm] at hb
  exact (abs_sub_le p (gain h) (gain (h+d))).trans (add_le_add_right hb _)

section Endpoints

variable (step : ℕ → X → X) (loss : X → ℝ) (n : ℕ)

/-- Terminal loss from full state u at time t under ordinary updates. -/
def value (t : ℕ) (u : X) : ℝ := loss (rollout step t u (n - t))

theorem rollout_succ (t : ℕ) (u : X) (h : ℕ) :
    rollout step t u (h+1) = rollout step (t+1) (step t u) h := by
  induction h with
  | zero => rfl
  | succ h ih =>
    change step (t+(h+1)) (rollout step t u (h+1)) =
      step (t+1+h) (rollout step (t+1) (step t u) h)
    rw [ih, show t+(h+1) = t+1+h by omega]

theorem value_step (t : ℕ) (ht : t < n) (u : X) :
    value step loss n t u = value step loss n (t+1) (step t u) := by
  unfold value
  rw [show n-t = n-(t+1)+1 by omega, rollout_succ]

/-- The baseline and proposed states are post-update. The proxy uses only
h further steps. Zero proxy encodes an update without an intervention. -/
def forecast (proxy : ℕ → X → ℝ) (h : ℕ → ℕ) (x c : ℕ → X) (t : ℕ) : ℝ :=
  score step (t+1) (step t (x t)) (c t) (proxy t) (h t)

/-- Exact held-out gains from continuing the two alternatives for j steps. -/
def benefit (x c : ℕ → X) (t j : ℕ) : ℝ :=
  score step (t+1) (step t (x t)) (c t) loss j

/-- The finite-horizon certificate charges errors only on accepted turns. -/
theorem terminal_bound (x y c : ℕ → X) (p ε : ℕ → ℝ)
    (hinit : x 0 = y 0)
    (hy : ∀ t < n, y (t+1) = step t (y t))
    (hx : ∀ t < n, x (t+1) = choose (p t) (step t (x t)) (c t))
    (he : ∀ t < n, |p t - benefit step loss x c t (n-(t+1))| ≤ ε t) :
    (∑ t ∈ Finset.range n, realized (p t) (p t - ε t)) ≤ loss (y n) - loss (x n) := by
  have hend : value step loss n n = loss := by
    funext u
    simp [value, rollout]
  rw [← neg_sub, Temporal.continuation_identity n step x y (value step loss n) loss
    hinit hy (value_step step loss n) hend, ← Finset.sum_neg_distrib]
  refine Finset.sum_le_sum fun t ht => ?_
  have ht' := Finset.mem_range.mp ht
  rw [hx t ht', neg_sub]
  change realized _ _ ≤ score step (t+1) (step t (x t))
    (choose (p t) (step t (x t)) (c t)) loss (n-(t+1))
  rw [selected_gain]
  unfold realized choose
  split
  · exact sub_le_comm.mp (le_trans (le_abs_self _) (he t ht'))
  · exact le_rfl

/-- When forecasts are short paired rollouts, both terms of the error
budget can be expressed using branch scores at the visited states. -/
theorem terminal_certificate (x y c : ℕ → X) (proxy : ℕ → X → ℝ) (h : ℕ → ℕ)
    (hinit : x 0 = y 0)
    (hy : ∀ t < n, y (t+1) = step t (y t))
    (hw : ∀ t < n, h t ≤ n-(t+1))
    (hx : ∀ t < n, x (t+1) = choose (forecast step proxy h x c t) (step t (x t)) (c t)) :
    (∑ t ∈ Finset.range n,
      let p := forecast step proxy h x c t
      let q := benefit step loss x c t
      realized p (p - (|p - q (h t)| + drift q (h t) (n-(t+1)-h t)))) ≤
      loss (y n) - loss (x n) := by
  apply terminal_bound step loss n x y c (forecast step proxy h x c)
    (fun t => |forecast step proxy h x c t - benefit step loss x c t (h t)| +
      drift (benefit step loss x c t) (h t) (n-(t+1)-h t)) hinit hy hx
  intro t ht
  have hb := forecast_error (forecast step proxy h x c t)
    (benefit step loss x c t) (h t) (n-(t+1)-h t)
  rw [Nat.add_sub_of_le (hw t ht)] at hb
  exact hb

end Endpoints

end CosmicLossGeometry.Symmetry.Frame.Continuation
end
