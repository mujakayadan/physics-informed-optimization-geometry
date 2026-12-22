module

public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Prod
public import Mathlib.Analysis.Calculus.FDeriv.Linear
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Data.Matrix.Basic
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic

/-!
# Symplectic & Conformal Leapfrog Phase-Space Volume (`Symplectic.lean`)

Formalizes exact phase-space area (Liouville volume) preservation for 2D
Störmer–Verlet / Leapfrog integrators and exact curvature-independent volume
contraction for Conformal Symplectic Leapfrog integrators:

1. **Elementary Phase-Space Maps & Fréchet Derivatives**:
   - `kick τ g (q, p) = (q, p - τ * g q)` has Jacobian `!![1, 0; -τ * g' q, 1]`
     with `det = 1` and preserves the canonical symplectic 2-form `Ω`.
   - `drift h (q, p) = (q + h * p, p)` has Jacobian `!![1, h; 0, 1]`
     with `det = 1` and preserves `Ω`.
   - `damp c (q, p) = (q, c * p)` has Jacobian `!![1, 0; 0, c]`
     with `det = c` and scales `Ω` conformally by `c`.
2. **Störmer–Verlet / Leapfrog (KDK & DKD)**:
   - Differentiating the composite map `leapfrogKDK h g` (and `leapfrogDKD h g`)
     via `HasFDerivAt.comp` proves that the exact Fréchet derivative Jacobian
     has determinant identically `1` and satisfies `Jᵀ Ω J = Ω`, for ANY smooth
     potential gradient `g` with arbitrary curvature `g'`.
3. **Conformal Symplectic Leapfrog**:
   - Symmetric Strang-split (`damp (exp(-γh/2)) ∘ KDK ∘ damp (exp(-γh/2))`)
     conformal leapfrog has exact Fréchet Jacobian determinant identically
     `exp (-γ * h)` and conformal symplectic identity `Jᵀ Ω J = exp(-γ h) • Ω`,
     strictly bounded in `(0, 1)` for `γ > 0, h > 0`, completely independent of
     potential curvature `g'`.
-/

@[expose] public section

namespace CosmicLossGeometry.Symplectic

open Matrix

/-- Canonical 2×2 symplectic structure matrix `Ω = !![0, 1; -1, 0]`. -/
def Omega : Matrix (Fin 2) (Fin 2) ℝ :=
  !![0, 1; -1, 0]

/-- Convert a 2×2 real matrix `M` into a continuous linear map on `ℝ × ℝ`. -/
def matToCLM (M : Matrix (Fin 2) (Fin 2) ℝ) : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ) :=
  (ContinuousLinearMap.fst ℝ ℝ ℝ).smulRight (M 0 0, M 1 0) +
    (ContinuousLinearMap.snd ℝ ℝ ℝ).smulRight (M 0 1, M 1 1)

@[simp]
lemma matToCLM_apply (M : Matrix (Fin 2) (Fin 2) ℝ) (z : ℝ × ℝ) :
    matToCLM M z = (M 0 0 * z.1 + M 0 1 * z.2, M 1 0 * z.1 + M 1 1 * z.2) := by
  simp only [matToCLM, add_apply, ContinuousLinearMap.smulRight_apply,
    ContinuousLinearMap.coe_fst', ContinuousLinearMap.coe_snd', Prod.smul_mk, smul_eq_mul,
    Prod.mk_add_mk]
  ext <;> dsimp <;> ring

lemma matToCLM_comp (A B : Matrix (Fin 2) (Fin 2) ℝ) :
    (matToCLM A).comp (matToCLM B) = matToCLM (A * B) := by
  apply ContinuousLinearMap.ext
  intro z
  ext
  · simp [matToCLM_apply, Matrix.mul_apply, Fin.sum_univ_two]
    ring
  · simp [matToCLM_apply, Matrix.mul_apply, Fin.sum_univ_two]
    ring

/-! ### Elementary Phase-Space Maps -/

/-- Kick map: `(q, p) ↦ (q, p - τ * g q)`. -/
def kick (τ : ℝ) (g : ℝ → ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  (z.1, z.2 - τ * g z.1)

/-- Drift map: `(q, p) ↦ (q + h * p, p)`. -/
def drift (h : ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  (z.1 + h * z.2, z.2)

/-- Momentum damping map: `(q, p) ↦ (q, c * p)`. -/
def damp (c : ℝ) (z : ℝ × ℝ) : ℝ × ℝ :=
  (z.1, c * z.2)

/-- Jacobian matrix of `kick τ g` at slope `g' = dg/dq`. -/
def kickJac (τ g' : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1, 0; -(τ * g'), 1]

/-- Jacobian matrix of `drift h`. -/
def driftJac (h : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1, h; 0, 1]

/-- Jacobian matrix of `damp c`. -/
def dampJac (c : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1, 0; 0, c]

@[simp]
lemma kickJac_det (τ g' : ℝ) : (kickJac τ g').det = 1 := by
  simp [kickJac, Matrix.det_fin_two]

@[simp]
lemma driftJac_det (h : ℝ) : (driftJac h).det = 1 := by
  simp [driftJac, Matrix.det_fin_two]

@[simp]
lemma dampJac_det (c : ℝ) : (dampJac c).det = c := by
  simp [dampJac, Matrix.det_fin_two]

lemma kickJac_symplectic (τ g' : ℝ) :
    (kickJac τ g')ᵀ * Omega * kickJac τ g' = Omega := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [kickJac, Omega, Matrix.mul_apply, Fin.sum_univ_two]

lemma driftJac_symplectic (h : ℝ) :
    (driftJac h)ᵀ * Omega * driftJac h = Omega := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [driftJac, Omega, Matrix.mul_apply, Fin.sum_univ_two]

lemma dampJac_conformal (c : ℝ) :
    (dampJac c)ᵀ * Omega * dampJac c = c • Omega := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [dampJac, Omega, Matrix.mul_apply, Fin.sum_univ_two]

lemma symplectic_mul {A B : Matrix (Fin 2) (Fin 2) ℝ}
    (hA : Aᵀ * Omega * A = Omega) (hB : Bᵀ * Omega * B = Omega) :
    (A * B)ᵀ * Omega * (A * B) = Omega := by
  calc
    (A * B)ᵀ * Omega * (A * B) = Bᵀ * (Aᵀ * Omega * A) * B := by
      rw [Matrix.transpose_mul]; simp [Matrix.mul_assoc]
    _ = Bᵀ * Omega * B := by rw [hA]
    _ = Omega := hB

/-! ### Exact Fréchet Derivatives of Elementary Maps -/

theorem hasFDerivAt_kick {τ : ℝ} {g : ℝ → ℝ} {g' : ℝ} {z : ℝ × ℝ}
    (hg : HasDerivAt g g' z.1) :
    HasFDerivAt (kick τ g) (matToCLM (kickJac τ g')) z := by
  have h1 : HasFDerivAt (fun w : ℝ × ℝ => w.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) z :=
    hasFDerivAt_fst
  have h2 : HasFDerivAt (fun w : ℝ × ℝ => w.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) z :=
    hasFDerivAt_snd
  have hg_comp : HasFDerivAt (fun w : ℝ × ℝ => g w.1)
      ((ContinuousLinearMap.smulRight (1 : ℝ →L[ℝ] ℝ) g').comp
        (ContinuousLinearMap.fst ℝ ℝ ℝ)) z :=
    hg.hasFDerivAt.comp z h1
  have hsecond : HasFDerivAt (fun w : ℝ × ℝ => w.2 - τ * g w.1)
      (ContinuousLinearMap.snd ℝ ℝ ℝ -
        τ • ((ContinuousLinearMap.smulRight (1 : ℝ →L[ℝ] ℝ) g').comp
          (ContinuousLinearMap.fst ℝ ℝ ℝ))) z :=
    h2.sub (hg_comp.const_mul τ)
  have hprod : HasFDerivAt (kick τ g)
      ((ContinuousLinearMap.fst ℝ ℝ ℝ).prod
        (ContinuousLinearMap.snd ℝ ℝ ℝ -
          τ • ((ContinuousLinearMap.smulRight (1 : ℝ →L[ℝ] ℝ) g').comp
            (ContinuousLinearMap.fst ℝ ℝ ℝ)))) z :=
    h1.prodMk hsecond
  have hlin :
      (ContinuousLinearMap.fst ℝ ℝ ℝ).prod
        (ContinuousLinearMap.snd ℝ ℝ ℝ -
          τ • ((ContinuousLinearMap.smulRight (1 : ℝ →L[ℝ] ℝ) g').comp
            (ContinuousLinearMap.fst ℝ ℝ ℝ))) =
        matToCLM (kickJac τ g') := by
    apply ContinuousLinearMap.ext
    intro w
    ext
    · simp [matToCLM_apply, kickJac]
    · simp [matToCLM_apply, kickJac]
      ring
  rwa [hlin] at hprod

theorem hasFDerivAt_drift (h : ℝ) (z : ℝ × ℝ) :
    HasFDerivAt (drift h) (matToCLM (driftJac h)) z := by
  have h1 : HasFDerivAt (fun w : ℝ × ℝ => w.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) z :=
    hasFDerivAt_fst
  have h2 : HasFDerivAt (fun w : ℝ × ℝ => w.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) z :=
    hasFDerivAt_snd
  have hprod : HasFDerivAt (drift h)
      ((ContinuousLinearMap.fst ℝ ℝ ℝ + h • ContinuousLinearMap.snd ℝ ℝ ℝ).prod
        (ContinuousLinearMap.snd ℝ ℝ ℝ)) z :=
    (h1.add (h2.const_mul h)).prodMk h2
  have hlin :
      (ContinuousLinearMap.fst ℝ ℝ ℝ + h • ContinuousLinearMap.snd ℝ ℝ ℝ).prod
        (ContinuousLinearMap.snd ℝ ℝ ℝ) =
        matToCLM (driftJac h) := by
    apply ContinuousLinearMap.ext
    intro w
    ext
    · simp [matToCLM_apply, driftJac]
    · simp [matToCLM_apply, driftJac]
  rwa [hlin] at hprod

theorem hasFDerivAt_damp (c : ℝ) (z : ℝ × ℝ) :
    HasFDerivAt (damp c) (matToCLM (dampJac c)) z := by
  have h1 : HasFDerivAt (fun w : ℝ × ℝ => w.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) z :=
    hasFDerivAt_fst
  have h2 : HasFDerivAt (fun w : ℝ × ℝ => w.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) z :=
    hasFDerivAt_snd
  have hprod : HasFDerivAt (damp c)
      ((ContinuousLinearMap.fst ℝ ℝ ℝ).prod (c • ContinuousLinearMap.snd ℝ ℝ ℝ)) z :=
    h1.prodMk (h2.const_mul c)
  have hlin :
      (ContinuousLinearMap.fst ℝ ℝ ℝ).prod (c • ContinuousLinearMap.snd ℝ ℝ ℝ) =
        matToCLM (dampJac c) := by
    apply ContinuousLinearMap.ext
    intro w
    ext
    · simp [matToCLM_apply, dampJac]
    · simp [matToCLM_apply, dampJac]
  rwa [hlin] at hprod

/-! ### Störmer–Verlet / Leapfrog Integrators -/

/-- Kick-Drift-Kick (KDK) Störmer–Verlet / Leapfrog integrator step. -/
noncomputable def leapfrogKDK (h : ℝ) (g : ℝ → ℝ) : ℝ × ℝ → ℝ × ℝ :=
  kick (h / 2) g ∘ drift h ∘ kick (h / 2) g

/-- Drift-Kick-Drift (DKD) Störmer–Verlet / Leapfrog integrator step. -/
noncomputable def leapfrogDKD (h : ℝ) (g : ℝ → ℝ) : ℝ × ℝ → ℝ × ℝ :=
  drift (h / 2) ∘ kick h g ∘ drift (h / 2)

/-- Exact Jacobian matrix of KDK Leapfrog given potential curvatures `g'₀` at `q₀`
and `g'₁` at `q₁ = q₀ + h (p₀ - (h/2) g(q₀))`. -/
noncomputable def leapfrogKDKJac (h g'₀ g'₁ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  kickJac (h / 2) g'₁ * driftJac h * kickJac (h / 2) g'₀

/-- Exact Jacobian matrix of DKD Leapfrog given potential curvature `g'_mid` at `q + (h/2) p`. -/
noncomputable def leapfrogDKDJac (h g'_mid : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  driftJac (h / 2) * kickJac h g'_mid * driftJac (h / 2)

/-- **Theorem 2.1a (KDK Leapfrog Exact Derivative & Area Preservation)**:
For any smooth potential gradient `g` (with arbitrary derivatives `g'₀` at `z.1` and
`g'₁` at the drifted position), the KDK Leapfrog step has exact Fréchet derivative
`matToCLM (leapfrogKDKJac h g'₀ g'₁)` whose determinant is identically `1` and
which preserves the canonical symplectic form `Ω`. -/
theorem leapfrogKDK_hasFDerivAt {h : ℝ} {g : ℝ → ℝ} {g'₀ g'₁ : ℝ} {z : ℝ × ℝ}
    (hg₀ : HasDerivAt g g'₀ z.1)
    (hg₁ : HasDerivAt g g'₁ ((drift h (kick (h / 2) g z)).1)) :
    HasFDerivAt (leapfrogKDK h g) (matToCLM (leapfrogKDKJac h g'₀ g'₁)) z := by
  have hk₁ := hasFDerivAt_kick (τ := h / 2) hg₀
  have hd := hasFDerivAt_drift h (kick (h / 2) g z)
  have hk₂ := hasFDerivAt_kick (τ := h / 2) hg₁
  have hcomp := hk₂.comp z (hd.comp z hk₁)
  simpa only [leapfrogKDK, leapfrogKDKJac, matToCLM_comp, Matrix.mul_assoc] using hcomp

theorem leapfrogKDKJac_det (h g'₀ g'₁ : ℝ) :
    (leapfrogKDKJac h g'₀ g'₁).det = 1 := by
  simp [leapfrogKDKJac, Matrix.det_mul]

theorem leapfrogKDKJac_symplectic (h g'₀ g'₁ : ℝ) :
    (leapfrogKDKJac h g'₀ g'₁)ᵀ * Omega * leapfrogKDKJac h g'₀ g'₁ = Omega := by
  unfold leapfrogKDKJac
  exact symplectic_mul
    (symplectic_mul (kickJac_symplectic (h / 2) g'₁) (driftJac_symplectic h))
    (kickJac_symplectic (h / 2) g'₀)

/-- **Theorem 2.1b (DKD Leapfrog Exact Derivative & Area Preservation)**:
For any smooth potential gradient `g` with derivative `g'_mid` at `q + (h/2) p`,
the DKD Leapfrog step has exact Fréchet derivative `matToCLM (leapfrogDKDJac h g'_mid)`
whose determinant is identically `1` and which preserves `Ω`. -/
theorem leapfrogDKD_hasFDerivAt {h : ℝ} {g : ℝ → ℝ} {g'_mid : ℝ} {z : ℝ × ℝ}
    (hg : HasDerivAt g g'_mid ((drift (h / 2) z).1)) :
    HasFDerivAt (leapfrogDKD h g) (matToCLM (leapfrogDKDJac h g'_mid)) z := by
  have hd₁ := hasFDerivAt_drift (h / 2) z
  have hk := hasFDerivAt_kick (τ := h) hg
  have hd₂ := hasFDerivAt_drift (h / 2) (kick h g (drift (h / 2) z))
  have hcomp := hd₂.comp z (hk.comp z hd₁)
  simpa only [leapfrogDKD, leapfrogDKDJac, matToCLM_comp, Matrix.mul_assoc] using hcomp

theorem leapfrogDKDJac_det (h g'_mid : ℝ) :
    (leapfrogDKDJac h g'_mid).det = 1 := by
  simp [leapfrogDKDJac, Matrix.det_mul]

theorem leapfrogDKDJac_symplectic (h g'_mid : ℝ) :
    (leapfrogDKDJac h g'_mid)ᵀ * Omega * leapfrogDKDJac h g'_mid = Omega := by
  unfold leapfrogDKDJac
  exact symplectic_mul
    (symplectic_mul (driftJac_symplectic (h / 2)) (kickJac_symplectic h g'_mid))
    (driftJac_symplectic (h / 2))

/-! ### Conformal Symplectic Leapfrog Integrator -/

/-- Symmetric Strang-split Conformal Symplectic Leapfrog with exponential
damping factor `exp (-γ h)`:
`Φ_{h,γ} = damp(e^{-γh/2}) ∘ leapfrogKDK(h, g) ∘ damp(e^{-γh/2})`. -/
noncomputable def conformalLeapfrog (h γ : ℝ) (g : ℝ → ℝ) : ℝ × ℝ → ℝ × ℝ :=
  damp (Real.exp (-(γ * h) / 2)) ∘ leapfrogKDK h g ∘ damp (Real.exp (-(γ * h) / 2))

/-- Exact Jacobian matrix of the symmetric Conformal Symplectic Leapfrog step. -/
noncomputable def conformalLeapfrogJac (h γ g'₀ g'₁ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  dampJac (Real.exp (-(γ * h) / 2)) *
    leapfrogKDKJac h g'₀ g'₁ *
    dampJac (Real.exp (-(γ * h) / 2))

/-- **Theorem 2.2a (Conformal Symplectic Leapfrog Exact Derivative)**:
Differentiates `conformalLeapfrog h γ g` for arbitrary smooth potential gradient `g`. -/
theorem conformalLeapfrog_hasFDerivAt {h γ : ℝ} {g : ℝ → ℝ} {g'₀ g'₁ : ℝ} {z : ℝ × ℝ}
    (hg₀ : HasDerivAt g g'₀ ((damp (Real.exp (-(γ * h) / 2)) z).1))
    (hg₁ : HasDerivAt g g'₁
      ((drift h (kick (h / 2) g (damp (Real.exp (-(γ * h) / 2)) z))).1)) :
    HasFDerivAt (conformalLeapfrog h γ g)
      (matToCLM (conformalLeapfrogJac h γ g'₀ g'₁)) z := by
  have hd₁ := hasFDerivAt_damp (Real.exp (-(γ * h) / 2)) z
  have hkdk := leapfrogKDK_hasFDerivAt hg₀ hg₁
  have hd₂ := hasFDerivAt_damp (Real.exp (-(γ * h) / 2))
    (leapfrogKDK h g (damp (Real.exp (-(γ * h) / 2)) z))
  have hcomp := hd₂.comp z (hkdk.comp z hd₁)
  simpa only [conformalLeapfrog, conformalLeapfrogJac, matToCLM_comp, Matrix.mul_assoc]
    using hcomp

/-- **Theorem 2.2b (Exact Curvature-Independent Volume Contraction)**:
The Jacobian determinant of Conformal Symplectic Leapfrog is identically
`exp (-γ * h)`, completely independent of potential curvatures `g'₀, g'₁`. -/
theorem conformalLeapfrogJac_det (h γ g'₀ g'₁ : ℝ) :
    (conformalLeapfrogJac h γ g'₀ g'₁).det = Real.exp (-(γ * h)) := by
  unfold conformalLeapfrogJac
  rw [Matrix.det_mul, Matrix.det_mul, dampJac_det, leapfrogKDKJac_det, mul_one, ← Real.exp_add]
  congr 1
  ring

/-- **Theorem 2.2c (Conformal Symplectic Identity)**:
The Jacobian `M` of Conformal Symplectic Leapfrog scales the symplectic 2-form
uniformly by `exp (-γ * h)`: `Mᵀ Ω M = exp (-γ * h) • Ω`. -/
theorem conformalLeapfrogJac_conformal (h γ g'₀ g'₁ : ℝ) :
    (conformalLeapfrogJac h γ g'₀ g'₁)ᵀ * Omega * conformalLeapfrogJac h γ g'₀ g'₁ =
      Real.exp (-(γ * h)) • Omega := by
  unfold conformalLeapfrogJac
  set c := Real.exp (-(γ * h) / 2)
  set K := leapfrogKDKJac h g'₀ g'₁
  have hK : Kᵀ * Omega * K = Omega := leapfrogKDKJac_symplectic h g'₀ g'₁
  have hD : (dampJac c)ᵀ * Omega * dampJac c = c • Omega := dampJac_conformal c
  calc
    (dampJac c * K * dampJac c)ᵀ * Omega * (dampJac c * K * dampJac c)
        = (dampJac c)ᵀ * (Kᵀ * ((dampJac c)ᵀ * Omega * dampJac c) * K) * dampJac c := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = (dampJac c)ᵀ * (Kᵀ * (c • Omega) * K) * dampJac c := by rw [hD]
    _ = c • ((dampJac c)ᵀ * (Kᵀ * Omega * K) * dampJac c) := by simp
    _ = c • ((dampJac c)ᵀ * Omega * dampJac c) := by rw [hK]
    _ = c • (c • Omega) := by rw [hD]
    _ = (c * c) • Omega := by rw [smul_smul]
    _ = Real.exp (-(γ * h)) • Omega := by
          congr 1
          rw [← Real.exp_add]
          congr 1
          ring

/-- **Theorem 2.2d (Strict Bounded Contraction)**:
For any positive damping `γ > 0` and positive step size `h > 0`, the phase-space
volume contraction factor satisfies `0 < det(J) < 1`, independent of potential curvature. -/
theorem conformalLeapfrogJac_det_bounds {h γ : ℝ} (hh : 0 < h) (hγ : 0 < γ) (g'₀ g'₁ : ℝ) :
    0 < (conformalLeapfrogJac h γ g'₀ g'₁).det ∧
      (conformalLeapfrogJac h γ g'₀ g'₁).det < 1 := by
  rw [conformalLeapfrogJac_det]
  refine ⟨Real.exp_pos _, ?_⟩
  rw [Real.exp_lt_one_iff]
  nlinarith

end CosmicLossGeometry.Symplectic
