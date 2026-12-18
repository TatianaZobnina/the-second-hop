/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Algebra.BigOperators.Field

/-!
# Softmax derivative lemmas

General derivative identities for normalized exponential weights over a finite
index type.
-/

public section

noncomputable section

namespace AttentionHead

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Normalized exponential weight for an arbitrary finite list of logits. -/
@[expose]
def softmaxWeight (s : ι → ℝ) (k : ι) : ℝ :=
  Real.exp (s k) / ∑ j : ι, Real.exp (s j)

theorem softmaxWeight_pos (s : ι → ℝ) (k : ι) :
    0 < softmaxWeight s k := by
  unfold softmaxWeight
  apply div_pos (Real.exp_pos _)
  apply Finset.sum_pos
  · intro j hj
    exact Real.exp_pos _
  · exact Finset.univ_nonempty

/-- Directional derivative of a softmax weight. Each `s j` may vary along an
arbitrary differentiable scalar path. -/
theorem softmaxWeight_deriv (sPath : ι → ℝ → ℝ) (ds : ι → ℝ)
    (hds : ∀ j, HasDerivAt (sPath j) (ds j) 0) (k : ι) :
    HasDerivAt (fun t : ℝ => softmaxWeight (fun j => sPath j t) k)
      (softmaxWeight (fun j => sPath j 0) k *
        (ds k - ∑ j : ι, softmaxWeight (fun j => sPath j 0) j * ds j)) 0 := by
  let z : ℝ := ∑ j : ι, Real.exp (sPath j 0)
  let z' : ℝ := ∑ j : ι, Real.exp (sPath j 0) * ds j
  have hz : 0 < z := by
    dsimp [z]
    apply Finset.sum_pos
    · intro j hj
      exact Real.exp_pos _
    · exact Finset.univ_nonempty
  have hnum : HasDerivAt (fun t : ℝ => Real.exp (sPath k t))
      (Real.exp (sPath k 0) * ds k) 0 := (hds k).exp
  have hden : HasDerivAt (fun t : ℝ => ∑ j : ι, Real.exp (sPath j t)) z' 0 := by
    simpa [z'] using (HasDerivAt.fun_sum (u := Finset.univ)
      (fun j hj => (hds j).exp))
  have hquot := hnum.div hden (ne_of_gt hz)
  have hmean :
      (∑ j : ι, softmaxWeight (fun j => sPath j 0) j * ds j) = z' / z := by
    calc
      _ = ∑ j : ι, (Real.exp (sPath j 0) * ds j) / z := by
        apply Finset.sum_congr rfl
        intro j hj
        dsimp [softmaxWeight, z]
        field_simp [ne_of_gt hz]
      _ = z' / z := by rw [Finset.sum_div]
  have hcoeff :
      (Real.exp (sPath k 0) * ds k * z - Real.exp (sPath k 0) * z') / z ^ 2 =
        softmaxWeight (fun j => sPath j 0) k *
          (ds k - ∑ j : ι, softmaxWeight (fun j => sPath j 0) j * ds j) := by
    rw [hmean]
    dsimp [softmaxWeight, z, z']
    field_simp [ne_of_gt hz]
  have hsoft : HasDerivAt (fun t : ℝ => softmaxWeight (fun j => sPath j t) k)
      (softmaxWeight (fun j => sPath j 0) k *
        (ds k - ∑ j : ι, softmaxWeight (fun j => sPath j 0) j * ds j)) 0 := by
    change HasDerivAt (fun t : ℝ =>
      Real.exp (sPath k t) / ∑ j : ι, Real.exp (sPath j t)) _ 0
    rw [show (fun t : ℝ => Real.exp (sPath k t) /
        ∑ j : ι, Real.exp (sPath j t)) =
        (fun t : ℝ => Real.exp (sPath k t)) /
          (fun t : ℝ => ∑ j : ι, Real.exp (sPath j t)) by rfl]
    exact hquot.congr_deriv hcoeff
  exact hsoft

theorem softmaxWeight_deriv_eq (sPath : ι → ℝ → ℝ) (ds : ι → ℝ)
    (hds : ∀ j, HasDerivAt (sPath j) (ds j) 0) (k : ι) :
    deriv (fun t : ℝ => softmaxWeight (fun j => sPath j t) k) 0 =
      softmaxWeight (fun j => sPath j 0) k *
        (ds k - ∑ j : ι, softmaxWeight (fun j => sPath j 0) j * ds j) := by
  exact (softmaxWeight_deriv sPath ds hds k).deriv

/-- Pointwise first derivative of softmax along an affine logit path. -/
theorem softmaxWeight_affine_deriv (s g : ι → ℝ) (k : ι) (t : ℝ) :
    deriv (fun u : ℝ => softmaxWeight (fun j => s j + u * g j) k) t =
      softmaxWeight (fun j => s j + t * g j) k *
        (g k - ∑ j : ι, softmaxWeight (fun m => s m + t * g m) j * g j) := by
  let φ : ℝ → ℝ := fun u => softmaxWeight (fun j => s j + u * g j) k
  have hds : ∀ j, HasDerivAt (fun u : ℝ => s j + (t + u) * g j) (g j) 0 := by
    intro j
    have h := (hasDerivAt_id (x := (0 : ℝ))).mul_const (g j)
    have h' := h.const_add (s j + t * g j)
    simpa [add_mul, add_assoc, add_comm, add_left_comm] using h'
  have h := softmaxWeight_deriv (fun j u => s j + (t + u) * g j) g hds k
  have hshift :
      (fun u : ℝ => softmaxWeight (fun j => s j + (t + u) * g j) k) =
        fun u => φ (u + t) := by
    funext u
    apply congrArg (fun z : ι → ℝ => softmaxWeight z k)
    funext j
    ring
  have h' := h.deriv
  rw [hshift, deriv_comp_add_const] at h'
  simpa [φ, add_comm] using h'

/-- Second derivative of a softmax coordinate along a straight logit path.
The subtracted term is the weighted covariance of the logit direction. -/
theorem softmaxWeight_affine_second_deriv (s g : ι → ℝ) (k : ι) :
    deriv (fun t : ℝ =>
      deriv (fun u : ℝ => softmaxWeight (fun j => s j + u * g j) k) t) 0 =
      softmaxWeight s k *
        ((g k - ∑ j : ι, softmaxWeight s j * g j) ^ 2 -
          ∑ j : ι, softmaxWeight s j *
            (g j - ∑ m : ι, softmaxWeight s m * g m) * g j) := by
  have hfirst :
      (fun t : ℝ => deriv
        (fun u : ℝ => softmaxWeight (fun j => s j + u * g j) k) t) =
      fun t => softmaxWeight (fun j => s j + t * g j) k *
        (g k - ∑ j : ι, softmaxWeight (fun m => s m + t * g m) j * g j) := by
    funext t
    exact softmaxWeight_affine_deriv s g k t
  rw [hfirst]
  let μ : ℝ := ∑ j : ι, softmaxWeight s j * g j
  have hα (j : ι) : HasDerivAt
      (fun t : ℝ => softmaxWeight (fun m => s m + t * g m) j)
      (softmaxWeight s j * (g j - μ)) 0 := by
    have hds : ∀ m, HasDerivAt (fun t : ℝ => s m + t * g m) (g m) 0 := by
      intro m
      have h := (hasDerivAt_id (x := (0 : ℝ))).mul_const (g m)
      simpa using h.const_add (s m)
    simpa [μ] using softmaxWeight_deriv
      (fun m t => s m + t * g m) g hds j
  have hμ : HasDerivAt
      (fun t : ℝ => ∑ j : ι, softmaxWeight (fun m => s m + t * g m) j * g j)
      (∑ j : ι, softmaxWeight s j * (g j - μ) * g j) 0 := by
    apply HasDerivAt.fun_sum (u := Finset.univ)
    intro j hj
    simpa [mul_assoc] using (hα j).mul_const (g j)
  have hfactor : HasDerivAt
      (fun t : ℝ => g k - ∑ j : ι,
        softmaxWeight (fun m => s m + t * g m) j * g j)
      (-(∑ j : ι, softmaxWeight s j * (g j - μ) * g j)) 0 := by
    simpa [sub_eq_add_neg, add_comm] using hμ.const_sub (g k)
  have hprod := (hα k).mul hfactor
  have hcoeff :
      (softmaxWeight s k * (g k - μ) * (g k - μ) -
        softmaxWeight s k * (∑ j : ι, softmaxWeight s j * (g j - μ) * g j)) =
      softmaxWeight s k *
        ((g k - μ) ^ 2 - ∑ j : ι,
          softmaxWeight s j * (g j - μ) * g j) := by ring
  convert hprod.deriv using 1; simp [μ]; ring

/-- Mixed second derivative of a softmax coordinate along two affine logit
directions, expressed with the covariance term before centering its second
factor. -/
theorem softmaxWeight_affine_mixed_deriv (s g g' : ι → ℝ) (k : ι) :
    deriv (fun u : ℝ => deriv (fun t : ℝ =>
      softmaxWeight (fun j => s j + t * g j + u * g' j) k) 0) 0 =
      softmaxWeight s k *
        ((g k - ∑ j : ι, softmaxWeight s j * g j) *
          (g' k - ∑ j : ι, softmaxWeight s j * g' j) -
          ∑ j : ι, softmaxWeight s j *
            (g' j - ∑ m : ι, softmaxWeight s m * g' m) * g j) := by
  have hfirst : (fun u : ℝ => deriv (fun t : ℝ =>
      softmaxWeight (fun j => s j + t * g j + u * g' j) k) 0) =
      fun u => softmaxWeight (fun j => s j + u * g' j) k *
        (g k - ∑ j : ι, softmaxWeight (fun m => s m + u * g' m) j * g j) := by
    funext u
    have h := softmaxWeight_affine_deriv (fun j => s j + u * g' j) g k 0
    simpa [add_assoc, add_comm, add_left_comm, mul_comm] using h
  rw [hfirst]
  let μ : ℝ := ∑ j : ι, softmaxWeight s j * g j
  let μ' : ℝ := ∑ j : ι, softmaxWeight s j * g' j
  have hα (j : ι) : HasDerivAt
      (fun u : ℝ => softmaxWeight (fun m => s m + u * g' m) j)
      (softmaxWeight s j * (g' j - μ')) 0 := by
    have hds : ∀ m, HasDerivAt (fun u : ℝ => s m + u * g' m) (g' m) 0 := by
      intro m
      have h := (hasDerivAt_id (x := (0 : ℝ))).mul_const (g' m)
      simpa using h.const_add (s m)
    simpa [μ'] using softmaxWeight_deriv
      (fun m u => s m + u * g' m) g' hds j
  have hmean : HasDerivAt
      (fun u : ℝ => ∑ j : ι, softmaxWeight (fun m => s m + u * g' m) j * g j)
      (∑ j : ι, softmaxWeight s j * (g' j - μ') * g j) 0 := by
    apply HasDerivAt.fun_sum (u := Finset.univ)
    intro j hj
    simpa [mul_assoc] using (hα j).mul_const (g j)
  have hfactor : HasDerivAt
      (fun u : ℝ => g k - ∑ j : ι,
        softmaxWeight (fun m => s m + u * g' m) j * g j)
      (-(∑ j : ι, softmaxWeight s j * (g' j - μ') * g j)) 0 := by
    simpa [sub_eq_add_neg, add_comm] using hmean.const_sub (g k)
  have hprod := (hα k).mul hfactor
  convert hprod.deriv using 1; simp [μ', mul_comm, mul_left_comm]; ring


end AttentionHead

end
