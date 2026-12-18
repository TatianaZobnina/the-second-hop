/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.Query
public import Math.AttentionHead.Core
public import Math.AttentionHead.Softmax
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Algebra.BigOperators.Field

/-!
# Key derivatives and bounds

Key-state derivatives, diagonal and cross-key second derivatives, mixed
query/key derivatives, and associated norm estimates.
-/

public section

noncomputable section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The softmax weight derivative induced by changing one key state. -/
theorem weight_key_hasDerivAt (B : BilinearLogit (E := E)) (q : E)
    (x : ι → E) [DecidableEq ι] (k j : ι) (w : E) :
    HasDerivAt (fun t : ℝ =>
      weight B q (Function.update x k (x k + t • w)) j)
      (weight B q x j *
        ((if j = k then (B q) w else 0) - weight B q x k * (B q) w)) 0 := by
  have hds : ∀ m, HasDerivAt
      (fun t : ℝ => (B q) (Function.update x k (x k + t • w) m))
      (if m = k then (B q) w else 0) 0 := by
    intro m
    by_cases hm : m = k
    · subst m
      simpa [Function.update_self] using logit_key_hasDerivAt B q x k w
    · have hconst : ∀ t : ℝ, Function.update x k (x k + t • w) m = x m :=
        fun t => Function.update_of_ne (v := x k + t • w) (f := x) hm
      have hfun : (fun t : ℝ =>
          (B q) (Function.update x k (x k + t • w) m)) =
          fun _ : ℝ => (B q) (x m) := by
        funext t
        simp [hconst t]
      rw [hfun]
      simpa [hm] using (hasDerivAt_const (c := (B q) (x m)) (x := (0 : ℝ)) :
        HasDerivAt (fun _ : ℝ => (B q) (x m)) 0 0)
  have hx0 : Function.update x k (x k + 0 • w) = x := by
    funext m
    by_cases hm : m = k
    · subst m
      simp
    · exact Function.update_of_ne (v := x k + 0 • w) (f := x) hm
  have h := softmaxWeight_deriv
    (fun m t => (B q) (Function.update x k (x k + t • w) m))
    (fun m => if m = k then (B q) w else 0) hds j
  simpa [weight, partition, softmaxWeight, hx0] using h

theorem weight_key_deriv (B : BilinearLogit (E := E)) (q : E)
    (x : ι → E) [DecidableEq ι] (k j : ι) (w : E) :
    deriv (fun t : ℝ =>
      weight B q (Function.update x k (x k + t • w)) j) 0 =
        weight B q x j *
          ((if j = k then (B q) w else 0) - weight B q x k * (B q) w) := by
  exact (weight_key_hasDerivAt B q x k j w).deriv

/-- Product-rule form of the key-state derivative of the head output. The
first summand differentiates the softmax weights; the second differentiates
the value at the perturbed position. -/
theorem output_key_deriv_expanded (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w : E) :
    deriv (fun t : ℝ => output B V q
      (Function.update x k (x k + t • w))) 0 =
      ∑ j : ι,
        ((if j = k then weight B q x j • V w else 0) +
          (weight B q x j *
            ((if j = k then (B q) w else 0) - weight B q x k * (B q) w)) •
            V (x j)) := by
  have hx0 : Function.update x k (x k + 0 • w) = x := by
    funext j
    by_cases hj : j = k
    · subst j
      simp
    · exact Function.update_of_ne (v := x k + 0 • w) (f := x) hj
  have hds : ∀ m, HasDerivAt
      (fun t : ℝ => (B q) (Function.update x k (x k + t • w) m))
      (if m = k then (B q) w else 0) 0 := by
    intro m
    by_cases hm : m = k
    · subst m
      simpa [Function.update_self] using logit_key_hasDerivAt B q x k w
    · have hconst : ∀ t : ℝ, Function.update x k (x k + t • w) m = x m :=
        fun t => Function.update_of_ne (v := x k + t • w) (f := x) hm
      have hfun : (fun t : ℝ =>
          (B q) (Function.update x k (x k + t • w) m)) =
          fun _ : ℝ => (B q) (x m) := by
        funext t
        simp [hconst t]
      rw [hfun]
      simpa [hm] using (hasDerivAt_const (c := (B q) (x m)) (x := (0 : ℝ)) :
        HasDerivAt (fun _ : ℝ => (B q) (x m)) 0 0)
  have hweight : ∀ j, HasDerivAt
      (fun t : ℝ => weight B q (Function.update x k (x k + t • w)) j)
      (weight B q x j *
        ((if j = k then (B q) w else 0) - weight B q x k * (B q) w)) 0 := by
    intro j
    have h := softmaxWeight_deriv
      (fun m t => (B q) (Function.update x k (x k + t • w) m))
      (fun m => if m = k then (B q) w else 0) hds j
    simpa [weight, partition, softmaxWeight, hx0] using h
  have hvalue : ∀ j, HasDerivAt
      (fun t : ℝ => V ((Function.update x k (x k + t • w)) j))
      (if j = k then V w else 0) 0 := by
    intro j
    by_cases hj : j = k
    · subst j
      have hid : HasDerivAt (fun t : ℝ => t • w) w 0 := by
        simpa using (hasDerivAt_id (x := (0 : ℝ))).smul_const w
      have hpath : HasDerivAt (fun t : ℝ => x k + t • w) w 0 := by
        simpa using hid.const_add (x k)
      have hconst : HasDerivAt (fun _ : ℝ => V) 0 0 :=
        hasDerivAt_const (c := V) (x := (0 : ℝ))
      simpa [Function.update_self] using hconst.clm_apply hpath
    · have hfun : (fun t : ℝ =>
          V ((Function.update x k (x k + t • w)) j)) =
          fun _ : ℝ => V (x j) := by
        funext t
        simp [Function.update_of_ne (v := x k + t • w) (f := x) hj]
      rw [hfun]
      simpa [hj] using (hasDerivAt_const (c := V (x j)) (x := (0 : ℝ)) :
        HasDerivAt (fun _ : ℝ => V (x j)) 0 0)
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ j : ι,
        weight B q (Function.update x k (x k + t • w)) j •
          V ((Function.update x k (x k + t • w)) j))
      (∑ j : ι,
        ((if j = k then weight B q x j • V w else 0) +
          (weight B q x j *
            ((if j = k then (B q) w else 0) - weight B q x k * (B q) w)) •
            V (x j))) 0 := by
    simpa using (HasDerivAt.fun_sum (u := Finset.univ)
      (fun j hj => (hweight j).smul (hvalue j)))
  have hout : HasDerivAt
      (fun t : ℝ => output B V q (Function.update x k (x k + t • w)))
      (∑ j : ι,
        ((if j = k then weight B q x j • V w else 0) +
          (weight B q x j *
            ((if j = k then (B q) w else 0) - weight B q x k * (B q) w)) •
            V (x j))) 0 := by
    simpa [output] using hsum
  exact hout.deriv

/-- Directional derivative of the head output with respect to one key-state,
in the compact form (D2). -/
theorem output_key_deriv (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w : E) :
    deriv (fun t : ℝ => output B V q
      (Function.update x k (x k + t • w))) 0 =
      weight B q x k •
        (V w + ((B q) w) • (V (x k) - output B V q x)) := by
  let α : ι → ℝ := fun j => weight B q x j
  let d : ι → ℝ := fun j => if j = k then (B q) w else 0
  have hmean : ∑ j : ι, α j * d j = α k * (B q) w := by
    simp [α, d]
  have hdirect :
      (∑ j : ι, if j = k then α j • V w else 0) = α k • V w := by
    simp [α]
  have hcov := centered_weighted_sum_eq_covariance α d (fun j => V (x j))
  rw [output_key_deriv_expanded, Finset.sum_add_distrib]
  rw [show (∑ j : ι, (α j * (d j - α k * (B q) w)) • V (x j)) =
      ∑ j : ι, (α j * (d j - ∑ m : ι, α m * d m)) • V (x j) by
        rw [hmean]]
  rw [hdirect, hcov]
  simp [d, α, output, mul_smul, smul_sub, smul_add]

/-- Has-derivative form of the one-key output derivative (D2). -/
theorem output_key_hasDerivAt (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w : E) :
    HasDerivAt (fun t : ℝ => output B V q
      (Function.update x k (x k + t • w)))
      (weight B q x k •
        (V w + (B q) w • (V (x k) - output B V q x))) 0 := by
  have hweight (j : ι) : HasDerivAt
      (fun t : ℝ => weight B q (Function.update x k (x k + t • w)) j)
      (weight B q x j *
        ((if j = k then (B q) w else 0) - weight B q x k * (B q) w)) 0 :=
    weight_key_hasDerivAt B q x k j w
  have hvalue (j : ι) : HasDerivAt
      (fun t : ℝ => V ((Function.update x k (x k + t • w)) j))
      (if j = k then V w else 0) 0 := by
    by_cases hj : j = k
    · subst j
      have hid : HasDerivAt (fun t : ℝ => t • V w) (V w) 0 := by
        simpa using (hasDerivAt_id (x := (0 : ℝ))).smul_const (V w)
      have h := hid.const_add (V (x k))
      have hfun : (fun t : ℝ => V (Function.update x k (x k + t • w) k)) =
          fun t => V (x k) + t • V w := by
        funext t
        simp [Function.update_self, map_add, map_smul]
      rw [hfun]
      simpa using h
    · have hconst : ∀ t : ℝ, (Function.update x k (x k + t • w)) j = x j :=
        fun t => Function.update_of_ne (v := x k + t • w) (f := x) hj
      have hfun : (fun t : ℝ => V ((Function.update x k (x k + t • w)) j)) =
          fun _ : ℝ => V (x j) := by
        funext t
        rw [hconst t]
      rw [hfun]
      simpa [hj] using (hasDerivAt_const (c := V (x j)) (x := (0 : ℝ)) :
        HasDerivAt (fun _ : ℝ => V (x j)) 0 0)
  have hx0 : Function.update x k (x k + 0 • w) = x := by
    funext j
    by_cases hj : j = k
    · subst j
      simp
    · exact Function.update_of_ne (v := x k + 0 • w) (f := x) hj
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ j : ι,
        weight B q (Function.update x k (x k + t • w)) j •
          V ((Function.update x k (x k + t • w)) j))
      (∑ j : ι,
        ((weight B q x j *
          ((if j = k then (B q) w else 0) - weight B q x k * (B q) w)) •
            V (x j) + weight B q x j • (if j = k then V w else 0))) 0 := by
    apply HasDerivAt.fun_sum (u := Finset.univ)
    intro j hj
    convert (hweight j).smul (hvalue j) using 1; simp [add_comm]
  have hderiv :
      (∑ j : ι,
        ((weight B q x j *
          ((if j = k then (B q) w else 0) - weight B q x k * (B q) w)) •
            V (x j) + weight B q x j • (if j = k then V w else 0))) =
        weight B q x k •
          (V w + (B q) w • (V (x k) - output B V q x)) := by
    calc
      _ = deriv (fun t : ℝ => output B V q
          (Function.update x k (x k + t • w))) 0 := hsum.deriv.symm
      _ = _ := output_key_deriv B V q x k w
  have hsum' := hsum.congr_deriv hderiv
  simpa [output] using hsum'

/-- Diagonal second derivative with respect to one key state (D5). -/
theorem output_key_second_deriv (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w w' : E) :
    deriv (fun t : ℝ => deriv (fun s : ℝ => output B V q
      (Function.update x k (x k + t • w' + s • w))) 0) 0 =
      (weight B q x k * (1 - weight B q x k)) •
        ((B q) w' • V w + (B q) w • V w') +
      (weight B q x k * (1 - 2 * weight B q x k) *
        (B q) w * (B q) w') • (V (x k) - output B V q x) := by
  let xPath : ℝ → ι → E := fun t => Function.update x k (x k + t • w')
  let αPath : ℝ → ℝ := fun t => weight B q (xPath t) k
  let diffPath : ℝ → E := fun t => V (xPath t k) - output B V q (xPath t)
  have hpath (t s : ℝ) :
      Function.update (xPath t) k (xPath t k + s • w) =
        Function.update x k (x k + t • w' + s • w) := by
    funext j
    by_cases hj : j = k
    · subst j
      simp [xPath]
    · simp [xPath, Function.update_of_ne, hj]
  have hfirst : (fun t : ℝ => deriv (fun s : ℝ => output B V q
      (Function.update x k (x k + t • w' + s • w))) 0) =
      fun t => αPath t • (V w + (B q) w • diffPath t) := by
    funext t
    have h := output_key_deriv B V q (xPath t) k w
    have hfun : (fun s : ℝ => output B V q
        (Function.update x k (x k + t • w' + s • w))) =
        fun s => output B V q
          (Function.update (xPath t) k (xPath t k + s • w)) := by
      funext s
      rw [hpath]
    rw [hfun]
    simpa [xPath, αPath, diffPath, Function.update_self] using h
  rw [hfirst]
  let α : ℝ := weight B q x k
  let lam : ℝ := (B q) w
  let lamPrime : ℝ := (B q) w'
  let d : E := V (x k) - output B V q x
  let D : E := α • (V w' + lamPrime • d)
  have hα : HasDerivAt αPath (α * (1 - α) * lamPrime) 0 := by
    have h := weight_key_hasDerivAt B q x k k w'
    convert h using 1
    simp [α, lamPrime]
    ring
  have hout := output_key_hasDerivAt B V q x k w'
  have hdiff : HasDerivAt diffPath (V w' - D) 0 := by
    have hvalue : HasDerivAt (fun t : ℝ => V (xPath t k)) (V w') 0 := by
      have hid : HasDerivAt (fun t : ℝ => t • V w') (V w') 0 := by
        simpa using (hasDerivAt_id (x := (0 : ℝ))).smul_const (V w')
      have h := hid.const_add (V (x k))
      have hfun : (fun t : ℝ => V (xPath t k)) = fun t => V (x k) + t • V w' := by
        funext t
        simp [xPath, Function.update_self, map_add, map_smul]
      rw [hfun]
      exact h
    have houtPath := output_key_hasDerivAt B V q x k w'
    have houtD :
        weight B q x k • (V w' + (B q) w' • (V (x k) - output B V q x)) = D := by
      simp [D, α, lamPrime, d]
    have houtPath' := houtPath.congr_deriv houtD
    have hsub := hvalue.sub houtPath'
    convert hsub using 1
  have hbracket : HasDerivAt
      (fun t : ℝ => V w + lam • diffPath t)
      (lam • (V w' - D)) 0 := by
    simpa [smul_sub, sub_smul] using (hdiff.const_smul lam).const_add (V w)
  have hresult := hα.smul hbracket
  have hD5 :
      (α * (1 - α) * lamPrime) • (V w + lam • d) +
        α • (lam • (V w' - D)) =
      (α * (1 - α)) • (lamPrime • V w + lam • V w') +
        (α * (1 - 2 * α) * lam * lamPrime) • d := by
    simp [D, α, lam, lamPrime, d, mul_smul, smul_add, sub_smul]
    module
  have hfinal := hresult.deriv
  have hfinal' :
      deriv (fun t : ℝ => αPath t •
        (V w + lam • diffPath t)) 0 =
      (α * (1 - α) * lamPrime) • (V w + lam • d) +
        α • (lam • (V w' - D)) := by
    convert hfinal using 1
    simp [αPath, xPath, diffPath, α, d, lam, Function.update_self,
      add_comm, add_assoc]
  have htarget :
      (α * (1 - α)) • (lamPrime • V w + lam • V w') +
        (α * (1 - 2 * α) * lam * lamPrime) • d =
      (weight B q x k * (1 - weight B q x k)) •
        ((B q) w' • V w + (B q) w • V w') +
      (weight B q x k * (1 - 2 * weight B q x k) *
        (B q) w * (B q) w') • (V (x k) - output B V q x) := by
    simp [α, lam, lamPrime, d]
  calc
    _ = (α * (1 - α) * lamPrime) • (V w + lam • d) +
        α • (lam • (V w' - D)) := hfinal'
    _ = _ := hD5
    _ = _ := htarget

/-- Norm estimate (D5) for the diagonal key-state Hessian block. -/
theorem output_key_second_deriv_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w w' : E) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hw : ‖w‖ ≤ 1) (hw' : ‖w'‖ ≤ 1) (hx : ∀ j, ‖x j‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => deriv (fun s : ℝ => output B V q
      (Function.update x k (x k + t • w' + s • w))) 0) 0‖ ≤
      2 * R * β * ρ * (1 + β * ρ ^ 2) * weight B q x k := by
  let α := weight B q x k
  let lam := (B q) w
  let lamPrime := (B q) w'
  let d := V (x k) - output B V q x
  have hα : 0 ≤ α := le_of_lt (weight_pos B q x k)
  have hαle : α ≤ 1 := by
    rw [← sum_weight_eq_one B q x]
    exact Finset.single_le_sum (fun j hj => le_of_lt (weight_pos B q x j))
      (Finset.mem_univ k)
  have hvw : ‖V w‖ ≤ R := by
    calc
      ‖V w‖ ≤ ‖V‖ * ‖w‖ := V.le_opNorm _
      _ ≤ R * 1 := mul_le_mul hV hw (norm_nonneg _) hR
      _ = R := by ring
  have hvw' : ‖V w'‖ ≤ R := by
    calc
      ‖V w'‖ ≤ ‖V‖ * ‖w'‖ := V.le_opNorm _
      _ ≤ R * 1 := mul_le_mul hV hw' (norm_nonneg _) hR
      _ = R := by ring
  have hdiff : ‖d‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc
        ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    dsimp [d]
    calc
      ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  have hlam : |lam| ≤ β * ρ := by
    calc
      |lam| = ‖(B q) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by
        simpa [lam, mul_one] using
          (logit_norm_le B q w β ρ 1 hβ hρ (by norm_num) hB hq hw)
  have hlam' : |lamPrime| ≤ β * ρ := by
    calc
      |lamPrime| = ‖(B q) w'‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by
        simpa [lamPrime, mul_one] using
          (logit_norm_le B q w' β ρ 1 hβ hρ (by norm_num) hB hq hw')
  have hfirst :
      ‖lamPrime • V w + lam • V w'‖ ≤ 2 * β * ρ * R := by
    calc
      _ ≤ ‖lamPrime • V w‖ + ‖lam • V w'‖ := norm_add_le _ _
      _ = |lamPrime| * ‖V w‖ + |lam| * ‖V w'‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
      _ ≤ β * ρ * R + β * ρ * R := add_le_add
        (mul_le_mul hlam' hvw (norm_nonneg _) (mul_nonneg hβ hρ))
        (mul_le_mul hlam hvw' (norm_nonneg _) (mul_nonneg hβ hρ))
      _ = 2 * β * ρ * R := by ring
  have hcoef₁ : |α * (1 - α)| ≤ α := by
    rw [abs_of_nonneg (mul_nonneg hα (sub_nonneg.mpr hαle))]
    nlinarith
  have hcoef₂ : |α * (1 - 2 * α) * lam * lamPrime| ≤
      α * (β * ρ) * (β * ρ) := by
    have hfactor : |1 - 2 * α| ≤ 1 := by
      rw [abs_le]
      constructor <;> nlinarith
    calc
      _ = α * |1 - 2 * α| * |lam| * |lamPrime| := by
        rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg hα]
      _ ≤ α * 1 * (β * ρ) * (β * ρ) := by
        gcongr
      _ = _ := by ring
  rw [output_key_second_deriv]
  calc
    ‖(α * (1 - α)) • (lamPrime • V w + lam • V w') +
        (α * (1 - 2 * α) * lam * lamPrime) • d‖ ≤
      |α * (1 - α)| * ‖lamPrime • V w + lam • V w'‖ +
        |α * (1 - 2 * α) * lam * lamPrime| * ‖d‖ := by
      calc
        _ ≤ ‖(α * (1 - α)) • (lamPrime • V w + lam • V w')‖ +
            ‖(α * (1 - 2 * α) * lam * lamPrime) • d‖ := norm_add_le _ _
        _ = _ := by rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
    _ ≤ α * (2 * β * ρ * R) +
        (α * (β * ρ) * (β * ρ)) * (2 * R * ρ) := add_le_add
          (mul_le_mul hcoef₁ hfirst (norm_nonneg _) (by positivity))
          (mul_le_mul hcoef₂ hdiff (norm_nonneg _) (by positivity))
    _ = 2 * R * β * ρ * (1 + β * ρ ^ 2) * α := by ring

/-- Norm estimate (D5) for the diagonal key-state Hessian block. -/
theorem output_key_second_deriv_norm_le_general (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w w' : E) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hx : ∀ j, ‖x j‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => deriv (fun s : ℝ => output B V q
      (Function.update x k (x k + t • w' + s • w))) 0) 0‖ ≤
      2 * R * β * ρ * (1 + β * ρ ^ 2) * weight B q x k * ‖w‖ * ‖w'‖ := by
  let α := weight B q x k
  let lam := (B q) w
  let lamPrime := (B q) w'
  let d := V (x k) - output B V q x
  have hα : 0 ≤ α := le_of_lt (weight_pos B q x k)
  have hαle : α ≤ 1 := by
    rw [← sum_weight_eq_one B q x]
    exact Finset.single_le_sum (fun j hj => le_of_lt (weight_pos B q x j))
      (Finset.mem_univ k)
  have hvw : ‖V w‖ ≤ R * ‖w‖ := by
    calc
      ‖V w‖ ≤ ‖V‖ * ‖w‖ := V.le_opNorm _
      _ ≤ R * ‖w‖ := mul_le_mul hV le_rfl (norm_nonneg _) hR
  have hvw' : ‖V w'‖ ≤ R * ‖w'‖ := by
    calc
      ‖V w'‖ ≤ ‖V‖ * ‖w'‖ := V.le_opNorm _
      _ ≤ R * ‖w'‖ := mul_le_mul hV le_rfl (norm_nonneg _) hR
  have hdiff : ‖d‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc
        ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    dsimp [d]
    calc
      ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  have hlam : |lam| ≤ β * ρ * ‖w‖ := by
    calc
      |lam| = ‖(B q) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ * ‖w‖ := by
        exact logit_norm_le B q w β ρ ‖w‖ hβ hρ (norm_nonneg _) hB hq le_rfl
  have hlam' : |lamPrime| ≤ β * ρ * ‖w'‖ := by
    calc
      |lamPrime| = ‖(B q) w'‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ * ‖w'‖ := by
        exact logit_norm_le B q w' β ρ ‖w'‖ hβ hρ (norm_nonneg _) hB hq le_rfl
  have hfirst :
      ‖lamPrime • V w + lam • V w'‖ ≤ 2 * β * ρ * R * ‖w‖ * ‖w'‖ := by
    calc
      _ ≤ ‖lamPrime • V w‖ + ‖lam • V w'‖ := norm_add_le _ _
      _ = |lamPrime| * ‖V w‖ + |lam| * ‖V w'‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
      _ ≤ β * ρ * ‖w'‖ * (R * ‖w‖) + β * ρ * ‖w‖ * (R * ‖w'‖) := add_le_add
        (mul_le_mul hlam' hvw (norm_nonneg _) (by positivity))
        (mul_le_mul hlam hvw' (norm_nonneg _) (by positivity))
      _ = 2 * β * ρ * R * ‖w‖ * ‖w'‖ := by ring
  have hcoef₁ : |α * (1 - α)| ≤ α := by
    rw [abs_of_nonneg (mul_nonneg hα (sub_nonneg.mpr hαle))]
    nlinarith
  have hcoef₂ : |α * (1 - 2 * α) * lam * lamPrime| ≤
      α * (β * ρ * ‖w‖) * (β * ρ * ‖w'‖) := by
    have hfactor : |1 - 2 * α| ≤ 1 := by
      rw [abs_le]
      constructor <;> nlinarith
    calc
      _ = α * |1 - 2 * α| * |lam| * |lamPrime| := by
        rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg hα]
      _ ≤ α * 1 * (β * ρ * ‖w‖) * (β * ρ * ‖w'‖) := by
        gcongr
      _ = _ := by ring
  rw [output_key_second_deriv]
  calc
    ‖(α * (1 - α)) • (lamPrime • V w + lam • V w') +
        (α * (1 - 2 * α) * lam * lamPrime) • d‖ ≤
      |α * (1 - α)| * ‖lamPrime • V w + lam • V w'‖ +
        |α * (1 - 2 * α) * lam * lamPrime| * ‖d‖ := by
      calc
        _ ≤ ‖(α * (1 - α)) • (lamPrime • V w + lam • V w')‖ +
            ‖(α * (1 - 2 * α) * lam * lamPrime) • d‖ := norm_add_le _ _
        _ = _ := by rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
    _ ≤ α * (2 * β * ρ * R * ‖w‖ * ‖w'‖) +
        (α * (β * ρ * ‖w‖) * (β * ρ * ‖w'‖)) * (2 * R * ρ) := add_le_add
          (mul_le_mul hcoef₁ hfirst (norm_nonneg _) (by positivity))
          (mul_le_mul hcoef₂ hdiff (norm_nonneg _) (by positivity))
    _ = 2 * R * β * ρ * (1 + β * ρ ^ 2) * α * ‖w‖ * ‖w'‖ := by ring


set_option maxHeartbeats 2000000 in
-- The nested derivative of two simultaneous key updates expands large finite
-- sums; this local limit is needed to elaborate the exact D6 identity.
/-- Mixed second derivative with respect to two distinct key states (D6). -/
theorem output_key_cross_second_deriv (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k m : ι) (hkm : k ≠ m) (w w' : E) :
    deriv (fun t : ℝ => deriv (fun s : ℝ => output B V q
      (Function.update (Function.update x m (x m + t • w')) k
        (x k + s • w))) 0) 0 =
      -((weight B q x k * weight B q x m)) •
        ((B q) w' • V w + (B q) w • V w' +
          ((B q) w * (B q) w') •
            (V (x k) + V (x m) - (2 : ℝ) • output B V q x)) := by
  let xPath : ℝ → ι → E := fun t => Function.update x m (x m + t • w')
  let αk : ℝ := weight B q x k
  let αm : ℝ := weight B q x m
  let lamK : ℝ := (B q) w
  let lamM : ℝ := (B q) w'
  let dK : E := V (x k) - output B V q x
  let dM : E := V (x m) - output B V q x
  let Dm : E := αm • (V w' + lamM • dM)
  have hxPath0 : xPath 0 = x := by
    funext j
    by_cases hj : j = m
    · subst j
      simp [xPath]
    · simp [xPath, Function.update_of_ne, hj]
  have hkPath (t : ℝ) : xPath t k = x k := by
    simp [xPath, Function.update_of_ne, hkm]
  have hfirst : (fun t : ℝ => deriv (fun s : ℝ => output B V q
      (Function.update (xPath t) k (x k + s • w))) 0) =
      fun t => weight B q (xPath t) k •
        (V w + lamK • (V (xPath t k) - output B V q (xPath t))) := by
    funext t
    have h := output_key_deriv B V q (xPath t) k w
    have hfun : (fun s : ℝ => output B V q
        (Function.update (xPath t) k (xPath t k + s • w))) =
        fun s => output B V q (Function.update (xPath t) k (x k + s • w)) := by
      funext s
      congr 1
      rw [hkPath t]
    rw [hfun] at h
    exact h
  rw [hfirst]
  have hαk : HasDerivAt (fun t : ℝ => weight B q (xPath t) k)
      (-(αk * αm * lamM)) 0 := by
    have h := weight_key_hasDerivAt B q x m k w'
    have hne : k ≠ m := hkm
    simpa [xPath, αk, αm, lamM, hxPath0, hne, mul_assoc] using h
  have hout := output_key_hasDerivAt B V q x m w'
  have hvalue : HasDerivAt (fun t : ℝ => V (xPath t k)) 0 0 := by
    have hconst : ∀ t : ℝ, xPath t k = x k := by
      intro t
      simp [xPath, Function.update_of_ne, hkm]
    have hfun : (fun t : ℝ => V (xPath t k)) = fun _ : ℝ => V (x k) := by
      funext t
      rw [hconst t]
    rw [hfun]
    exact hasDerivAt_const (c := V (x k)) (x := (0 : ℝ))
  have houtD :
      weight B q x m • (V w' + (B q) w' • (V (x m) - output B V q x)) = Dm := by
    simp [Dm, αm, lamM, dM]
  have houtPath := hout.congr_deriv houtD
  have hdiff : HasDerivAt
      (fun t : ℝ => V (xPath t k) - output B V q (xPath t)) (-Dm) 0 := by
    have hsub := hvalue.sub houtPath
    convert hsub using 1
    simp [dM, Dm, αm, lamM, sub_eq_add_neg, add_comm]
  have hbracket : HasDerivAt
      (fun t : ℝ => V w + lamK •
        (V (xPath t k) - output B V q (xPath t)))
      (lamK • (-Dm)) 0 := by
    simpa using (hdiff.const_smul lamK).const_add (V w)
  have hresult := hαk.smul hbracket
  have hfinal : deriv
      (fun t : ℝ => weight B q (xPath t) k •
        (V w + lamK • (V (xPath t k) - output B V q (xPath t)))) 0 =
      (-(αk * αm * lamM)) • (V w + lamK • dK) +
        αk • (lamK • (-Dm)) := by
    convert hresult.deriv using 1
    simp [αk, lamK, xPath, dK, hxPath0, Function.update_of_ne, hkm,
      add_comm]
  have halgebra :
      (-(αk * αm * lamM)) • (V w + lamK • dK) +
        αk • (lamK • (-Dm)) =
      -((αk * αm)) •
        (lamM • V w + lamK • V w' + (lamK * lamM) • (dK + dM)) := by
    simp [Dm, αm, lamK, lamM, dK, dM, mul_smul, smul_add,
      neg_smul, smul_neg, add_assoc, add_comm, add_left_comm]
    module
  have htarget :
      -((αk * αm)) •
        (lamM • V w + lamK • V w' + (lamK * lamM) • (dK + dM)) =
      -((weight B q x k * weight B q x m)) •
        ((B q) w' • V w + (B q) w • V w' +
          ((B q) w * (B q) w') •
            (V (x k) + V (x m) - (2 : ℝ) • output B V q x)) := by
    simp only [αk, αm, lamK, lamM, dK, dM]
    module
  calc
    _ = (-(αk * αm * lamM)) • (V w + lamK • dK) +
        αk • (lamK • (-Dm)) := hfinal
    _ = _ := halgebra
    _ = _ := htarget

/-- Norm estimate for the distinct-key Hessian block (D6). -/
theorem output_key_cross_second_deriv_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k m : ι) (hkm : k ≠ m) (w w' : E) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hw : ‖w‖ ≤ 1) (hw' : ‖w'‖ ≤ 1) (hx : ∀ j, ‖x j‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => deriv (fun s : ℝ => output B V q
      (Function.update (Function.update x m (x m + t • w')) k
        (x k + s • w))) 0) 0‖ ≤
      2 * R * β * ρ * (1 + 2 * β * ρ ^ 2) *
        weight B q x k * weight B q x m := by
  rw [output_key_cross_second_deriv B V q x k m hkm w w']
  let αk := weight B q x k
  let αm := weight B q x m
  let lamK := (B q) w
  let lamM := (B q) w'
  let dK := V (x k) - output B V q x
  let dM := V (x m) - output B V q x
  have hαk : 0 ≤ αk := le_of_lt (weight_pos B q x k)
  have hαm : 0 ≤ αm := le_of_lt (weight_pos B q x m)
  have hαk_le : αk ≤ 1 := by
    rw [← sum_weight_eq_one B q x]
    exact Finset.single_le_sum (fun j hj => le_of_lt (weight_pos B q x j))
      (Finset.mem_univ k)
  have hαm_le : αm ≤ 1 := by
    rw [← sum_weight_eq_one B q x]
    exact Finset.single_le_sum (fun j hj => le_of_lt (weight_pos B q x j))
      (Finset.mem_univ m)
  have hVw : ‖V w‖ ≤ R := by
    calc ‖V w‖ ≤ ‖V‖ * ‖w‖ := V.le_opNorm _
      _ ≤ R * 1 := mul_le_mul hV hw (norm_nonneg _) hR
      _ = R := by ring
  have hVw' : ‖V w'‖ ≤ R := by
    calc ‖V w'‖ ≤ ‖V‖ * ‖w'‖ := V.le_opNorm _
      _ ≤ R * 1 := mul_le_mul hV hw' (norm_nonneg _) hR
      _ = R := by ring
  have hdK : ‖dK‖ ≤ 2 * R * ρ := by
    have hVk : ‖V (x k)‖ ≤ R * ρ := by
      calc ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    dsimp [dK]
    calc ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hVk hout
      _ = 2 * R * ρ := by ring
  have hdM : ‖dM‖ ≤ 2 * R * ρ := by
    have hVm : ‖V (x m)‖ ≤ R * ρ := by
      calc ‖V (x m)‖ ≤ ‖V‖ * ‖x m‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx m) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    dsimp [dM]
    calc ‖V (x m) - output B V q x‖ ≤ ‖V (x m)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hVm hout
      _ = 2 * R * ρ := by ring
  have hlamK : |lamK| ≤ β * ρ := by
    calc |lamK| = ‖(B q) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by simpa [lamK, mul_one] using
        (logit_norm_le B q w β ρ 1 hβ hρ (by norm_num) hB hq hw)
  have hlamM : |lamM| ≤ β * ρ := by
    calc |lamM| = ‖(B q) w'‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by simpa [lamM, mul_one] using
        (logit_norm_le B q w' β ρ 1 hβ hρ (by norm_num) hB hq hw')
  have hbracket : ‖lamM • V w + lamK • V w' +
      (lamK * lamM) • (dK + dM)‖ ≤ 2 * R * β * ρ +
        4 * R * β ^ 2 * ρ ^ 3 := by
    have hthirdcoef : |lamK * lamM| ≤ (β * ρ) * (β * ρ) := by
      rw [abs_mul]
      exact mul_le_mul hlamK hlamM (abs_nonneg _) (mul_nonneg hβ hρ)
    have hsum : ‖dK + dM‖ ≤ 2 * R * ρ + 2 * R * ρ := by
      calc ‖dK + dM‖ ≤ ‖dK‖ + ‖dM‖ := norm_add_le _ _
        _ ≤ 2 * R * ρ + 2 * R * ρ := add_le_add hdK hdM
    have hterm1 := mul_le_mul hlamM hVw (norm_nonneg (V w))
      (mul_nonneg hβ hρ)
    have hterm2 := mul_le_mul hlamK hVw' (norm_nonneg (V w'))
      (mul_nonneg hβ hρ)
    have hterm3 := mul_le_mul hthirdcoef hsum
      (norm_nonneg (dK + dM)) (by positivity : 0 ≤ (β * ρ) * (β * ρ))
    calc
      _ ≤ ‖lamM • V w‖ + ‖lamK • V w'‖ +
          ‖(lamK * lamM) • (dK + dM)‖ := by
        calc ‖lamM • V w + lamK • V w' + (lamK * lamM) • (dK + dM)‖
            ≤ ‖lamM • V w + lamK • V w'‖ +
              ‖(lamK * lamM) • (dK + dM)‖ := norm_add_le _ _
          _ ≤ ‖lamM • V w‖ + ‖lamK • V w'‖ +
              ‖(lamK * lamM) • (dK + dM)‖ := by
            exact add_le_add_left (norm_add_le (lamM • V w) (lamK • V w')) _
      _ = |lamM| * ‖V w‖ + |lamK| * ‖V w'‖ +
          |lamK * lamM| * ‖dK + dM‖ := by
        rw [norm_smul, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
          Real.norm_eq_abs]
      _ ≤ β * ρ * R + β * ρ * R +
          ((β * ρ) * (β * ρ)) * (2 * R * ρ + 2 * R * ρ) := by
        calc
          _ ≤ β * ρ * R + β * ρ * R +
              ((β * ρ) * (β * ρ)) * (2 * R * ρ + 2 * R * ρ) := by
            exact add_le_add (add_le_add hterm1 hterm2) hterm3
          _ = β * ρ * R + β * ρ * R +
              ((β * ρ) * (β * ρ)) * (2 * R * ρ + 2 * R * ρ) := rfl
      _ = 2 * R * β * ρ + 4 * R * β ^ 2 * ρ ^ 3 := by ring
  have hcoef : |αk * αm| = αk * αm := abs_of_nonneg (mul_nonneg hαk hαm)
  have hvec : lamM • V w + lamK • V w' +
      (lamK * lamM) • (dK + dM) =
      (B q) w' • V w + (B q) w • V w' +
        ((B q) w * (B q) w') •
          (V (x k) + V (x m) - (2 : ℝ) • output B V q x) := by
    simp [lamK, lamM, dK, dM]
    module
  calc
    _ = αk * αm *
        ‖lamM • V w + lamK • V w' + (lamK * lamM) • (dK + dM)‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_neg, hcoef, hvec]
    _ ≤ αk * αm * (2 * R * β * ρ + 4 * R * β ^ 2 * ρ ^ 3) :=
      mul_le_mul_of_nonneg_left hbracket (mul_nonneg hαk hαm)
    _ = 2 * R * β * ρ * (1 + 2 * β * ρ ^ 2) * αk * αm := by ring

/-- Norm estimate for the distinct-key Hessian block (D6). -/
theorem output_key_cross_second_deriv_norm_le_general (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k m : ι) (hkm : k ≠ m) (w w' : E) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hx : ∀ j, ‖x j‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => deriv (fun s : ℝ => output B V q
      (Function.update (Function.update x m (x m + t • w')) k
        (x k + s • w))) 0) 0‖ ≤
      2 * R * β * ρ * (1 + 2 * β * ρ ^ 2) *
        weight B q x k * weight B q x m * ‖w‖ * ‖w'‖ := by
  rw [output_key_cross_second_deriv B V q x k m hkm w w']
  let αk := weight B q x k
  let αm := weight B q x m
  let lamK := (B q) w
  let lamM := (B q) w'
  let dK := V (x k) - output B V q x
  let dM := V (x m) - output B V q x
  have hαk : 0 ≤ αk := le_of_lt (weight_pos B q x k)
  have hαm : 0 ≤ αm := le_of_lt (weight_pos B q x m)
  have hαk_le : αk ≤ 1 := by
    rw [← sum_weight_eq_one B q x]
    exact Finset.single_le_sum (fun j hj => le_of_lt (weight_pos B q x j))
      (Finset.mem_univ k)
  have hαm_le : αm ≤ 1 := by
    rw [← sum_weight_eq_one B q x]
    exact Finset.single_le_sum (fun j hj => le_of_lt (weight_pos B q x j))
      (Finset.mem_univ m)
  have hVw : ‖V w‖ ≤ R * ‖w‖ := by
    calc ‖V w‖ ≤ ‖V‖ * ‖w‖ := V.le_opNorm _
      _ ≤ R * ‖w‖ := mul_le_mul hV le_rfl (norm_nonneg _) hR
  have hVw' : ‖V w'‖ ≤ R * ‖w'‖ := by
    calc ‖V w'‖ ≤ ‖V‖ * ‖w'‖ := V.le_opNorm _
      _ ≤ R * ‖w'‖ := mul_le_mul hV le_rfl (norm_nonneg _) hR
  have hdK : ‖dK‖ ≤ 2 * R * ρ := by
    have hVk : ‖V (x k)‖ ≤ R * ρ := by
      calc ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    dsimp [dK]
    calc ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hVk hout
      _ = 2 * R * ρ := by ring
  have hdM : ‖dM‖ ≤ 2 * R * ρ := by
    have hVm : ‖V (x m)‖ ≤ R * ρ := by
      calc ‖V (x m)‖ ≤ ‖V‖ * ‖x m‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx m) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    dsimp [dM]
    calc ‖V (x m) - output B V q x‖ ≤ ‖V (x m)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hVm hout
      _ = 2 * R * ρ := by ring
  have hlamK : |lamK| ≤ β * ρ * ‖w‖ := by
    calc |lamK| = ‖(B q) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ * ‖w‖ := logit_norm_le B q w β ρ ‖w‖
        hβ hρ (norm_nonneg _) hB hq le_rfl
  have hlamM : |lamM| ≤ β * ρ * ‖w'‖ := by
    calc |lamM| = ‖(B q) w'‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ * ‖w'‖ := logit_norm_le B q w' β ρ ‖w'‖
        hβ hρ (norm_nonneg _) hB hq le_rfl
  have hbracket : ‖lamM • V w + lamK • V w' +
      (lamK * lamM) • (dK + dM)‖ ≤
        (2 * R * β * ρ + 4 * R * β ^ 2 * ρ ^ 3) * ‖w‖ * ‖w'‖ := by
    have hthirdcoef : |lamK * lamM| ≤
      (β * ρ * ‖w‖) * (β * ρ * ‖w'‖) := by
      rw [abs_mul]
      exact mul_le_mul hlamK hlamM (abs_nonneg _)
        (mul_nonneg (mul_nonneg hβ hρ) (norm_nonneg _))
    have hsum : ‖dK + dM‖ ≤ 2 * R * ρ + 2 * R * ρ := by
      calc ‖dK + dM‖ ≤ ‖dK‖ + ‖dM‖ := norm_add_le _ _
        _ ≤ 2 * R * ρ + 2 * R * ρ := add_le_add hdK hdM
    have hterm1 := mul_le_mul hlamM hVw (norm_nonneg (V w))
      (mul_nonneg (mul_nonneg hβ hρ) (norm_nonneg w'))
    have hterm2 := mul_le_mul hlamK hVw' (norm_nonneg (V w'))
      (mul_nonneg (mul_nonneg hβ hρ) (norm_nonneg w))
    have hterm3 := mul_le_mul hthirdcoef hsum
      (norm_nonneg (dK + dM))
      (by positivity : 0 ≤ (β * ρ * ‖w‖) * (β * ρ * ‖w'‖))
    calc
      _ ≤ ‖lamM • V w‖ + ‖lamK • V w'‖ +
          ‖(lamK * lamM) • (dK + dM)‖ := by
        calc ‖lamM • V w + lamK • V w' + (lamK * lamM) • (dK + dM)‖
            ≤ ‖lamM • V w + lamK • V w'‖ +
              ‖(lamK * lamM) • (dK + dM)‖ := norm_add_le _ _
          _ ≤ ‖lamM • V w‖ + ‖lamK • V w'‖ +
              ‖(lamK * lamM) • (dK + dM)‖ := by
            exact add_le_add_left (norm_add_le (lamM • V w) (lamK • V w')) _
      _ = |lamM| * ‖V w‖ + |lamK| * ‖V w'‖ +
          |lamK * lamM| * ‖dK + dM‖ := by
        rw [norm_smul, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
          Real.norm_eq_abs]
      _ ≤ β * ρ * ‖w'‖ * (R * ‖w‖) + β * ρ * ‖w‖ * (R * ‖w'‖) +
          ((β * ρ * ‖w‖) * (β * ρ * ‖w'‖)) * (2 * R * ρ + 2 * R * ρ) := by
        exact add_le_add (add_le_add hterm1 hterm2) hterm3
      _ = (2 * R * β * ρ + 4 * R * β ^ 2 * ρ ^ 3) * ‖w‖ * ‖w'‖ := by ring
  have hcoef : |αk * αm| = αk * αm := abs_of_nonneg (mul_nonneg hαk hαm)
  have hvec : lamM • V w + lamK • V w' +
      (lamK * lamM) • (dK + dM) =
      (B q) w' • V w + (B q) w • V w' +
        ((B q) w * (B q) w') •
          (V (x k) + V (x m) - (2 : ℝ) • output B V q x) := by
    simp [lamK, lamM, dK, dM]
    module
  calc
    _ = αk * αm *
        ‖lamM • V w + lamK • V w' + (lamK * lamM) • (dK + dM)‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_neg, hcoef, hvec]
    _ ≤ αk * αm * ((2 * R * β * ρ + 4 * R * β ^ 2 * ρ ^ 3) * ‖w‖ * ‖w'‖) :=
      mul_le_mul_of_nonneg_left hbracket (mul_nonneg hαk hαm)
    _ = 2 * R * β * ρ * (1 + 2 * β * ρ ^ 2) * αk * αm * ‖w‖ * ‖w'‖ := by ring


set_option maxHeartbeats 800000 in
-- The query derivative expands the key derivative and softmax normalization;
-- the local limit prevents heartbeat exhaustion during that expansion.
/-- Mixed query/key derivative (D4): differentiate the exact key derivative
with respect to the query. -/
theorem output_query_key_mixed_deriv (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w : E) :
    deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (q + t • v)
      (Function.update x k (x k + s • w))) 0) 0 =
      (weight B q x k *
        ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) •
          (V w + (B q) w • (V (x k) - output B V q x)) -
        (weight B q x k * (B q) w) •
          deriv (fun t : ℝ => output B V (q + t • v) x) 0 +
        (weight B q x k * (B v) w) • (V (x k) - output B V q x) := by
  have hfirst : (fun t : ℝ => deriv (fun s : ℝ => output B V (q + t • v)
      (Function.update x k (x k + s • w))) 0) =
      fun t => weight B (q + t • v) x k •
        (V w + (B (q + t • v)) w •
          (V (x k) - output B V (q + t • v) x)) := by
    funext t
    exact output_key_deriv B V (q + t • v) x k w
  rw [hfirst]
  have hweight : HasDerivAt (fun t : ℝ => weight B (q + t • v) x k)
      (weight B q x k *
        ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) 0 := by
    have hds : ∀ j, HasDerivAt (fun t : ℝ => (B (q + t • v)) (x j))
        ((B v) (x j)) 0 := fun j => logit_query_hasDerivAt B q v x j
    have h := softmaxWeight_deriv
      (fun j t => (B (q + t • v)) (x j)) (fun j => (B v) (x j)) hds k
    simpa [weight, partition, softmaxWeight] using h
  have hout := output_query_hasDerivAt_centered B V q v x
  let Dq : E := deriv (fun t : ℝ => output B V (q + t • v) x) 0
  have hdiff : HasDerivAt
      (fun t : ℝ => V (x k) - output B V (q + t • v) x) (-Dq) 0 := by
    have houtd := hout.deriv
    simpa [Dq, houtd] using hout.const_sub (V (x k))
  have hlam : HasDerivAt (fun t : ℝ => (B (q + t • v)) w) ((B v) w) 0 := by
    have h := logit_query_hasDerivAt B q v (fun _ => w) k
    simpa using h
  have hbracket : HasDerivAt
      (fun t : ℝ => V w + (B (q + t • v)) w •
        (V (x k) - output B V (q + t • v) x))
      ((B v) w • (V (x k) - output B V q x) -
        (B q) w • Dq) 0 := by
    have hp := hlam.smul hdiff
    have hp' := hp.add_const (V w)
    simpa [Dq, sub_eq_add_neg, smul_sub, sub_smul,
      add_comm, add_left_comm, add_assoc] using hp'
  have hresult := hweight.smul hbracket
  have hDq : Dq = deriv (fun t : ℝ => output B V (q + t • v) x) 0 := rfl
  convert hresult.deriv using 1
  simp [Dq, sub_eq_add_neg, smul_add, add_assoc, add_comm, add_left_comm]
  module

/-- D1 for an arbitrary query direction, with the direction norm kept in
the estimate. -/
theorem output_query_deriv_norm_le_general (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v : E) (x : ι → E)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ ≤
      2 * R * β * ρ ^ 2 * ‖v‖ := by
  rw [output_query_deriv]
  have hcenter (k : ι) : ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    calc ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  have hlogit (k : ι) : |(B v) (x k)| ≤ β * ‖v‖ * ρ := by
    calc |(B v) (x k)| = ‖(B v) (x k)‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ‖v‖ * ρ := logit_norm_le B v (x k) β ‖v‖ ρ
        hβ (norm_nonneg _) hρ hB le_rfl (hx k)
  have hweight (k : ι) : 0 ≤ weight B q x k := le_of_lt (weight_pos B q x k)
  calc
    ‖∑ k : ι, (weight B q x k * (B v) (x k)) •
        (V (x k) - output B V q x)‖ ≤
      ∑ k : ι, ‖(weight B q x k * (B v) (x k)) •
        (V (x k) - output B V q x)‖ := norm_sum_le _ _
    _ ≤ ∑ k : ι, weight B q x k * (β * ‖v‖ * ρ) * (2 * R * ρ) := by
      apply Finset.sum_le_sum
      intro k hk
      rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hweight k)]
      calc
        weight B q x k * |(B v) (x k)| * ‖V (x k) - output B V q x‖ ≤
          weight B q x k * (β * ‖v‖ * ρ) * ‖V (x k) - output B V q x‖ := by
            exact mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left (hlogit k) (hweight k)) (norm_nonneg _)
        _ ≤ weight B q x k * (β * ‖v‖ * ρ) * (2 * R * ρ) := by
            apply mul_le_mul_of_nonneg_left (hcenter k)
            exact mul_nonneg (hweight k)
              (mul_nonneg (mul_nonneg hβ (norm_nonneg _)) hρ)
    _ = 2 * R * β * ρ ^ 2 * ‖v‖ := by
      calc
        _ = (∑ k : ι, weight B q x k) *
            ((β * ‖v‖ * ρ) * (2 * R * ρ)) := by
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro k hk
          ring
        _ = _ := by rw [sum_weight_eq_one]; ring

/-- Norm estimate (D4) for one query/key mixed block. -/
theorem output_query_key_mixed_deriv_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w : E) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hv : ‖v‖ ≤ 1) (hw : ‖w‖ ≤ 1) (hx : ∀ j, ‖x j‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (q + t • v)
      (Function.update x k (x k + s • w))) 0) 0‖ ≤
      4 * R * β * ρ * (1 + 2 * β * ρ ^ 2) * weight B q x k := by
  let α := weight B q x k
  let g : ι → ℝ := fun j => (B v) (x j)
  let μ := ∑ j : ι, weight B q x j * g j
  let δ := g k - μ
  let c := 1 + 2 * β * ρ ^ 2
  have hα : 0 ≤ α := le_of_lt (weight_pos B q x k)
  have hsum : (∑ j : ι, weight B q x j) = 1 := sum_weight_eq_one B q x
  have hg (j : ι) : |g j| ≤ β * ρ := by
    have h := logit_norm_le B v (x j) β 1 ρ hβ (by norm_num) hρ hB hv (hx j)
    calc
      |g j| = ‖(B v) (x j)‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by simpa [g, mul_one] using h
  have hδ : |δ| ≤ 2 * β * ρ := by
    simpa [δ, μ, g, mul_assoc] using weighted_center_abs_le
      (fun j => weight B q x j) (fun j => (B v) (x j)) (β * ρ)
      (fun j => le_of_lt (weight_pos B q x j)) hsum hg k
  have hu : ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc
        ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    calc
      ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  have hvw : ‖V w‖ ≤ R := by
    calc
      ‖V w‖ ≤ ‖V‖ * ‖w‖ := V.le_opNorm _
      _ ≤ R * 1 := mul_le_mul hV hw (norm_nonneg _) hR
      _ = R := by ring
  have hlam : |(B q) w| ≤ β * ρ := by
    calc
      |(B q) w| = ‖(B q) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by
        simpa [mul_one] using
          (logit_norm_le B q w β ρ 1 hβ hρ (by norm_num) hB hq hw)
  have hcross : |(B v) w| ≤ β := by
    calc
      |(B v) w| = ‖(B v) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β := by
        simpa using (logit_norm_le B v w β 1 1 hβ (by norm_num) (by norm_num)
          hB hv hw)
  have hDq : ‖deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ ≤
      2 * R * β * ρ ^ 2 := output_query_deriv_norm_le B V q v x
        R β ρ hR hβ hρ hV hB hv hx
  have hbracket : ‖V w + (B q) w • (V (x k) - output B V q x)‖ ≤ R * c := by
    calc
      _ ≤ ‖V w‖ + ‖(B q) w • (V (x k) - output B V q x)‖ := norm_add_le _ _
      _ = ‖V w‖ + |(B q) w| * ‖V (x k) - output B V q x‖ := by
        rw [norm_smul, Real.norm_eq_abs]
      _ ≤ R + (β * ρ) * (2 * R * ρ) := add_le_add hvw (mul_le_mul hlam hu
        (norm_nonneg _) (by positivity))
      _ = R * c := by dsimp [c]; ring
  have hform := output_query_key_mixed_deriv B V q v x k w
  have hbound₁ : α * |δ| * ‖V w + (B q) w •
      (V (x k) - output B V q x)‖ ≤ α * (2 * β * ρ) * (R * c) := by
    calc
      _ ≤ α * (2 * β * ρ) * ‖V w + (B q) w •
          (V (x k) - output B V q x)‖ := by
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hδ hα) (norm_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left hbracket
        (mul_nonneg hα (by positivity))
  have hbound₂ : α * |(B q) w| * ‖deriv
      (fun t : ℝ => output B V (q + t • v) x) 0‖ ≤
      α * (β * ρ) * (2 * R * β * ρ ^ 2) := by
    calc
      _ ≤ α * (β * ρ) * ‖deriv
          (fun t : ℝ => output B V (q + t • v) x) 0‖ := by
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hlam hα) (norm_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left hDq
        (mul_nonneg hα (by positivity))
  have hbound₃ : α * |(B v) w| * ‖V (x k) - output B V q x‖ ≤
      α * β * (2 * R * ρ) := by
    calc
      _ ≤ α * β * ‖V (x k) - output B V q x‖ := by
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hcross hα) (norm_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left hu (mul_nonneg hα hβ)
  rw [hform]
  have htriangle :
      ‖(α * δ) • (V w + (B q) w • (V (x k) - output B V q x)) -
        (α * (B q) w) • deriv (fun t : ℝ => output B V (q + t • v) x) 0 +
        (α * (B v) w) • (V (x k) - output B V q x)‖ ≤
      α * |δ| * ‖V w + (B q) w • (V (x k) - output B V q x)‖ +
      α * |(B q) w| * ‖deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ +
      α * |(B v) w| * ‖V (x k) - output B V q x‖ := by
    calc
      _ ≤ ‖(α * δ) • (V w + (B q) w • (V (x k) - output B V q x)) -
          (α * (B q) w) • deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ +
          ‖(α * (B v) w) • (V (x k) - output B V q x)‖ := norm_add_le _ _
      _ ≤ ‖(α * δ) • (V w + (B q) w • (V (x k) - output B V q x))‖ +
          ‖(α * (B q) w) • deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ +
          ‖(α * (B v) w) • (V (x k) - output B V q x)‖ := by
        exact add_le_add (norm_sub_le _ _) le_rfl
      _ = _ := by
        rw [norm_smul, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
          Real.norm_eq_abs, abs_mul, abs_mul, abs_mul, abs_of_nonneg hα]
  calc
    _ ≤ _ := htriangle
    _ ≤ α * (2 * β * ρ) * (R * c) +
        α * (β * ρ) * (2 * R * β * ρ ^ 2) + α * β * (2 * R * ρ) :=
      add_le_add (add_le_add hbound₁ hbound₂) hbound₃
    _ ≤ 4 * R * β * ρ * c * α := by
      have hc : c + β * ρ ^ 2 + 1 ≤ 2 * c := by
        dsimp [c]
        nlinarith [mul_nonneg hβ (sq_nonneg ρ)]
      calc
        _ = α * (2 * R * β * ρ * (c + β * ρ ^ 2 + 1)) := by ring
        _ = (α * (2 * R * β * ρ)) * (c + β * ρ ^ 2 + 1) := by ring
        _ ≤ (α * (2 * R * β * ρ)) * (2 * c) :=
          mul_le_mul_of_nonneg_left hc (mul_nonneg hα (by positivity))
        _ = α * (4 * R * β * ρ * c) := by ring
        _ = _ := by ring

/-- Norm estimate (D4) for one query/key mixed block. -/
theorem output_query_key_mixed_deriv_norm_le_general (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w : E) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hx : ∀ j, ‖x j‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => deriv (fun s : ℝ => output B V (q + t • v)
      (Function.update x k (x k + s • w))) 0) 0‖ ≤
      4 * R * β * ρ * (1 + 2 * β * ρ ^ 2) * weight B q x k * ‖v‖ * ‖w‖ := by
  let α := weight B q x k
  let g : ι → ℝ := fun j => (B v) (x j)
  let μ := ∑ j : ι, weight B q x j * g j
  let δ := g k - μ
  let c := 1 + 2 * β * ρ ^ 2
  have hα : 0 ≤ α := le_of_lt (weight_pos B q x k)
  have hsum : (∑ j : ι, weight B q x j) = 1 := sum_weight_eq_one B q x
  have hg (j : ι) : |g j| ≤ β * ‖v‖ * ρ := by
    have h := logit_norm_le B v (x j) β ‖v‖ ρ hβ (norm_nonneg _) hρ hB le_rfl (hx j)
    calc
      |g j| = ‖(B v) (x j)‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ‖v‖ * ρ := by simpa [g] using h
  have hδ : |δ| ≤ 2 * β * ρ * ‖v‖ := by
    simpa [δ, μ, g, mul_assoc] using
      query_logit_center_abs_le B q v x k β ρ hβ hρ hB hx
  have hu : ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc
        ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    calc
      ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  have hvw : ‖V w‖ ≤ R * ‖w‖ := by
    calc
      ‖V w‖ ≤ ‖V‖ * ‖w‖ := V.le_opNorm _
      _ ≤ R * ‖w‖ := mul_le_mul hV le_rfl (norm_nonneg _) hR
  have hlam : |(B q) w| ≤ β * ρ * ‖w‖ := by
    calc
      |(B q) w| = ‖(B q) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ * ‖w‖ := by
        exact logit_norm_le B q w β ρ ‖w‖ hβ hρ (norm_nonneg _) hB hq le_rfl
  have hcross : |(B v) w| ≤ β * ‖v‖ * ‖w‖ := by
    calc
      |(B v) w| = ‖(B v) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ‖v‖ * ‖w‖ := logit_norm_le B v w β ‖v‖ ‖w‖
        hβ (norm_nonneg _) (norm_nonneg _) hB le_rfl le_rfl
  have hDq : ‖deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ ≤
      2 * R * β * ρ ^ 2 * ‖v‖ := output_query_deriv_norm_le_general B V q v x
        R β ρ hR hβ hρ hV hB hx
  have hbracket : ‖V w + (B q) w • (V (x k) - output B V q x)‖ ≤ R * c * ‖w‖ := by
    calc
      _ ≤ ‖V w‖ + ‖(B q) w • (V (x k) - output B V q x)‖ := norm_add_le _ _
      _ = ‖V w‖ + |(B q) w| * ‖V (x k) - output B V q x‖ := by
        rw [norm_smul, Real.norm_eq_abs]
      _ ≤ R * ‖w‖ + (β * ρ * ‖w‖) * (2 * R * ρ) := add_le_add hvw (mul_le_mul hlam hu
        (norm_nonneg _) (by positivity))
      _ = R * c * ‖w‖ := by dsimp [c]; ring
  have hform := output_query_key_mixed_deriv B V q v x k w
  have hbound₁ : α * |δ| * ‖V w + (B q) w •
      (V (x k) - output B V q x)‖ ≤ α * (2 * β * ρ * ‖v‖) * (R * c * ‖w‖) := by
    calc
      _ ≤ α * (2 * β * ρ * ‖v‖) * ‖V w + (B q) w •
          (V (x k) - output B V q x)‖ := by
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hδ hα) (norm_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left hbracket
        (mul_nonneg hα (by positivity))
  have hbound₂ : α * |(B q) w| * ‖deriv
      (fun t : ℝ => output B V (q + t • v) x) 0‖ ≤
      α * (β * ρ * ‖w‖) * (2 * R * β * ρ ^ 2 * ‖v‖) := by
    calc
      _ ≤ α * (β * ρ * ‖w‖) * ‖deriv
          (fun t : ℝ => output B V (q + t • v) x) 0‖ := by
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hlam hα) (norm_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left hDq
        (mul_nonneg hα (by positivity))
  have hbound₃ : α * |(B v) w| * ‖V (x k) - output B V q x‖ ≤
      α * (β * ‖v‖ * ‖w‖) * (2 * R * ρ) := by
    calc
      _ ≤ α * (β * ‖v‖ * ‖w‖) * ‖V (x k) - output B V q x‖ := by
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hcross hα) (norm_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left hu
        (mul_nonneg hα (mul_nonneg
          (mul_nonneg hβ (norm_nonneg v)) (norm_nonneg w)))
  rw [hform]
  have htriangle :
      ‖(α * δ) • (V w + (B q) w • (V (x k) - output B V q x)) -
        (α * (B q) w) • deriv (fun t : ℝ => output B V (q + t • v) x) 0 +
        (α * (B v) w) • (V (x k) - output B V q x)‖ ≤
      α * |δ| * ‖V w + (B q) w • (V (x k) - output B V q x)‖ +
      α * |(B q) w| * ‖deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ +
      α * |(B v) w| * ‖V (x k) - output B V q x‖ := by
    calc
      _ ≤ ‖(α * δ) • (V w + (B q) w • (V (x k) - output B V q x)) -
          (α * (B q) w) • deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ +
          ‖(α * (B v) w) • (V (x k) - output B V q x)‖ := norm_add_le _ _
      _ ≤ ‖(α * δ) • (V w + (B q) w • (V (x k) - output B V q x))‖ +
          ‖(α * (B q) w) • deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ +
          ‖(α * (B v) w) • (V (x k) - output B V q x)‖ := by
        exact add_le_add (norm_sub_le _ _) le_rfl
      _ = _ := by
        rw [norm_smul, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
          Real.norm_eq_abs, abs_mul, abs_mul, abs_mul, abs_of_nonneg hα]
  calc
    _ ≤ _ := htriangle
    _ ≤ α * (2 * β * ρ * ‖v‖) * (R * c * ‖w‖) +
        α * (β * ρ * ‖w‖) * (2 * R * β * ρ ^ 2 * ‖v‖) +
        α * (β * ‖v‖ * ‖w‖) * (2 * R * ρ) :=
      add_le_add (add_le_add hbound₁ hbound₂) hbound₃
    _ ≤ 4 * R * β * ρ * c * α * ‖v‖ * ‖w‖ := by
      have hc : c + β * ρ ^ 2 + 1 ≤ 2 * c := by
        dsimp [c]
        nlinarith [mul_nonneg hβ (sq_nonneg ρ)]
      have hn : 0 ≤ α * (2 * R * β * ρ * ‖v‖ * ‖w‖) := by positivity
      calc
        _ = (α * (2 * R * β * ρ * ‖v‖ * ‖w‖)) *
            (c + β * ρ ^ 2 + 1) := by ring
        _ ≤ (α * (2 * R * β * ρ * ‖v‖ * ‖w‖)) * (2 * c) :=
          mul_le_mul_of_nonneg_left hc hn
        _ = 4 * R * β * ρ * c * α * ‖v‖ * ‖w‖ := by ring


/-- Norm estimate (D2) from the paper. The query and all key states have
norm at most `ρ`, while the key perturbation is a unit direction. -/
theorem output_key_deriv_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q : E) (x : ι → E) [DecidableEq ι]
    (k : ι) (w : E) (R β ρ : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ)
    (hw : ‖w‖ ≤ 1) (hx : ∀ j, ‖x j‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => output B V q
      (Function.update x k (x k + t • w))) 0‖ ≤
      R * (1 + 2 * β * ρ ^ 2) * weight B q x k := by
  rw [output_key_deriv]
  have hvw : ‖V w‖ ≤ R := by
    calc
      ‖V w‖ ≤ ‖V‖ * ‖w‖ := V.le_opNorm _
      _ ≤ R * 1 := mul_le_mul hV hw (norm_nonneg _) hR
      _ = R := by ring
  have hcenter : ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc
        ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    calc
      ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  have hlam : |(B q) w| ≤ β * ρ := by
    calc
      |(B q) w| = ‖(B q) w‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by
        simpa [mul_one] using
          (logit_norm_le B q w β ρ 1 hβ hρ (by norm_num) hB hq hw)
  have hinside :
      ‖V w + (B q) w • (V (x k) - output B V q x)‖ ≤
        R + (β * ρ) * (2 * R * ρ) := by
    calc
      _ ≤ ‖V w‖ + ‖(B q) w • (V (x k) - output B V q x)‖ := norm_add_le _ _
      _ = ‖V w‖ + |(B q) w| * ‖V (x k) - output B V q x‖ := by
        rw [norm_smul, Real.norm_eq_abs]
      _ ≤ R + (β * ρ) * (2 * R * ρ) := by
        apply add_le_add hvw
        exact mul_le_mul hlam hcenter (norm_nonneg _) (by positivity)
  have hweight : 0 < weight B q x k := weight_pos B q x k
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hweight]
  calc
    weight B q x k *
        ‖V w + (B q) w • (V (x k) - output B V q x)‖ ≤
      weight B q x k * (R + (β * ρ) * (2 * R * ρ)) :=
        mul_le_mul_of_nonneg_left hinside (le_of_lt hweight)
    _ = R * (1 + 2 * β * ρ ^ 2) * weight B q x k := by ring


end AttentionHead

end
