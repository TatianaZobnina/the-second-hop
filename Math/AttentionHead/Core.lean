/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.Softmax
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Algebra.BigOperators.Field

/-!
# Attention head core

Definitions for bilinear logits, softmax weights, and the output of one
attention head, together with the basic first-derivative formulas.
-/

public section

noncomputable section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Bilinear logit `qᵀ B xₖ`, represented as a continuous bilinear map. -/
abbrev BilinearLogit := E →L[ℝ] E →L[ℝ] ℝ

/-- The unnormalized softmax partition function for a query and a table of
key states. -/
@[expose]
def partition (B : BilinearLogit (E := E)) (q : E) (x : ι → E) : ℝ :=
  ∑ k : ι, Real.exp ((B q) (x k))

/-- The softmax weight assigned to visible position `k`. -/
@[expose]
def weight (B : BilinearLogit (E := E)) (q : E) (x : ι → E) (k : ι) : ℝ :=
  Real.exp ((B q) (x k)) / partition B q x

/-- The output of one attention head with value map `V`. -/
@[expose]
def output (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (q : E) (x : ι → E) : E :=
  ∑ k : ι, weight B q x k • V (x k)

theorem partition_pos (B : BilinearLogit (E := E)) (q : E) (x : ι → E) :
    0 < partition B q x := by
  unfold partition
  apply Finset.sum_pos
  · intro k hk
    exact Real.exp_pos _
  · exact Finset.univ_nonempty

theorem weight_pos (B : BilinearLogit (E := E)) (q : E) (x : ι → E) (k : ι) :
    0 < weight B q x k := by
  unfold weight
  exact div_pos (Real.exp_pos _) (partition_pos B q x)

theorem sum_weight_eq_one (B : BilinearLogit (E := E)) (q : E) (x : ι → E) :
    (∑ k : ι, weight B q x k) = 1 := by
  unfold weight partition
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (partition_pos B q x))

/-- A bilinear logit is bounded by the operator norm of its parameter. -/
theorem logit_norm_le (B : BilinearLogit (E := E)) (v z : E)
    (β η ρ : ℝ) (hβ : 0 ≤ β) (_hη : 0 ≤ η) (hρ : 0 ≤ ρ)
    (hB : ‖B‖ ≤ β) (hv : ‖v‖ ≤ η) (hz : ‖z‖ ≤ ρ) :
    ‖(B v) z‖ ≤ β * η * ρ := by
  calc
    ‖(B v) z‖ ≤ ‖B v‖ * ‖z‖ := (B v).le_opNorm z
    _ ≤ (‖B‖ * ‖v‖) * ρ := by
      gcongr
      exact B.le_opNorm v
    _ ≤ (β * η) * ρ := by gcongr

/-- If the query and all visible states have norm at most `ρ`, then a
softmax weight is at most `exp (2 β ρ²) / |ι|`. This is the uniform-logit
bound for a fixed finite visible set. -/
theorem weight_le_exp_two_mul_sq_div_card
    (B : BilinearLogit (E := E)) (q : E) (x : ι → E) (k : ι)
    (β ρ : ℝ) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hB : ‖B‖ ≤ β) (hq : ‖q‖ ≤ ρ) (hx : ∀ m, ‖x m‖ ≤ ρ) :
    weight B q x k ≤ Real.exp (2 * β * ρ ^ 2) / (Fintype.card ι : ℝ) := by
  let δ : ℝ := β * ρ ^ 2
  have hδ : 0 ≤ δ := by dsimp [δ]; positivity
  have hcard : 0 < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hlogit (m : ι) : |(B q) (x m)| ≤ δ := by
    have h := logit_norm_le B q (x m) β ρ ρ hβ hρ hρ hB hq (hx m)
    rw [Real.norm_eq_abs] at h
    calc
      |(B q) (x m)| ≤ β * ρ * ρ := h
      _ = δ := by dsimp [δ]; ring
  have hlow (m : ι) : Real.exp (-δ) ≤ Real.exp ((B q) (x m)) :=
    Real.exp_le_exp.mpr (by have := (abs_le.mp (hlogit m)).1; linarith)
  have hhigh : Real.exp ((B q) (x k)) ≤ Real.exp δ :=
    Real.exp_le_exp.mpr (by have := (abs_le.mp (hlogit k)).2; linarith)
  have hden : (Fintype.card ι : ℝ) * Real.exp (-δ) ≤ partition B q x := by
    calc
      _ = ∑ m : ι, Real.exp (-δ) := by simp
      _ ≤ ∑ m : ι, Real.exp ((B q) (x m)) :=
        Finset.sum_le_sum fun m _ => hlow m
      _ = partition B q x := rfl
  have hratio : 0 ≤ Real.exp (2 * δ) / (Fintype.card ι : ℝ) :=
    div_nonneg (le_of_lt (Real.exp_pos _)) (le_of_lt hcard)
  rw [weight]
  apply (div_le_iff₀ (partition_pos B q x)).2
  calc
    Real.exp ((B q) (x k)) ≤ Real.exp δ := hhigh
    _ = ((Fintype.card ι : ℝ) * Real.exp (-δ)) *
        (Real.exp (2 * δ) / (Fintype.card ι : ℝ)) := by
          have hc : (Fintype.card ι : ℝ) ≠ 0 := ne_of_gt hcard
          field_simp [hc]
          rw [← Real.exp_add]
          congr 1
          ring
    _ ≤ partition B q x *
        (Real.exp (2 * δ) / (Fintype.card ι : ℝ)) :=
          mul_le_mul_of_nonneg_right hden hratio
  simp [δ, mul_assoc, mul_left_comm, mul_comm]

/-- The value average of one head stays in the same radius ball as the values. -/
theorem output_norm_le (B : BilinearLogit (E := E)) (V : E →L[ℝ] E)
    (q : E) (x : ι → E) (R ρ : ℝ) (hR : 0 ≤ R) (_hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hx : ∀ j, ‖x j‖ ≤ ρ) :
    ‖output B V q x‖ ≤ R * ρ := by
  calc
    ‖output B V q x‖ ≤ ∑ j : ι, ‖weight B q x j • V (x j)‖ := norm_sum_le _ _
    _ = ∑ j : ι, weight B q x j * ‖V (x j)‖ := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (weight_pos B q x j)]
    _ ≤ ∑ j : ι, weight B q x j * (R * ρ) := by
      apply Finset.sum_le_sum
      intro j hj
      apply mul_le_mul_of_nonneg_left _ (le_of_lt (weight_pos B q x j))
      calc
        ‖V (x j)‖ ≤ ‖V‖ * ‖x j‖ := V.le_opNorm (x j)
        _ ≤ R * ‖x j‖ := mul_le_mul_of_nonneg_right hV (norm_nonneg _)
        _ ≤ R * ρ := mul_le_mul_of_nonneg_left (hx j) hR
    _ = R * ρ := by
      rw [← Finset.sum_mul, sum_weight_eq_one]
      ring

omit [Fintype ι] [Nonempty ι] in
/-- The derivative of one logit along a query perturbation `q + t • v`.
This is the first calculus ingredient for (D1). -/
theorem logit_query_deriv (B : BilinearLogit (E := E)) (q v : E)
    (x : ι → E) (k : ι) :
    deriv (fun t : ℝ => (B (q + t • v)) (x k)) 0 = (B v) (x k) := by
  simp [map_add, map_smul]

omit [Fintype ι] [Nonempty ι] in
theorem logit_query_hasDerivAt (B : BilinearLogit (E := E)) (q v : E)
    (x : ι → E) (k : ι) :
    HasDerivAt (fun t : ℝ => (B (q + t • v)) (x k)) ((B v) (x k)) 0 := by
  have h := (hasDerivAt_id (x := (0 : ℝ))).mul_const ((B v) (x k))
  have h' := h.const_add ((B q) (x k))
  simpa [map_add, map_smul] using h'

omit [Fintype ι] [Nonempty ι] in
/-- The derivative of one logit along a key-state perturbation `xₖ + t • w`.
This is the corresponding first calculus ingredient for (D2). -/
theorem logit_key_deriv (B : BilinearLogit (E := E)) (q : E)
    (x : ι → E) [DecidableEq ι] (k : ι) (w : E) :
    deriv (fun t : ℝ => (B q) (Function.update x k (x k + t • w) k)) 0 =
      (B q) w := by
  simp [Function.update_self, map_add, map_smul]

omit [Fintype ι] [Nonempty ι] in
theorem logit_key_hasDerivAt (B : BilinearLogit (E := E)) (q : E)
    (x : ι → E) [DecidableEq ι] (k : ι) (w : E) :
    HasDerivAt (fun t : ℝ =>
      (B q) (Function.update x k (x k + t • w) k)) ((B q) w) 0 := by
  have h := (hasDerivAt_id (x := (0 : ℝ))).mul_const ((B q) w)
  have h' := h.const_add ((B q) (x k))
  simpa [Function.update_self, map_add, map_smul] using h'

/-- The softmax weight derivative induced by perturbing the query. -/
theorem weight_query_deriv (B : BilinearLogit (E := E)) (q v : E)
    (x : ι → E) (k : ι) :
    deriv (fun t : ℝ => weight B (q + t • v) x k) 0 =
      weight B q x k *
        ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j)) := by
  have hds : ∀ j, HasDerivAt (fun t : ℝ => (B (q + t • v)) (x j))
      ((B v) (x j)) 0 := fun j => logit_query_hasDerivAt B q v x j
  have h := softmaxWeight_deriv
    (fun j t => (B (q + t • v)) (x j)) (fun j => (B v) (x j)) hds k
  simpa [weight, partition, softmaxWeight] using h.deriv

/-- Has-derivative form of the directional query derivative of a head. -/
theorem output_query_hasDerivAt_centered (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v : E) (x : ι → E) :
    HasDerivAt (fun t : ℝ => output B V (q + t • v) x)
      (∑ k : ι,
        (weight B q x k *
          ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) •
          V (x k)) 0 := by
  have hds : ∀ j, HasDerivAt (fun t : ℝ => (B (q + t • v)) (x j))
      ((B v) (x j)) 0 := fun j => logit_query_hasDerivAt B q v x j
  have hweight : ∀ k, HasDerivAt (fun t : ℝ => weight B (q + t • v) x k)
      (weight B q x k *
        ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) 0 := by
    intro k
    have h := softmaxWeight_deriv
      (fun j t => (B (q + t • v)) (x j)) (fun j => (B v) (x j)) hds k
    simpa [weight, partition, softmaxWeight] using h
  have hsum : HasDerivAt
      (fun t : ℝ => ∑ k : ι, weight B (q + t • v) x k • V (x k))
      (∑ k : ι,
        (weight B q x k *
          ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) •
          V (x k)) 0 := by
    apply HasDerivAt.fun_sum (u := Finset.univ)
    intro k hk
    exact (hweight k).smul_const (V (x k))
  have hout : HasDerivAt (fun t : ℝ => output B V (q + t • v) x)
      (∑ k : ι,
        (weight B q x k *
          ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) •
          V (x k)) 0 := by
    simpa [output] using hsum
  exact hout

/-- Directional derivative of the head output with respect to the query.
This is the softmax-centering form of (D1). -/
theorem output_query_deriv_centered (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v : E) (x : ι → E) :
    deriv (fun t : ℝ => output B V (q + t • v) x) 0 =
      ∑ k : ι,
        (weight B q x k *
          ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) •
          V (x k) := by
  exact (output_query_hasDerivAt_centered B V q v x).deriv


end AttentionHead

end
