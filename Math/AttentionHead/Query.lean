/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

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
# Query derivatives and bounds

Centered query derivative formulas, mixed query derivatives, and their norm
estimates.
-/

public section

noncomputable section

namespace AttentionHead

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {ι : Type*} [Fintype ι] [Nonempty ι]

omit [Nonempty ι] in
/-- Algebraic identity converting the centered softmax covariance into the
usual `Σ αₖ gₖ (uₖ - o)` form. -/
theorem centered_weighted_sum_eq_covariance (α g : ι → ℝ) (u : ι → E) :
    ∑ j : ι, (α j * (g j - ∑ m : ι, α m * g m)) • u j =
      ∑ j : ι, (α j * g j) • (u j - ∑ m : ι, α m • u m) := by
  let μ : ℝ := ∑ m : ι, α m * g m
  have hfactor :
      (∑ j : ι, (α j * μ) • u j) = μ • (∑ j : ι, α j • u j) := by
    calc
      _ = ∑ j : ι, μ • (α j • u j) := by
        apply Finset.sum_congr rfl
        intro j hj
        calc
          (α j * μ) • u j = (μ * α j) • u j := by rw [mul_comm]
          _ = μ • (α j • u j) := by rw [mul_smul]
      _ = μ • (∑ j : ι, α j • u j) := by rw [← Finset.smul_sum]
  have hcenter :
      (∑ j : ι, (α j * (g j - μ)) • u j) =
        (∑ j : ι, (α j * g j) • u j) - μ • (∑ j : ι, α j • u j) := by
    calc
      _ = ∑ j : ι, ((α j * g j) • u j - (α j * μ) • u j) := by
        apply Finset.sum_congr rfl
        intro j hj
        simp [mul_sub, sub_smul]
      _ = (∑ j : ι, (α j * g j) • u j) -
          (∑ j : ι, (α j * μ) • u j) := by
        simp only [Finset.sum_sub_distrib]
      _ = (∑ j : ι, (α j * g j) • u j) -
          μ • (∑ j : ι, α j • u j) := by rw [hfactor]
  have hcov :
      (∑ j : ι, (α j * g j) • (u j - ∑ m : ι, α m • u m)) =
        (∑ j : ι, (α j * g j) • u j) - μ • (∑ m : ι, α m • u m) := by
    calc
      _ = ∑ j : ι,
          ((α j * g j) • u j - (α j * g j) • (∑ m : ι, α m • u m)) := by
        apply Finset.sum_congr rfl
        intro j hj
        rw [smul_sub]
      _ = (∑ j : ι, (α j * g j) • u j) -
          (∑ j : ι, (α j * g j) • (∑ m : ι, α m • u m)) := by
        simp only [Finset.sum_sub_distrib]
      _ = (∑ j : ι, (α j * g j) • u j) -
          μ • (∑ m : ι, α m • u m) := by
        rw [Finset.sum_smul]
  rw [show (∑ j : ι, (α j * (g j - ∑ m : ι, α m * g m)) • u j) =
      ∑ j : ι, (α j * (g j - μ)) • u j by simp [μ], hcenter, hcov]

omit [Nonempty ι] in
/-- For probability weights, the raw and centered forms of the scalar
weighted covariance agree. -/
theorem weighted_covariance_centering_identity (α g g' : ι → ℝ)
    (hsum : ∑ j : ι, α j = 1) :
    (∑ j : ι, α j * (g' j - ∑ m : ι, α m * g' m) * g j) =
      ∑ j : ι, α j * (g j - ∑ m : ι, α m * g m) *
        (g' j - ∑ m : ι, α m * g' m) := by
  let μ : ℝ := ∑ m : ι, α m * g m
  let μ' : ℝ := ∑ m : ι, α m * g' m
  have hcenter : ∑ j : ι, α j * (g j - μ) = 0 := by
    calc
      _ = (∑ j : ι, α j * g j) - (∑ j : ι, α j) * μ := by
        calc
          _ = ∑ j : ι, (α j * g j - α j * μ) := by
            apply Finset.sum_congr rfl
            intro j hj
            ring
          _ = _ := by rw [Finset.sum_sub_distrib, Finset.sum_mul]
      _ = 0 := by rw [hsum]; simp [μ]
  have hraw := centered_weighted_sum_eq_covariance α g' (fun j => g j)
  have hctr := centered_weighted_sum_eq_covariance α g'
    (fun j => g j - μ)
  have hraw' :
      (∑ j : ι, α j * (g' j - μ') * g j) =
        ∑ j : ι, (α j * g' j) * (g j - μ) := by
    simpa [μ, μ', smul_eq_mul, mul_assoc] using hraw
  have hctr' :
      (∑ j : ι, α j * (g' j - μ') * (g j - μ)) =
        ∑ j : ι, (α j * g' j) * ((g j - μ) - ∑ m : ι, α m * (g m - μ)) := by
    simpa [μ', smul_eq_mul, mul_assoc] using hctr
  have hctr'' := hctr'
  simp only [hcenter, sub_zero] at hctr''
  calc
    _ = ∑ j : ι, α j * (g' j - μ') * g j := by simp [μ']
    _ = ∑ j : ι, (α j * g' j) * (g j - μ) := hraw'
    _ = ∑ j : ι, α j * (g' j - μ') * (g j - μ) := by
      exact hctr''.symm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro j hj
      ring

omit [Nonempty ι] in
/-- The weighted sum of scalar deviations from the weighted mean is zero
when the weights sum to one. -/
theorem weighted_centered_scalar_sum_eq_zero (α g : ι → ℝ)
    (hsum : ∑ j : ι, α j = 1) :
    ∑ j : ι, α j * (g j - ∑ m : ι, α m * g m) = 0 := by
  let μ : ℝ := ∑ m : ι, α m * g m
  calc
    ∑ j : ι, α j * (g j - μ) =
        ∑ j : ι, (α j * g j - α j * μ) := by
      apply Finset.sum_congr rfl
      intro j hj
      ring
    _ = (∑ j : ι, α j * g j) - (∑ j : ι, α j * μ) := by
      rw [Finset.sum_sub_distrib]
    _ = μ - (∑ j : ι, α j) * μ := by
      simp [μ, Finset.sum_mul]
    _ = 0 := by rw [hsum]; ring

omit [Nonempty ι] in
/-- The weighted mean of centered vectors is zero when the weights sum to
one. -/
theorem weighted_centered_vector_sum_eq_zero (α : ι → ℝ) (u : ι → E)
    (hsum : ∑ j : ι, α j = 1) :
    ∑ j : ι, α j • (u j - ∑ m : ι, α m • u m) = 0 := by
  calc
    ∑ j : ι, α j • (u j - ∑ m : ι, α m • u m) =
        (∑ j : ι, α j • u j) - (∑ j : ι, α j) • (∑ m : ι, α m • u m) := by
      simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul]
    _ = 0 := by rw [hsum]; simp

omit [Nonempty ι] in
/-- Centering one scalar coefficient in a weighted vector sum is equivalent
to subtracting its weighted mean from that coefficient. -/
theorem weighted_centered_coeff_smul_identity (α p g : ι → ℝ)
    (u : ι → E) :
    (∑ k : ι, (α k * p k * g k) • u k) -
        (∑ k : ι, α k * p k) • (∑ k : ι, (α k * g k) • u k) =
      ∑ k : ι, (α k * (p k - ∑ m : ι, α m * p m) * g k) • u k := by
  rw [Finset.smul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k hk
  module

omit [Nonempty ι] in
/-- A weighted mean of scalar coefficients can be factored through the
centered query-direction vector sum. The zero-mean condition on `c` makes
that centered sum equal to its uncentered form. -/
theorem weighted_mean_times_centered_coeff_sum (α p h : ι → ℝ) (c : ι → E)
    (hc : ∑ k : ι, α k • c k = 0) :
    (∑ k : ι, (α k * h k) •
      (∑ m : ι, (α m * (p m - ∑ n : ι, α n * p n)) • c m)) =
      (∑ k : ι, α k * h k) • (∑ m : ι, (α m * p m) • c m) := by
  rw [← Finset.sum_smul]
  congr 1
  have hcenter :
      (∑ m : ι, (α m * (p m - ∑ n : ι, α n * p n)) • c m) =
        (∑ m : ι, (α m * p m) • c m) := by
    have h := weighted_centered_coeff_smul_identity α p (fun _ => 1) c
    simp only [mul_one] at h
    rw [hc, smul_zero, sub_zero] at h
    exact h.symm
  exact hcenter

omit [Nonempty ι] in
/-- Algebraic identity splitting the differentiated query contribution into
its centered query-query term (D3) and the centered query-key/value terms
(D4). The hypotheses are exactly the zero mean of the output deviations and
normalization of the weights. -/
theorem weighted_query_hessian_split_identity (α p g h r : ι → ℝ) (c v : ι → E)
    (hc : ∑ k, α k • c k = 0) :
    (∑ k, ((α k * ((g k + h k) - ∑ m, α m * (g m + h m)) * p k + α k * r k) • c k +
      (α k * p k) • (v k -
        ((∑ m, (α m * g m) • c m) + (∑ m, α m • v m) + (∑ m, (α m * h m) • c m))))) =
    (∑ k, (α k * (p k - ∑ m, α m * p m) * (g k - ∑ m, α m * g m)) • c k) +
      (∑ k, ((α k * (p k - ∑ m, α m * p m)) • (v k + h k • c k) -
        (α k * h k) • (∑ m, (α m * (p m - ∑ n, α n * p n)) • c m) +
        (α k * r k) • c k)) := by
  classical
  let μp : ℝ := ∑ k, α k * p k
  let μg : ℝ := ∑ k, α k * g k
  let μh : ℝ := ∑ k, α k * h k
  have hpg : (∑ k, (α k * p k * g k) • c k) -
      μp • (∑ k, (α k * g k) • c k) =
      ∑ k, (α k * (p k - μp) * g k) • c k := by
    simpa [μp] using weighted_centered_coeff_smul_identity α p g c
  have hph : (∑ k, (α k * p k * h k) • c k) -
      μp • (∑ k, (α k * h k) • c k) =
      ∑ k, (α k * (p k - μp) * h k) • c k := by
    simpa [μp] using weighted_centered_coeff_smul_identity α p h c
  have hpv : (∑ k, (α k * p k) • v k) -
      μp • (∑ k, α k • v k) =
      ∑ k, (α k * (p k - μp)) • v k := by
    simpa [μp] using weighted_centered_coeff_smul_identity α p (fun _ => 1) v
  have hpc : (∑ k, (α k * p k) • c k) =
      ∑ k, (α k * (p k - μp)) • c k := by
    have h := weighted_centered_coeff_smul_identity α p (fun _ => 1) c
    simpa [μp, hc] using h
  have hconst (z : ℝ) (f : ι → ℝ) :
      (∑ k, (f k * z) • c k) = z • (∑ k, f k • c k) := by
    calc
      _ = ∑ k, z • (f k • c k) := by
        apply Finset.sum_congr rfl
        intro k hk
        module
      _ = _ := by rw [Finset.smul_sum]
  have hmean : ∑ k, α k * (g k + h k) = μg + μh := by
    calc
      _ = ∑ k, (α k * g k + α k * h k) := by
        apply Finset.sum_congr rfl
        intro k hk
        ring
      _ = _ := by simp [μg, μh, Finset.sum_add_distrib]
  have hW :
      (∑ k, ((α k * ((g k + h k) - ∑ m, α m * (g m + h m)) * p k + α k * r k) • c k)) =
        (∑ k, (α k * p k * g k) • c k) +
        (∑ k, (α k * p k * h k) • c k) -
        μg • (∑ k, (α k * p k) • c k) -
        μh • (∑ k, (α k * p k) • c k) +
        (∑ k, (α k * r k) • c k) := by
    calc
      _ = ∑ k, ((α k * p k * g k) • c k + (α k * p k * h k) • c k -
          (α k * p k * μg) • c k - (α k * p k * μh) • c k +
          (α k * r k) • c k) := by
        apply Finset.sum_congr rfl
        intro k hk
        rw [hmean]
        module
      _ = _ := by
        simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
        rw [hconst μg (fun k => α k * p k), hconst μh (fun k => α k * p k)]
  have hpg' :
      (∑ k, (α k * p k * g k) • c k) -
        μg • (∑ k, (α k * p k) • c k) -
        μp • (∑ k, (α k * g k) • c k) =
      (∑ k, (α k * (p k - μp) * g k) • c k) -
        μg • (∑ k, (α k * p k) • c k) := by
    calc
      _ = (∑ k, (α k * p k * g k) • c k) -
          μp • (∑ k, (α k * g k) • c k) -
          μg • (∑ k, (α k * p k) • c k) := by abel
      _ = _ := by rw [hpg]
  have hph' :
      (∑ k, (α k * p k * h k) • c k) -
        μh • (∑ k, (α k * p k) • c k) -
        μp • (∑ k, (α k * h k) • c k) =
      (∑ k, (α k * (p k - μp) * h k) • c k) -
        μh • (∑ k, (α k * p k) • c k) := by
    calc
      _ = (∑ k, (α k * p k * h k) • c k) -
          μp • (∑ k, (α k * h k) • c k) -
          μh • (∑ k, (α k * p k) • c k) := by abel
      _ = _ := by rw [hph]
  have hT :
      (∑ k, (α k * p k) • (v k -
        ((∑ m, (α m * g m) • c m) + (∑ m, α m • v m) + (∑ m, (α m * h m) • c m)))) =
        (∑ k, (α k * p k) • v k) -
          μp • ((∑ m, (α m * g m) • c m) + (∑ m, α m • v m) + (∑ m, (α m * h m) • c m)) := by
    simp only [smul_sub, Finset.sum_sub_distrib, Finset.sum_smul, μp]
  simp only [μp, μg, μh] at hpg hph hpv hpc hW hT hpg' hph' ⊢
  let A : E := ∑ k, (α k * p k * g k) • c k
  let Bv : E := ∑ k, (α k * p k * h k) • c k
  let P : E := ∑ k, (α k * p k) • c k
  let G : E := ∑ k, (α k * g k) • c k
  let H : E := ∑ k, (α k * h k) • c k
  let C : E := ∑ k, (α k * p k) • v k
  let U : E := ∑ k, α k • v k
  let Rv : E := ∑ k, (α k * r k) • c k
  have hgroup : A + Bv - μg • P - μh • P + Rv +
      (C - μp • (G + U + H)) =
      (A - μp • G - μg • P) + (Bv - μp • H - μh • P) +
        (C - μp • U) + Rv := by
    dsimp [A, Bv, P, G, H, C, U, Rv]
    module
  have hqq :
      (∑ k, (α k * (p k - μp) * (g k - μg)) • c k) =
      (∑ k, (α k * (p k - μp) * g k) • c k) - μg • P := by
    calc
      _ = ∑ k, ((α k * (p k - μp) * g k) • c k -
          (α k * (p k - μp) * μg) • c k) := by
        apply Finset.sum_congr rfl
        intro k hk
        module
      _ = _ := by
        rw [Finset.sum_sub_distrib, hconst μg (fun k => α k * (p k - μp))]
        congr 1
        dsimp [P]
        rw [hpc]
  have hqkH :
      (∑ k, (α k * (p k - μp) * h k) • c k) - μh • P =
        (∑ k, (α k * (p k - μp) * h k) • c k) -
          (∑ k, (α k * h k) • P) := by
    rw [Finset.sum_smul]
  have hcross :
      (∑ k, (α k * h k) • (∑ m, (α m * (p m - μp)) • c m)) = μh • P := by
    dsimp [P, μh]
    rw [← hpc]
    rw [← Finset.sum_smul]
  have hqqraw :
      (∑ k, (α k * (p k - μp) * (g k - μg)) • c k) =
        (∑ k, (α k * p k * g k) • c k) - μp • G - μg • P := by
    calc
      _ = (∑ k, (α k * (p k - μp) * g k) • c k) - μg • P := by rw [hqq]
      _ = _ := by rw [hpg]
  have hkeyraw :
      (∑ k, (α k * (p k - μp) * h k) • c k) = Bv - μp • H := by
    rw [hph]
  have hvalueraw :
      (∑ k, (α k * (p k - μp)) • v k) = C - μp • U := by
    simpa [μp, C, U] using hpv.symm
  have hkeyraw2 :
      (∑ k, (α k * (p k - μp)) • h k • c k) = Bv - μp • H := by
      convert hkeyraw using 1; apply Finset.sum_congr rfl; intro k hk; module
  rw [Finset.sum_add_distrib, hW, hT]
  simp only [μp, μg, μh] at hpg hph hpv hpc hpg' hph' hqq hqkH
  rw [hgroup]
  simp only [Finset.sum_add_distrib, smul_add]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  simp only [mul_assoc] at hqqraw hkeyraw hvalueraw hcross
  simp only [mul_assoc]
  rw [hqqraw, hkeyraw2, hvalueraw, hcross]
  simp only [A, Bv, P, G, H, C, U, Rv, μp, μg, μh]
  simp only [← mul_assoc]
  abel_nf

/-- Directional derivative of the head output with respect to the query in
the covariance form (D1) used in the paper. -/
theorem output_query_deriv (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v : E) (x : ι → E) :
    deriv (fun t : ℝ => output B V (q + t • v) x) 0 =
      ∑ k : ι, (weight B q x k * (B v) (x k)) •
        (V (x k) - output B V q x) := by
  rw [output_query_deriv_centered]
  exact centered_weighted_sum_eq_covariance (fun k => weight B q x k)
    (fun k => (B v) (x k)) (fun k => V (x k))

/-- Norm estimate (D1) from the paper for a unit query direction. -/
theorem output_query_deriv_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v : E) (x : ι → E)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hv : ‖v‖ ≤ 1)
    (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖deriv (fun t : ℝ => output B V (q + t • v) x) 0‖ ≤
      2 * R * β * ρ ^ 2 := by
  rw [output_query_deriv]
  have hcenter (k : ι) :
      ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc
        ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    calc
      ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  have hlogit (k : ι) : |(B v) (x k)| ≤ β * ρ := by
    calc
      |(B v) (x k)| = ‖(B v) (x k)‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by
        simpa [mul_one] using
          (logit_norm_le B v (x k) β 1 ρ hβ (by norm_num) hρ hB hv (hx k))
  have hweight (k : ι) : 0 ≤ weight B q x k := le_of_lt (weight_pos B q x k)
  have hsum :
      (∑ k : ι, weight B q x k * (β * ρ) * (2 * R * ρ)) =
        2 * R * β * ρ ^ 2 := by
    calc
      _ = (∑ k : ι, weight B q x k) * ((β * ρ) * (2 * R * ρ)) := by
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro k hk
        ring
      _ = 2 * R * β * ρ ^ 2 := by rw [sum_weight_eq_one]; ring
  calc
    ‖∑ k : ι, (weight B q x k * (B v) (x k)) •
        (V (x k) - output B V q x)‖ ≤
        ∑ k : ι, ‖(weight B q x k * (B v) (x k)) •
          (V (x k) - output B V q x)‖ := norm_sum_le _ _
    _ ≤ ∑ k : ι, weight B q x k * (β * ρ) * (2 * R * ρ) := by
      apply Finset.sum_le_sum
      intro k hk
      rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hweight k)]
      calc
        weight B q x k * |(B v) (x k)| *
            ‖V (x k) - output B V q x‖ ≤
          weight B q x k * (β * ρ) * ‖V (x k) - output B V q x‖ := by
            exact mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left (hlogit k) (hweight k)) (norm_nonneg _)
        _ ≤ weight B q x k * (β * ρ) * (2 * R * ρ) := by
            apply mul_le_mul_of_nonneg_left (hcenter k)
            exact mul_nonneg (hweight k) (mul_nonneg hβ hρ)
    _ = 2 * R * β * ρ ^ 2 := hsum

omit [Nonempty ι] in
/-- Norm bound for the right-hand side of the paper's (D3) formula. -/
theorem query_hessian_formula_norm_le (α g g' : ι → ℝ) (u : ι → E) (o : E)
    (R β ρ : ℝ) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hα : ∀ k, 0 ≤ α k) (hsum : ∑ k : ι, α k = 1)
    (hg : ∀ k, |g k| ≤ 2 * β * ρ) (hg' : ∀ k, |g' k| ≤ 2 * β * ρ)
    (hu : ∀ k, ‖u k - o‖ ≤ 2 * R * ρ) :
    ‖∑ k : ι, (α k * g k * g' k) • (u k - o)‖ ≤
      8 * R * β ^ 2 * ρ ^ 3 := by
  have hsumBound :
      (∑ k : ι, α k * (2 * β * ρ) * (2 * β * ρ) * (2 * R * ρ)) =
        8 * R * β ^ 2 * ρ ^ 3 := by
    calc
      _ = (∑ k : ι, α k) * ((2 * β * ρ) * (2 * β * ρ) * (2 * R * ρ)) := by
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro k hk
        ring
      _ = 8 * R * β ^ 2 * ρ ^ 3 := by rw [hsum]; ring
  calc
    _ ≤ ∑ k : ι, ‖(α k * g k * g' k) • (u k - o)‖ := norm_sum_le _ _
    _ ≤ ∑ k : ι, α k * (2 * β * ρ) * (2 * β * ρ) * (2 * R * ρ) := by
      apply Finset.sum_le_sum
      intro k hk
      simp only [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hα k)]
      calc
        α k * |g k| * |g' k| * ‖u k - o‖ ≤
          α k * (2 * β * ρ) * |g' k| * ‖u k - o‖ := by
            calc
              _ = (α k * |g k|) * (|g' k| * ‖u k - o‖) := by ring
              _ ≤ (α k * (2 * β * ρ)) * (|g' k| * ‖u k - o‖) :=
                mul_le_mul_of_nonneg_right
                  (mul_le_mul_of_nonneg_left (hg k) (hα k))
                  (mul_nonneg (abs_nonneg _) (norm_nonneg _))
              _ = _ := by ring
        _ ≤ α k * (2 * β * ρ) * (2 * β * ρ) * ‖u k - o‖ := by
          calc
            _ = (α k * (2 * β * ρ) * |g' k|) * ‖u k - o‖ := by ring
            _ ≤ (α k * (2 * β * ρ) * (2 * β * ρ)) * ‖u k - o‖ :=
              mul_le_mul_of_nonneg_right
                (mul_le_mul_of_nonneg_left (hg' k)
                  (mul_nonneg (hα k) (by positivity))) (norm_nonneg _)
            _ = _ := by ring
        _ ≤ α k * (2 * β * ρ) * (2 * β * ρ) * (2 * R * ρ) := by
          apply mul_le_mul_of_nonneg_left (hu k)
          exact mul_nonneg
            (mul_nonneg (hα k) (by positivity)) (by positivity)
    _ = 8 * R * β ^ 2 * ρ ^ 3 := hsumBound

omit [Nonempty ι] in
/-- A probability-weighted average preserves a uniform absolute bound. -/
theorem weighted_mean_abs_le (α g : ι → ℝ) (c : ℝ)
    (hα : ∀ k, 0 ≤ α k) (hsum : ∑ k : ι, α k = 1)
    (hg : ∀ k, |g k| ≤ c) :
    |∑ k : ι, α k * g k| ≤ c := by
  apply abs_le.mpr
  constructor
  · calc
      -c ≤ ∑ k : ι, α k * (-c) := by
        rw [← Finset.sum_mul, hsum]
        simp
      _ ≤ ∑ k : ι, α k * g k := by
        apply Finset.sum_le_sum
        intro k hk
        exact mul_le_mul_of_nonneg_left (neg_le_of_abs_le (hg k)) (hα k)
  · calc
      ∑ k : ι, α k * g k ≤ ∑ k : ι, α k * c := by
        apply Finset.sum_le_sum
        intro k hk
        exact mul_le_mul_of_nonneg_left (le_trans (le_abs_self _) (hg k)) (hα k)
      _ = c := by rw [← Finset.sum_mul, hsum]; ring

omit [Nonempty ι] in
/-- Centering a uniformly bounded scalar family increases its bound by at
most a factor of two. -/
theorem weighted_center_abs_le (α g : ι → ℝ) (c : ℝ)
    (hα : ∀ k, 0 ≤ α k) (hsum : ∑ k : ι, α k = 1)
    (hg : ∀ k, |g k| ≤ c) (k : ι) :
    |g k - ∑ j : ι, α j * g j| ≤ 2 * c := by
  have hm := weighted_mean_abs_le α g c hα hsum hg
  have hk := hg k
  apply abs_le.mpr
  constructor <;> nlinarith [abs_le.mp hk, abs_le.mp hm]

/-- A query logit and its softmax-weighted mean differ by at most twice the
operator-norm bound, with the exact size of an arbitrary direction retained. -/
theorem query_logit_center_abs_le (B : BilinearLogit (E := E))
    (q v : E) (x : ι → E) (k : ι) (β ρ : ℝ)
    (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hB : ‖B‖ ≤ β)
    (hx : ∀ m, ‖x m‖ ≤ ρ) :
    |(B v) (x k) - ∑ m : ι, weight B q x m * (B v) (x m)| ≤
      2 * β * ρ * ‖v‖ := by
  have hsum : ∑ m : ι, weight B q x m = 1 := sum_weight_eq_one B q x
  have hweight (m : ι) : 0 ≤ weight B q x m :=
    le_of_lt (weight_pos B q x m)
  have hlogit (m : ι) : |(B v) (x m)| ≤ β * ‖v‖ * ρ := by
    calc
      |(B v) (x m)| = ‖(B v) (x m)‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ‖v‖ * ρ := by
        exact logit_norm_le B v (x m) β ‖v‖ ρ hβ (norm_nonneg _) hρ
          hB le_rfl (hx m)
  calc
    _ ≤ 2 * (β * ‖v‖ * ρ) := weighted_center_abs_le
      (fun m => weight B q x m) (fun m => (B v) (x m))
      (β * ‖v‖ * ρ) hweight hsum hlogit k
    _ = 2 * β * ρ * ‖v‖ := by ring

omit [Nonempty ι] in
/-- General form of the centered covariance estimate, retaining separate
bounds for its two scalar directions. -/
theorem query_hessian_formula_norm_le_general (α g g' : ι → ℝ)
    (u : ι → E) (o : E) (R ρ C C' : ℝ)
    (hC : 0 ≤ C) (hC' : 0 ≤ C')
    (hα : ∀ k, 0 ≤ α k) (hsum : ∑ k : ι, α k = 1)
    (hg : ∀ k, |g k| ≤ C) (hg' : ∀ k, |g' k| ≤ C')
    (hu : ∀ k, ‖u k - o‖ ≤ 2 * R * ρ) :
    ‖∑ k : ι, (α k * g k * g' k) • (u k - o)‖ ≤
      2 * R * ρ * C * C' := by
  have hsumBound :
      (∑ k : ι, α k * C * C' * (2 * R * ρ)) = 2 * R * ρ * C * C' := by
    calc
      _ = (∑ k : ι, α k) * (C * C' * (2 * R * ρ)) := by
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro k hk
        ring
      _ = 2 * R * ρ * C * C' := by rw [hsum]; ring
  calc
    _ ≤ ∑ k : ι, ‖(α k * g k * g' k) • (u k - o)‖ := norm_sum_le _ _
    _ ≤ ∑ k : ι, α k * C * C' * (2 * R * ρ) := by
      apply Finset.sum_le_sum
      intro k hk
      simp only [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hα k)]
      calc
        α k * |g k| * |g' k| * ‖u k - o‖ ≤
            α k * C * |g' k| * ‖u k - o‖ := by
          calc
            _ = (α k * |g k|) * (|g' k| * ‖u k - o‖) := by ring
            _ ≤ (α k * C) * (|g' k| * ‖u k - o‖) :=
              mul_le_mul_of_nonneg_right
                (mul_le_mul_of_nonneg_left (hg k) (hα k))
                (mul_nonneg (abs_nonneg _) (norm_nonneg _))
            _ = _ := by ring
        _ ≤ α k * C * C' * ‖u k - o‖ := by
          calc
            _ = (α k * C * |g' k|) * ‖u k - o‖ := by ring
            _ ≤ (α k * C * C') * ‖u k - o‖ :=
              mul_le_mul_of_nonneg_right
                (mul_le_mul_of_nonneg_left (hg' k) (mul_nonneg (hα k) hC))
                (norm_nonneg _)
            _ = _ := by ring
        _ ≤ α k * C * C' * (2 * R * ρ) := by
          apply mul_le_mul_of_nonneg_left (hu k)
          exact mul_nonneg (mul_nonneg (hα k) hC) hC'
    _ = 2 * R * ρ * C * C' := hsumBound

/-- The right-hand side of the paper's (D3) formula has the claimed norm
bound for an actual attention head. -/
theorem output_query_hessian_rhs_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v v' : E) (x : ι → E)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β) (hv : ‖v‖ ≤ 1) (hv' : ‖v'‖ ≤ 1)
    (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖∑ k : ι,
      (weight B q x k *
        ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j)) *
        ((B v') (x k) - ∑ j : ι, weight B q x j * (B v') (x j))) •
        (V (x k) - output B V q x)‖ ≤ 8 * R * β ^ 2 * ρ ^ 3 := by
  let α : ι → ℝ := fun k => weight B q x k
  let g : ι → ℝ := fun k => (B v) (x k)
  let g' : ι → ℝ := fun k => (B v') (x k)
  let gc : ι → ℝ := fun k => g k - ∑ j : ι, α j * g j
  let gc' : ι → ℝ := fun k => g' k - ∑ j : ι, α j * g' j
  have hα : ∀ k, 0 ≤ α k := fun k => le_of_lt (weight_pos B q x k)
  have hsum : ∑ k : ι, α k = 1 := by
    exact sum_weight_eq_one B q x
  have hg (k : ι) : |g k| ≤ β * ρ := by
    have h := logit_norm_le B v (x k) β 1 ρ hβ (by norm_num) hρ hB hv (hx k)
    calc
      |g k| = ‖(B v) (x k)‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by simpa [g, mul_one] using h
  have hg' (k : ι) : |g' k| ≤ β * ρ := by
    have h := logit_norm_le B v' (x k) β 1 ρ hβ (by norm_num) hρ hB hv' (hx k)
    calc
      |g' k| = ‖(B v') (x k)‖ := (Real.norm_eq_abs _).symm
      _ ≤ β * ρ := by simpa [g', mul_one] using h
  have hgc (k : ι) : |gc k| ≤ 2 * β * ρ := by
    simpa [gc, mul_assoc] using weighted_center_abs_le α g (β * ρ) hα hsum hg k
  have hgc' (k : ι) : |gc' k| ≤ 2 * β * ρ := by
    simpa [gc', mul_assoc] using weighted_center_abs_le α g' (β * ρ) hα hsum hg' k
  have hu (k : ι) : ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc
        ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    calc
      ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  simpa [α, gc, gc', g, g'] using
    query_hessian_formula_norm_le α gc gc' (fun k => V (x k))
      (output B V q x) R β ρ hβ hρ hα hsum hgc hgc' hu

/-- Mixed second query derivative of one head. The correction term is the
softmax-weighted covariance in its uncentered form. -/
theorem output_query_mixed_deriv (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v v' : E) (x : ι → E) :
    deriv (fun u : ℝ => deriv (fun t : ℝ =>
      output B V (q + t • v + u • v') x) 0) 0 =
      ∑ k : ι,
        ((weight B q x k *
          ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j)) *
          ((B v') (x k) - ∑ j : ι, weight B q x j * (B v') (x j))) -
          weight B q x k *
            (∑ j : ι, weight B q x j *
              ((B v') (x j) - ∑ m : ι, weight B q x m * (B v') (x m)) *
              (B v) (x j))) • V (x k) := by
  let αPath : ι → ℝ → ℝ := fun k u => weight B (q + u • v') x k
  let μPath : ℝ → ℝ := fun u => ∑ j : ι, αPath j u * (B v) (x j)
  have hfirst : (fun u : ℝ => deriv (fun t : ℝ =>
      output B V (q + t • v + u • v') x) 0) =
      fun u => ∑ k : ι, (αPath k u * ((B v) (x k) - μPath u)) • V (x k) := by
    funext u
    have h := output_query_deriv_centered B V (q + u • v') v x
    simpa [αPath, μPath, add_smul, add_assoc, add_comm, add_left_comm] using h
  rw [hfirst]
  have hα (j : ι) : HasDerivAt (αPath j)
      (weight B q x j *
        ((B v') (x j) - ∑ m : ι, weight B q x m * (B v') (x m))) 0 := by
    have hds : ∀ m, HasDerivAt
        (fun u : ℝ => (B (q + u • v')) (x m)) ((B v') (x m)) 0 := by
      intro m
      exact logit_query_hasDerivAt B q v' x m
    have h := softmaxWeight_deriv
      (fun m u => (B (q + u • v')) (x m)) (fun m => (B v') (x m)) hds j
    simpa [αPath, weight, partition, softmaxWeight] using h
  have hμ : HasDerivAt μPath
      (∑ j : ι, weight B q x j *
        ((B v') (x j) - ∑ m : ι, weight B q x m * (B v') (x m)) *
        (B v) (x j)) 0 := by
    dsimp [μPath]
    apply HasDerivAt.fun_sum (u := Finset.univ)
    intro j hj
    simpa [αPath, mul_assoc] using (hα j).mul_const ((B v) (x j))
  have hfactor (k : ι) : HasDerivAt
      (fun u : ℝ => (B v) (x k) - μPath u)
      (-(∑ j : ι, weight B q x j *
        ((B v') (x j) - ∑ m : ι, weight B q x m * (B v') (x m)) *
        (B v) (x j))) 0 := by
    simpa [sub_eq_add_neg, add_comm] using hμ.const_sub ((B v) (x k))
  have hsum : HasDerivAt
      (fun u : ℝ => ∑ k : ι,
        (αPath k u * ((B v) (x k) - μPath u)) • V (x k))
      (∑ k : ι,
        ((weight B q x k *
          ((B v') (x k) - ∑ j : ι, weight B q x j * (B v') (x j)) *
          ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) -
          weight B q x k *
            (∑ j : ι, weight B q x j *
              ((B v') (x j) - ∑ m : ι, weight B q x m * (B v') (x m)) *
              (B v) (x j))) • V (x k)) 0 := by
    apply HasDerivAt.fun_sum (u := Finset.univ)
    intro k hk
    have hprod := (hα k).mul (hfactor k)
    have hsmul := hprod.smul_const (V (x k))
    simpa [αPath, μPath, sub_eq_add_neg, mul_assoc] using hsmul
  calc
    _ = ∑ k : ι,
        ((weight B q x k *
          ((B v') (x k) - ∑ j : ι, weight B q x j * (B v') (x j)) *
          ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j))) -
          weight B q x k *
            (∑ j : ι, weight B q x j *
              ((B v') (x j) - ∑ m : ι, weight B q x m * (B v') (x m)) *
              (B v) (x j))) • V (x k) := hsum.deriv
    _ = _ := by
      apply Finset.sum_congr rfl
      intro k hk
      congr 1
      ring

/-- The mixed query derivative in the centered covariance form (D3) used in
the paper. -/
theorem output_query_mixed_deriv_centered (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v v' : E) (x : ι → E) :
    deriv (fun u : ℝ => deriv (fun t : ℝ =>
      output B V (q + t • v + u • v') x) 0) 0 =
      ∑ k : ι,
        (weight B q x k *
          ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j)) *
          ((B v') (x k) - ∑ j : ι, weight B q x j * (B v') (x j))) •
          (V (x k) - output B V q x) := by
  rw [output_query_mixed_deriv]
  let α : ι → ℝ := fun k => weight B q x k
  let g : ι → ℝ := fun k => (B v) (x k)
  let g' : ι → ℝ := fun k => (B v') (x k)
  let h : ι → ℝ := fun k =>
    (g k - ∑ j : ι, α j * g j) * (g' k - ∑ j : ι, α j * g' j)
  have hsum : ∑ k : ι, α k = 1 := by
    exact sum_weight_eq_one B q x
  have hcov := weighted_covariance_centering_identity α g g' hsum
  have hcent := centered_weighted_sum_eq_covariance α h (fun k => V (x k))
  have hcov' :
      (∑ j : ι, α j * (g' j - ∑ m : ι, α m * g' m) * g j) =
        ∑ j : ι, α j * h j := by
    calc
      _ = ∑ j : ι, α j *
          (g j - ∑ m : ι, α m * g m) *
          (g' j - ∑ m : ι, α m * g' m) := hcov
      _ = _ := by
        apply Finset.sum_congr rfl
        intro j hj
        simp [h, mul_assoc]
  have hmeanOutput : (∑ k : ι, α k • V (x k)) = output B V q x := by
    rfl
  calc
    _ = ∑ k : ι, (α k * (h k - ∑ j : ι, α j * h j)) • V (x k) := by
      apply Finset.sum_congr rfl
      intro k hk
      have hcoeff :
          (weight B q x k *
            ((B v) (x k) - ∑ j : ι, weight B q x j * (B v) (x j)) *
            ((B v') (x k) - ∑ j : ι, weight B q x j * (B v') (x j)) -
            weight B q x k *
              (∑ j : ι, weight B q x j *
                ((B v') (x j) - ∑ m : ι, weight B q x m * (B v') (x m)) *
                (B v) (x j))) =
          α k * (h k - ∑ j : ι, α j * h j) := by
        rw [show (∑ j : ι, weight B q x j *
              ((B v') (x j) - ∑ m : ι, weight B q x m * (B v') (x m)) *
              (B v) (x j)) = ∑ j : ι, α j * h j by simpa [α, g, g'] using hcov']
        simp [h, α, g, g']
        ring
      exact congrArg (fun c : ℝ => c • V (x k)) hcoeff
    _ = ∑ k : ι, (α k * h k) •
        (V (x k) - ∑ j : ι, α j • V (x j)) := hcent
    _ = ∑ k : ι, (α k * h k) • (V (x k) - output B V q x) := by
      rw [← hmeanOutput]
    _ = _ := by
      apply Finset.sum_congr rfl
      intro k hk
      congr 1
      ring

/-- D3 with arbitrary query directions: the Hessian block is bilinear in
those directions, with its size scaled by both direction norms. -/
theorem output_query_mixed_deriv_norm_le_general (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v v' : E) (x : ι → E)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖deriv (fun u : ℝ => deriv (fun t : ℝ =>
      output B V (q + t • v + u • v') x) 0) 0‖ ≤
      8 * R * β ^ 2 * ρ ^ 3 * ‖v‖ * ‖v'‖ := by
  rw [output_query_mixed_deriv_centered]
  let α : ι → ℝ := fun k => weight B q x k
  let g : ι → ℝ := fun k => (B v) (x k) -
    ∑ m : ι, weight B q x m * (B v) (x m)
  let g' : ι → ℝ := fun k => (B v') (x k) -
    ∑ m : ι, weight B q x m * (B v') (x m)
  have hα (k : ι) : 0 ≤ α k := le_of_lt (weight_pos B q x k)
  have hsum : ∑ k : ι, α k = 1 := by
    exact sum_weight_eq_one B q x
  have hg (k : ι) : |g k| ≤ 2 * β * ρ * ‖v‖ := by
    simpa [g, mul_assoc] using query_logit_center_abs_le B q v x k β ρ
      hβ hρ hB hx
  have hg' (k : ι) : |g' k| ≤ 2 * β * ρ * ‖v'‖ := by
    simpa [g', mul_assoc] using query_logit_center_abs_le B q v' x k β ρ
      hβ hρ hB hx
  have hu (k : ι) : ‖V (x k) - output B V q x‖ ≤ 2 * R * ρ := by
    have hvx : ‖V (x k)‖ ≤ R * ρ := by
      calc ‖V (x k)‖ ≤ ‖V‖ * ‖x k‖ := V.le_opNorm _
        _ ≤ R * ρ := mul_le_mul hV (hx k) (norm_nonneg _) hR
    have hout := output_norm_le B V q x R ρ hR hρ hV hx
    calc ‖V (x k) - output B V q x‖ ≤ ‖V (x k)‖ + ‖output B V q x‖ := norm_sub_le _ _
      _ ≤ R * ρ + R * ρ := add_le_add hvx hout
      _ = 2 * R * ρ := by ring
  have hbound := query_hessian_formula_norm_le_general α g g'
    (fun k => V (x k)) (output B V q x) R ρ
    (2 * β * ρ * ‖v‖) (2 * β * ρ * ‖v'‖)
    (by positivity) (by positivity) hα hsum hg hg' hu
  calc
    _ ≤ 2 * R * ρ * (2 * β * ρ * ‖v‖) * (2 * β * ρ * ‖v'‖) := by
      simpa [α, g, g'] using hbound
    _ = 8 * R * β ^ 2 * ρ ^ 3 * ‖v‖ * ‖v'‖ := by ring


/-- Norm estimate (D3) for the mixed query derivative of one attention head. -/
theorem output_query_mixed_deriv_norm_le (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (q v v' : E) (x : ι → E)
    (R β ρ : ℝ) (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hv : ‖v‖ ≤ 1) (hv' : ‖v'‖ ≤ 1)
    (hx : ∀ k, ‖x k‖ ≤ ρ) :
    ‖deriv (fun u : ℝ => deriv (fun t : ℝ =>
      output B V (q + t • v + u • v') x) 0) 0‖ ≤
      8 * R * β ^ 2 * ρ ^ 3 := by
  rw [output_query_mixed_deriv_centered]
  exact output_query_hessian_rhs_norm_le B V q v v' x
    R β ρ hR hβ hρ hV hB hv hv' hx

end AttentionHead

end
