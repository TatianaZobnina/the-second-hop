/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.FourPointBounds

/-!
# Additive layer bookkeeping for mixed differences
-/

public section

noncomputable section

namespace AttentionHead

variable {X Y κ : Type*}
variable [NormedAddCommGroup Y] [NormedSpace ℝ Y]

theorem norm_segment_mix_le {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (x y : E) (u M : ℝ)
    (hu : u ∈ Set.Icc (0 : ℝ) 1) (_hM : 0 ≤ M)
    (hx : ‖x‖ ≤ M) (hy : ‖y‖ ≤ M) :
    ‖(1 - u) • x + u • y‖ ≤ M := by
  have hu0 : 0 ≤ u := hu.1
  have hu1 : 0 ≤ 1 - u := by linarith [hu.2]
  calc
    _ ≤ ‖(1 - u) • x‖ + ‖u • y‖ := norm_add_le _ _
    _ ≤ (1 - u) * M + u * M := by
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
        abs_of_nonneg hu1, abs_of_nonneg hu0]
      exact add_le_add
        (mul_le_mul_of_nonneg_left hx hu1)
        (mul_le_mul_of_nonneg_left hy hu0)
    _ = M := by ring

/-- If both update groups have size at most `μ`, their union has size at most
`2μ`. This is the cardinality conversion used in the paper's layer bounds. -/
theorem group_union_card_le_two_mul {ι : Type*} [DecidableEq ι]
    (S T : Finset ι) (μ : ℕ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ) :
    (S ∪ T).card ≤ 2 * μ := by
  calc
    (S ∪ T).card ≤ S.card + T.card := Finset.card_union_le S T
    _ ≤ μ + μ := Nat.add_le_add hS hT
    _ = 2 * μ := by omega

/-- Real-valued version of the two-group cardinality estimate. -/
theorem group_union_card_real_le_two_mul {ι : Type*} [DecidableEq ι]
    (S T : Finset ι) (μ : ℕ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ) :
    ((S ∪ T).card : ℝ) ≤ 2 * (μ : ℝ) := by
  exact_mod_cast group_union_card_le_two_mul S T μ hS hT

/-- The sum of the two group sizes is also at most `2μ`. -/
theorem group_card_sum_real_le_two_mul {ι : Type*}
    (S T : Finset ι) (μ : ℕ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ) :
    (S.card : ℝ) + T.card ≤ 2 * (μ : ℝ) := by
  have hS' : (S.card : ℝ) ≤ (μ : ℝ) := by exact_mod_cast hS
  have hT' : (T.card : ℝ) ≤ (μ : ℝ) := by exact_mod_cast hT
  calc
    (S.card : ℝ) + T.card ≤ (μ : ℝ) + (μ : ℝ) := add_le_add hS' hT'
    _ = 2 * (μ : ℝ) := by ring

/-- Convert all group-cardinality factors in the one-head estimate to the
paper's `μ = max(|S|, |T|)` convention. -/
theorem two_group_envelope_scalar_bounds {ι : Type*} [DecidableEq ι]
    (S T : Finset ι) (μ : ℕ) (abar O P Q' : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hbar : 0 ≤ abar) (hO : 0 ≤ O) (hP : 0 ≤ P) (hQ' : 0 ≤ Q') :
    ((S ∪ T).card : ℝ) * abar * Q' ≤ 2 * (μ : ℝ) * abar * Q' ∧
    (S.card : ℝ) * abar * O ≤ (μ : ℝ) * abar * O ∧
    (T.card : ℝ) * abar * O ≤ (μ : ℝ) * abar * O ∧
    ((S.card : ℝ) + T.card) * abar * O * P ≤
      2 * (μ : ℝ) * abar * O * P := by
  have hUnion := group_union_card_real_le_two_mul S T μ hS hT
  have hSum := group_card_sum_real_le_two_mul S T μ hS hT
  have hS' : (S.card : ℝ) ≤ (μ : ℝ) := by exact_mod_cast hS
  have hT' : (T.card : ℝ) ≤ (μ : ℝ) := by exact_mod_cast hT
  refine ⟨?_, ?_, ?_, ?_⟩
  · calc
      ((S ∪ T).card : ℝ) * abar * Q' ≤
          (2 * (μ : ℝ)) * abar * Q' := by
            exact mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_right hUnion hbar) hQ'
      _ = 2 * (μ : ℝ) * abar * Q' := by ring
  · exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right hS' hbar) hO
  · exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right hT' hbar) hO
  · calc
      ((S.card : ℝ) + T.card) * abar * O * P ≤
          (2 * (μ : ℝ)) * abar * O * P := by
            exact mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_right
                (mul_le_mul_of_nonneg_right hSum hbar) hO) hP
      _ = 2 * (μ : ℝ) * abar * O * P := by ring

/-- The off-query Hessian polynomial in (H) is bounded by the compact
`10 K (P + μ ᾱ O)^2` term used in the propagation recurrence. -/
theorem two_group_hessian_polynomial_le
    {ι : Type*}
    (S T : Finset ι) (μ : ℕ) (P O abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar) :
    4 * P ^ 2 +
      2 * P * (P + (T.card : ℝ) * abar * O) +
      2 * P * (P + (S.card : ℝ) * abar * O) +
      (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
      (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O) ≤
      10 * (P + (μ : ℝ) * abar * O) ^ 2 := by
  classical
  have hscalar := two_group_envelope_scalar_bounds S T μ abar O P 0
    hS hT hbar hO hP (by norm_num : (0 : ℝ) ≤ 0)
  have hSα := hscalar.2.1
  have hTα := hscalar.2.2.1
  have hsumα := hscalar.2.2.2
  let E : ℝ := P + (μ : ℝ) * abar * O
  have hE0 : 0 ≤ E := by dsimp [E]; positivity
  have hSa : P + (S.card : ℝ) * abar * O ≤ E := by
    dsimp [E]
    nlinarith [hSα]
  have hTa : P + (T.card : ℝ) * abar * O ≤ E := by
    dsimp [E]
    nlinarith [hTα]
  have hCross :
      (P + (S.card : ℝ) * abar * O) *
          (P + (T.card : ℝ) * abar * O) ≤ E * E :=
    mul_le_mul hSa hTa (by positivity) (by positivity)
  have hSterm :
      2 * P * (P + (S.card : ℝ) * abar * O) ≤ 2 * P * E :=
    mul_le_mul_of_nonneg_left hSa (by positivity)
  have hTterm :
      2 * P * (P + (T.card : ℝ) * abar * O) ≤ 2 * P * E :=
    mul_le_mul_of_nonneg_left hTa (by positivity)
  have hsumTerm :
      ((S.card : ℝ) + T.card) * abar * O * P ≤
        2 * (μ : ℝ) * abar * O * P := by
    simpa [mul_assoc, mul_left_comm, mul_comm] using hsumα
  have hμbarO : 0 ≤ (μ : ℝ) * abar * O := by positivity
  have hPμbarO : 0 ≤ P * ((μ : ℝ) * abar * O) := mul_nonneg hP hμbarO
  have hμbarOsq : 0 ≤ ((μ : ℝ) * abar * O) ^ 2 := sq_nonneg _
  nlinarith [hCross, hSterm, hTterm, hsumTerm, hPμbarO, hμbarOsq]

/-- When the query position lies in the first update group (and hence not in
the disjoint second group), the Hessian polynomial is bounded by the compact
`13 K O (P + μ ᾱ O)` term from the propagation argument. -/
theorem two_group_hessian_polynomial_le_group
    {ι : Type*}
    (S T : Finset ι) (μ : ℕ) (P O abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1) :
    4 * O * P +
      2 * O * (P + (T.card : ℝ) * abar * O) +
      2 * P * (P + (S.card : ℝ) * abar * O) +
      (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
      (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O) ≤
      13 * O * (P + (μ : ℝ) * abar * O) := by
  classical
  have hscalar := two_group_envelope_scalar_bounds S T μ abar O P 0
    hS hT hbar hO hP (by norm_num : (0 : ℝ) ≤ 0)
  have hSα := hscalar.2.1
  have hTα := hscalar.2.2.1
  have hsumα := hscalar.2.2.2
  let E : ℝ := P + (μ : ℝ) * abar * O
  have hE0 : 0 ≤ E := by dsimp [E]; positivity
  have hElarge : P ≤ E := by
    dsimp [E]
    have hnonneg : 0 ≤ (μ : ℝ) * abar * O := by positivity
    linarith
  have hEsmall : E ≤ 2 * O := by
    dsimp [E]
    have hsecond := mul_le_mul_of_nonneg_right hsmall hO
    linarith
  have hSa : P + (S.card : ℝ) * abar * O ≤ E := by
    dsimp [E]
    nlinarith [hSα]
  have hTa : P + (T.card : ℝ) * abar * O ≤ E := by
    dsimp [E]
    nlinarith [hTα]
  have hCross :
      (P + (S.card : ℝ) * abar * O) *
          (P + (T.card : ℝ) * abar * O) ≤ E ^ 2 := by
    have h := mul_le_mul hSa hTa (by positivity) (by positivity)
    nlinarith [h]
  have hsumTerm :
      ((S.card : ℝ) + T.card) * abar * O * P ≤
        2 * (μ : ℝ) * abar * O * P := by
    simpa [mul_assoc, mul_left_comm, mul_comm] using hsumα
  have hCab : P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P ≤ E ^ 2 := by
    have hnonneg : 0 ≤ ((μ : ℝ) * abar * O) ^ 2 := sq_nonneg _
    dsimp [E]
    nlinarith [hsumTerm, hnonneg]
  have h4 : 4 * O * P ≤ 4 * O * E :=
    mul_le_mul_of_nonneg_left hElarge (by positivity)
  have h2O :
      2 * O * (P + (T.card : ℝ) * abar * O) ≤ 2 * O * E :=
    mul_le_mul_of_nonneg_left hTa (by positivity)
  have h2P :
      2 * P * (P + (S.card : ℝ) * abar * O) ≤ 2 * O * E := by
    have hmul := mul_le_mul hPO hSa (by positivity) (by positivity)
    nlinarith [hmul]
  have h2E : 2 * E ^ 2 ≤ 4 * O * E := by
    have hmul := mul_le_mul_of_nonneg_right hEsmall hE0
    nlinarith [hmul]
  have hOE : 0 ≤ O * E := mul_nonneg hO hE0
  calc
    _ ≤ 4 * O * E + 2 * O * E + 2 * O * E + 2 * E ^ 2 := by
      have hsum := add_le_add (add_le_add h4 h2O)
        (add_le_add (add_le_add h2P hCab) hCross)
      nlinarith [hsum]
    _ ≤ 12 * O * E := by nlinarith [h2E]
    _ ≤ 13 * O * E := by nlinarith [hOE]

/-- Compact the one-head gradient part away from the changed groups. -/
theorem two_group_gradient_polynomial_le_outside
    {ι : Type*} [DecidableEq ι]
    (S T : Finset ι) (μ : ℕ) (R β ρ Q Q' abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (_hρ : 0 ≤ ρ)
    (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q') (hbar : 0 ≤ abar) :
    2 * R * β * ρ ^ 2 * Q +
      R * (1 + 2 * β * ρ ^ 2) *
        (Q + ((S ∪ T).card : ℝ) * abar * Q') ≤
      2 * R * (1 + 2 * β * ρ ^ 2) *
        (Q + (μ : ℝ) * abar * Q') := by
  have hscalar := two_group_envelope_scalar_bounds S T μ abar 0 0 Q'
    hS hT hbar (by norm_num) (by norm_num) hQ'
  have hUnion := hscalar.1
  have hcoeff :
      2 * R * β * ρ ^ 2 + R * (1 + 2 * β * ρ ^ 2) ≤
        2 * R * (1 + 2 * β * ρ ^ 2) := by
    nlinarith [hR]
  have hRc : 0 ≤ R * (1 + 2 * β * ρ ^ 2) := by positivity
  calc
    _ = (2 * R * β * ρ ^ 2 + R * (1 + 2 * β * ρ ^ 2)) * Q +
        R * (1 + 2 * β * ρ ^ 2) *
          (((S ∪ T).card : ℝ) * abar * Q') := by ring
    _ ≤ 2 * R * (1 + 2 * β * ρ ^ 2) * Q +
        R * (1 + 2 * β * ρ ^ 2) * (2 * (μ : ℝ) * abar * Q') :=
      add_le_add
        (mul_le_mul_of_nonneg_right hcoeff hQ)
        (mul_le_mul_of_nonneg_left hUnion hRc)
    _ = 2 * R * (1 + 2 * β * ρ ^ 2) *
        (Q + (μ : ℝ) * abar * Q') := by ring

/-- Compact the one-head gradient part at a changed query position. The
smallness condition `μ ᾱ ≤ 1` reduces the query and group terms to the
coefficients used in the `Q'` recurrence. -/
theorem two_group_gradient_polynomial_le_group
    {ι : Type*} [DecidableEq ι]
    (S T : Finset ι) (μ : ℕ) (R β ρ Q Q' abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (_hρ : 0 ≤ ρ)
    (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q') (hbar : 0 ≤ abar)
    (hsmall : (μ : ℝ) * abar ≤ 1) :
    2 * R * β * ρ ^ 2 * Q' +
      R * (1 + 2 * β * ρ ^ 2) *
        (Q + ((S ∪ T).card : ℝ) * abar * Q') ≤
      4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q := by
  have hscalar := two_group_envelope_scalar_bounds S T μ abar 0 0 Q'
    hS hT hbar (by norm_num) (by norm_num) hQ'
  have hUnion := hscalar.1
  have hx : β * ρ ^ 2 ≤ 1 + 2 * β * ρ ^ 2 := by
    nlinarith [mul_nonneg hβ (sq_nonneg ρ)]
  have hx' : 2 * R * β * ρ ^ 2 ≤
      2 * R * (1 + 2 * β * ρ ^ 2) := by
    calc
      2 * R * β * ρ ^ 2 = (2 * R) * (β * ρ ^ 2) := by ring
      _ ≤ (2 * R) * (1 + 2 * β * ρ ^ 2) :=
        mul_le_mul_of_nonneg_left hx (by positivity)
      _ = 2 * R * (1 + 2 * β * ρ ^ 2) := by ring
  have hQquery :
      2 * R * β * ρ ^ 2 * Q' ≤
        2 * R * (1 + 2 * β * ρ ^ 2) * Q' :=
    mul_le_mul_of_nonneg_right hx' hQ'
  have hQunion :
      R * (1 + 2 * β * ρ ^ 2) *
          (((S ∪ T).card : ℝ) * abar * Q') ≤
        2 * R * (1 + 2 * β * ρ ^ 2) * Q' := by
    calc
      _ ≤ R * (1 + 2 * β * ρ ^ 2) *
          (2 * (μ : ℝ) * abar * Q') :=
        mul_le_mul_of_nonneg_left hUnion (by positivity)
      _ ≤ 2 * R * (1 + 2 * β * ρ ^ 2) * Q' := by
        have hμabarQ : (μ : ℝ) * abar * Q' ≤ Q' := by
          calc
            (μ : ℝ) * abar * Q' ≤ 1 * Q' :=
              mul_le_mul_of_nonneg_right hsmall hQ'
            _ = Q' := by ring
        have hmul := mul_le_mul_of_nonneg_left hμabarQ (by positivity :
          0 ≤ 2 * R * (1 + 2 * β * ρ ^ 2))
        calc
          _ = (2 * R * (1 + 2 * β * ρ ^ 2)) * ((μ : ℝ) * abar * Q') := by ring
          _ ≤ (2 * R * (1 + 2 * β * ρ ^ 2)) * Q' := hmul
          _ = 2 * R * (1 + 2 * β * ρ ^ 2) * Q' := by ring
  have hQterm :
      R * (1 + 2 * β * ρ ^ 2) * Q ≤
        2 * R * (1 + 2 * β * ρ ^ 2) * Q := by
    have hcoef : 0 ≤ R * (1 + 2 * β * ρ ^ 2) := by positivity
    nlinarith [mul_nonneg hcoef hQ]
  calc
    _ = 2 * R * β * ρ ^ 2 * Q' +
        (R * (1 + 2 * β * ρ ^ 2) * Q +
          R * (1 + 2 * β * ρ ^ 2) *
            (((S ∪ T).card : ℝ) * abar * Q')) := by ring
    _ ≤ 2 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        (2 * R * (1 + 2 * β * ρ ^ 2) * Q +
          2 * R * (1 + 2 * β * ρ ^ 2) * Q') := by
      exact add_le_add hQquery (add_le_add hQterm hQunion)
    _ = 4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q := by ring

/-- First-difference induction step: substituting `P ≤ p a` into the layer
estimate yields the recurrence for the normalized first-difference constant. -/
theorem propagate_first_difference_recurrence
    (a H K' P O p Pnext : ℝ)
    (_ha : 0 ≤ a) (hH : 0 ≤ H) (hK' : 0 ≤ K')
    (_hP : 0 ≤ P) (_hO : 0 ≤ O) (_hp : 0 ≤ p)
    (hPbound : P ≤ p * a)
    (hlayer : Pnext ≤ P + H * K' * (P + a * O)) :
    Pnext ≤ ((1 + H * K') * p + H * K' * O) * a := by
  have hE : P + a * O ≤ a * (p + O) := by
    calc
      P + a * O ≤ p * a + a * O := add_le_add hPbound le_rfl
      _ = a * (p + O) := by ring
  have hcoef : 0 ≤ H * K' := mul_nonneg hH hK'
  calc
    Pnext ≤ P + H * K' * (P + a * O) := hlayer
    _ ≤ p * a + H * K' * (a * (p + O)) := by
      exact add_le_add hPbound (mul_le_mul_of_nonneg_left hE hcoef)
    _ = ((1 + H * K') * p + H * K' * O) * a := by ring

/-- Induction step for the mixed difference outside the changed groups:
substituting the tracked bounds `P ≤ p a`, `Q ≤ θ a²`, and `Q' ≤ p' a`
into the compact layer estimate yields the `θ` recurrence. -/
theorem propagate_mixed_outside_recurrence
    (a H K K' P O Q Q' p p' θ qNext : ℝ)
    (ha : 0 ≤ a) (hH : 0 ≤ H) (hK : 0 ≤ K) (hK' : 0 ≤ K')
    (hP : 0 ≤ P) (hO : 0 ≤ O) (_hQ : 0 ≤ Q) (_hQ' : 0 ≤ Q')
    (_hp : 0 ≤ p) (_hp' : 0 ≤ p') (_hθ : 0 ≤ θ)
    (hPbound : P ≤ p * a) (hQbound : Q ≤ θ * a ^ 2)
    (hQ'bound : Q' ≤ p' * a)
    (hlayer : qNext ≤ Q + H *
      (K' * (Q + a * Q') + 10 * K * (P + a * O) ^ 2)) :
    qNext ≤
      ((1 + H * K') * θ + H * K' * p' +
        10 * H * K * (p + O) ^ 2) * a ^ 2 := by
  have hE : P + a * O ≤ a * (p + O) := by
    calc
      P + a * O ≤ p * a + a * O := add_le_add hPbound le_rfl
      _ = a * (p + O) := by ring
  have hE0 : 0 ≤ P + a * O := by positivity
  have hU0 : 0 ≤ a * (p + O) := by positivity
  have hEsq : (P + a * O) ^ 2 ≤ (a * (p + O)) ^ 2 := by
    have hprod := mul_nonneg (sub_nonneg.mpr hE) (add_nonneg hU0 hE0)
    nlinarith [hprod]
  have hAQ' : a * Q' ≤ p' * a ^ 2 := by
    have h := mul_le_mul_of_nonneg_left hQ'bound ha
    nlinarith [h]
  have hQsum : Q + a * Q' ≤ (θ + p') * a ^ 2 := by
    calc
      Q + a * Q' ≤ θ * a ^ 2 + p' * a ^ 2 := add_le_add hQbound hAQ'
      _ = (θ + p') * a ^ 2 := by ring
  have hInner :
      K' * (Q + a * Q') + 10 * K * (P + a * O) ^ 2 ≤
        K' * ((θ + p') * a ^ 2) + 10 * K * (a * (p + O)) ^ 2 :=
    add_le_add (mul_le_mul_of_nonneg_left hQsum hK')
      (mul_le_mul_of_nonneg_left hEsq (by positivity))
  calc
    qNext ≤ Q + H *
        (K' * (Q + a * Q') + 10 * K * (P + a * O) ^ 2) := hlayer
    _ ≤ θ * a ^ 2 + H *
        (K' * ((θ + p') * a ^ 2) +
          10 * K * (a * (p + O)) ^ 2) := by
      exact add_le_add hQbound (mul_le_mul_of_nonneg_left hInner hH)
    _ = ((1 + H * K') * θ + H * K' * p' +
        10 * H * K * (p + O) ^ 2) * a ^ 2 := by ring

/-- Induction step for mixed differences at changed positions. The small-scale
condition `a ≤ 1` converts the `Q` contribution from order `a²` to order `a`,
giving the `p'` recurrence. -/
theorem propagate_mixed_group_recurrence
    (a H K K' P O Q Q' p p' θ q'Next : ℝ)
    (ha : 0 ≤ a) (hsmall : a ≤ 1)
    (hH : 0 ≤ H) (hK : 0 ≤ K) (hK' : 0 ≤ K')
    (_hP : 0 ≤ P) (_hO : 0 ≤ O) (_hQ : 0 ≤ Q) (_hQ' : 0 ≤ Q')
    (_hp : 0 ≤ p) (_hp' : 0 ≤ p') (hθ : 0 ≤ θ)
    (hQbound : Q ≤ θ * a ^ 2) (hQ'bound : Q' ≤ p' * a)
    (hEbound : P + a * O ≤ a * (p + O))
    (hlayer : q'Next ≤ Q' + H *
      (2 * K' * Q' + K' * Q + 13 * K * O * (P + a * O))) :
    q'Next ≤
      ((1 + 2 * H * K') * p' + H * K' * θ +
        13 * H * K * O * (p + O)) * a := by
  have hAsq : a ^ 2 ≤ a := by
    have h := mul_le_mul_of_nonneg_left hsmall ha
    nlinarith [h]
  have hQscaled : Q ≤ θ * a := by
    calc
      Q ≤ θ * a ^ 2 := hQbound
      _ ≤ θ * a := mul_le_mul_of_nonneg_left hAsq hθ
  have hEterm : K' * Q + 13 * K * O * (P + a * O) ≤
      K' * θ * a + 13 * K * O * (a * (p + O)) := by
    exact add_le_add
      (by
        have h := mul_le_mul_of_nonneg_left hQscaled hK'
        nlinarith [h])
      (by
        have hcoef : 0 ≤ 13 * K * O := by positivity
        exact mul_le_mul_of_nonneg_left hEbound hcoef)
  have hQ'term : 2 * K' * Q' ≤ 2 * K' * p' * a := by
    have h := mul_le_mul_of_nonneg_left hQ'bound (by positivity : 0 ≤ 2 * K')
    nlinarith [h]
  have hInner : 2 * K' * Q' + K' * Q +
        13 * K * O * (P + a * O) ≤
      2 * K' * p' * a + K' * θ * a +
        13 * K * O * (a * (p + O)) := by
    calc
      _ = 2 * K' * Q' +
          (K' * Q + 13 * K * O * (P + a * O)) := by ring
      _ ≤ 2 * K' * p' * a +
          (K' * Q + 13 * K * O * (P + a * O)) :=
        add_le_add hQ'term le_rfl
      _ ≤ 2 * K' * p' * a +
          (K' * θ * a + 13 * K * O * (a * (p + O))) :=
        add_le_add le_rfl hEterm
      _ = _ := by ring
  calc
    q'Next ≤ Q' + H *
        (2 * K' * Q' + K' * Q + 13 * K * O * (P + a * O)) := hlayer
    _ ≤ p' * a + H *
        (2 * K' * p' * a + K' * θ * a +
          13 * K * O * (a * (p + O))) := by
      exact add_le_add hQ'bound (mul_le_mul_of_nonneg_left hInner hH)
    _ = ((1 + 2 * H * K') * p' + H * K' * θ +
        13 * H * K * O * (p + O)) * a := by ring

/-- Package the three scalar induction estimates for one attention layer.
The coefficients on the right are exactly the three recurrences in the
paper's Lemma 7.2; `Pnext`, `Qnext`, and `Q'next` are the actual next-layer
differences, while `p`, `p'`, and `θ` are their current normalized bounds. -/
theorem propagate_layer_recurrences
    (a H K K' P O Q Q' p p' θ Pnext Qnext Q'next : ℝ)
    (ha : 0 ≤ a) (hsmall : a ≤ 1)
    (hH : 0 ≤ H) (hK : 0 ≤ K) (hK' : 0 ≤ K')
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hp : 0 ≤ p) (hp' : 0 ≤ p') (hθ : 0 ≤ θ)
    (hPbound : P ≤ p * a) (hQbound : Q ≤ θ * a ^ 2)
    (hQ'bound : Q' ≤ p' * a)
    (hP_layer : Pnext ≤ P + H * K' * (P + a * O))
    (hQ_layer : Qnext ≤ Q + H *
      (K' * (Q + a * Q') + 10 * K * (P + a * O) ^ 2))
    (hQ'_layer : Q'next ≤ Q' + H *
      (2 * K' * Q' + K' * Q + 13 * K * O * (P + a * O))) :
    Pnext ≤ ((1 + H * K') * p + H * K' * O) * a ∧
    Q'next ≤ ((1 + 2 * H * K') * p' + H * K' * θ +
      13 * H * K * O * (p + O)) * a ∧
    Qnext ≤ ((1 + H * K') * θ + H * K' * p' +
      10 * H * K * (p + O) ^ 2) * a ^ 2 := by
  have hEbound : P + a * O ≤ a * (p + O) := by
    calc
      P + a * O ≤ p * a + a * O := add_le_add hPbound le_rfl
      _ = a * (p + O) := by ring
  exact ⟨
    propagate_first_difference_recurrence a H K' P O p Pnext
      ha hH hK' hP hO hp hPbound hP_layer,
    propagate_mixed_group_recurrence a H K K' P O Q Q' p p' θ Q'next
      ha hsmall hH hK hK' hP hO hQ hQ' hp hp' hθ
      hQbound hQ'bound hEbound hQ'_layer,
    propagate_mixed_outside_recurrence a H K K' P O Q Q' p p' θ Qnext
      ha hH hK hK' hP hO hQ hQ' hp hp' hθ
      hPbound hQbound hQ'bound hQ_layer⟩

/-- The paper's three recurrence constants, stored as a triple at each depth.
The layer parameters at index `n` describe the transition from layer `n` to
layer `n+1`; `O n` is the input-state diameter for that transition. -/
def layerRecurrenceSequence (H K K' O : ℕ → ℝ) : ℕ → ℝ × ℝ × ℝ
  | 0 => (0, 0, 0)
  | n + 1 =>
      let s := layerRecurrenceSequence H K K' O n
      let p := s.1
      let p' := s.2.1
      let θ := s.2.2
      ((1 + H n * K' n) * p + H n * K' n * O n,
        (1 + 2 * H n * K' n) * p' + H n * K' n * θ +
          13 * H n * K n * O n * (p + O n),
        (1 + H n * K' n) * θ + H n * K' n * p' +
          10 * H n * K n * (p + O n) ^ 2)

theorem layerRecurrenceSequence_nonneg
    (H K K' O : ℕ → ℝ)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hK' : ∀ n, 0 ≤ K' n) (hO : ∀ n, 0 ≤ O n) :
    ∀ n, 0 ≤ (layerRecurrenceSequence H K K' O n).1 ∧
      0 ≤ (layerRecurrenceSequence H K K' O n).2.1 ∧
      0 ≤ (layerRecurrenceSequence H K K' O n).2.2 := by
  intro n
  induction n with
  | zero => simp [layerRecurrenceSequence]
  | succ n ih =>
      rcases ih with ⟨hp, hp', hθ⟩
      have hHn := hH n
      have hKn := hK n
      have hK'n := hK' n
      have hOn := hO n
      simp only [layerRecurrenceSequence]
      constructor
      · positivity
      · constructor <;> positivity

/-- Explicit depth bound for the third component of the paper's layer
recurrence. `H n` may vary, but is bounded by the fixed head-count bound
`Hmax`. `O` follows the residual radius growth and starts at `2 * rho0`. -/
theorem layerRecurrenceSequence_theta_explicit_bound
    (H K K' R O : ℕ → ℝ) (Hmax rho0 Kmax : ℝ) (L : ℕ)
    (hHmax : 0 ≤ Hmax) (hKmax : 0 ≤ Kmax)
    (hH : ∀ n, 0 ≤ H n ∧ H n ≤ Hmax)
    (hK : ∀ n, 0 ≤ K n ∧ K n ≤ Kmax)
    (hK' : ∀ n, 0 ≤ K' n) (hR : ∀ n, 0 ≤ R n)
    (hrho0 : 0 ≤ rho0) (hO0 : O 0 = 2 * rho0)
    (hOstep : ∀ n, O (n + 1) = (1 + H n * R n) * O n) :
    (layerRecurrenceSequence H K K' O L).2.2 ≤
      92 * Hmax * rho0 ^ 2 * (L : ℝ) * Kmax *
        ∏ n ∈ Finset.range L, (1 + 2 * Hmax * (K' n + R n)) ^ 2 := by
  let P := fun n => (layerRecurrenceSequence H K K' O n).1
  let P' := fun n => (layerRecurrenceSequence H K K' O n).2.1
  let Theta := fun n => (layerRecurrenceSequence H K K' O n).2.2
  let X := fun n => P n + O n
  let S := fun n => P' n + Theta n
  let lambda := fun n => 1 + Hmax * (K' n + R n)
  let Lambda := fun n => (1 + 2 * Hmax * (K' n + R n)) ^ 2
  have hO : ∀ n, 0 ≤ O n := by
    intro n
    induction n with
    | zero => rw [hO0]; positivity
    | succ n ih =>
        have hHn := (hH n).1
        have hRn := hR n
        rw [hOstep n]
        positivity
  have hseq := layerRecurrenceSequence_nonneg H K K' O
    (fun n => (hH n).1) (fun n => (hK n).1) hK' hO
  have hLambda : ∀ n, 0 ≤ Lambda n := by
    intro n
    dsimp [Lambda]
    positivity
  have hlam : ∀ n, 0 ≤ lambda n := by
    intro n
    have hk' := hK' n
    have hr := hR n
    dsimp [lambda]
    positivity
  have hLambdaLambda : ∀ n, lambda n ^ 2 ≤ Lambda n := by
    intro n
    have hk' := hK' n
    have hr := hR n
    have hbase : 0 ≤ Hmax * (K' n + R n) := by positivity
    dsimp [lambda, Lambda]
    nlinarith [sq_nonneg (Hmax * (K' n + R n))]
  have hA : ∀ n, 1 + 3 * H n * K' n ≤ Lambda n := by
    intro n
    have hhn := (hH n).2
    have hk' := hK' n
    have hR' := hR n
    have hprod : H n * K' n ≤ Hmax * K' n := by
      exact mul_le_mul_of_nonneg_right hhn hk'
    have hr := hR n
    have hbase : 0 ≤ Hmax * (K' n + R n) := by positivity
    dsimp [Lambda]
    nlinarith [sq_nonneg (Hmax * (K' n + R n))]
  have hX : ∀ n, X n ≤ 2 * rho0 *
      ∏ i ∈ Finset.range n, lambda i := by
    intro n
    induction n with
    | zero =>
        simp [X, P, layerRecurrenceSequence, hO0]
    | succ n ih =>
        have hrec := hseq n
        rcases hrec with ⟨hp, hp', htheta⟩
        have hnext : X (n + 1) ≤ lambda n * X n := by
          have hhn := (hH n).2
          have hk' := hK' n
          have hr := hR n
          change P (n + 1) + O (n + 1) ≤ lambda n * (P n + O n)
          dsimp [P, layerRecurrenceSequence]
          rw [hOstep n]
          dsimp [lambda]
          have hcoeff : H n * K' n ≤ Hmax * K' n :=
            mul_le_mul_of_nonneg_right hhn hk'
          have hcoeffR : H n * R n ≤ Hmax * R n :=
            mul_le_mul_of_nonneg_right hhn hr
          have hp0 : 0 ≤ P n := hp
          have ho0 : 0 ≤ O n := hO n
          have hPterm : (1 + H n * K' n) * P n ≤
              (1 + Hmax * K' n) * P n := by
            exact mul_le_mul_of_nonneg_right (by nlinarith [hcoeff]) hp0
          have hOterm : H n * K' n * O n ≤
              Hmax * K' n * O n := by
            exact mul_le_mul_of_nonneg_right hcoeff ho0
          have hOrad : (1 + H n * R n) * O n ≤
              (1 + Hmax * R n) * O n := by
            exact mul_le_mul_of_nonneg_right (by nlinarith [hcoeffR]) ho0
          calc
            _ ≤ (1 + Hmax * K' n) * P n +
                  Hmax * K' n * O n + (1 + Hmax * R n) * O n :=
              add_le_add (add_le_add hPterm hOterm) hOrad
            _ ≤ lambda n * (P n + O n) := by
              dsimp [lambda]
              have hExtra : 0 ≤ Hmax * R n * P n :=
                mul_nonneg (mul_nonneg hHmax hr) hp0
              nlinarith [hExtra]
        calc
          X (n + 1) ≤ lambda n * X n := hnext
          _ ≤ lambda n * (2 * rho0 *
              ∏ i ∈ Finset.range n, lambda i) :=
                mul_le_mul_of_nonneg_left ih (hlam n)
          _ = 2 * rho0 * ∏ i ∈ Finset.range (n + 1), lambda i := by
                simp [Finset.prod_range_succ, mul_assoc, mul_left_comm, mul_comm]
  have hSstep : ∀ n, S (n + 1) ≤
      (1 + 3 * H n * K' n) * S n + 23 * H n * K n * X n ^ 2 := by
    intro n
    have hrec := hseq n
    rcases hrec with ⟨hp, hp', htheta⟩
    have hcoeffH : 0 ≤ H n := (hH n).1
    have hcoeffK : 0 ≤ K n := (hK n).1
    have hcoeffK' : 0 ≤ K' n := hK' n
    have hPnonneg : 0 ≤ P n := hp
    have hO' : 0 ≤ O n := hO n
    have hOsmall : O n ≤ X n := by dsimp [X]; linarith
    have hXminusO : 0 ≤ X n - O n := by linarith
    have hOX : O n * X n ≤ X n ^ 2 := by
      nlinarith [mul_nonneg hO' hXminusO]
    have hHK : 0 ≤ H n * K n := mul_nonneg hcoeffH hcoeffK
    have hHK' : 0 ≤ H n * K' n := mul_nonneg hcoeffH hcoeffK'
    have hCross := mul_le_mul_of_nonneg_left hOX (by positivity :
      0 ≤ 13 * H n * K n)
    change P' (n + 1) + Theta (n + 1) ≤
      (1 + 3 * H n * K' n) * (P' n + Theta n) +
        23 * H n * K n * X n ^ 2
    dsimp [P', Theta, P, layerRecurrenceSequence]
    dsimp [X]
    nlinarith [hCross, mul_nonneg hHK' htheta]
  have hSbound : ∀ n, S n ≤
      92 * Hmax * rho0 ^ 2 * (n : ℝ) * Kmax *
        ∏ i ∈ Finset.range n, Lambda i := by
    intro n
    induction n with
    | zero =>
        simp [S, P', Theta, layerRecurrenceSequence]
    | succ n ih =>
        have hHn := (hH n).2
        have hKn := (hK n).2
        have hHnonneg := (hH n).1
        have hKnonneg := (hK n).1
        have hAn := hA n
        have hXn := hX n
        have hXnonneg : 0 ≤ X n := by
          dsimp [X, P]
          exact add_nonneg (hseq n).1 (hO n)
        have hXsq : X n ^ 2 ≤ (2 * rho0 *
            ∏ i ∈ Finset.range n, lambda i) ^ 2 := by
          have hUpper : 0 ≤ 2 * rho0 *
              ∏ i ∈ Finset.range n, lambda i := by
            have hprod : 0 ≤ ∏ i ∈ Finset.range n, lambda i :=
              Finset.prod_nonneg fun i hi => hlam i
            positivity
          nlinarith [hXn, hXnonneg, hUpper]
        have hprodSq : (∏ i ∈ Finset.range n, lambda i) ^ 2 =
            ∏ i ∈ Finset.range n, lambda i ^ 2 := by
          rw [Finset.prod_pow]
        have hprodLe : (∏ i ∈ Finset.range n, lambda i ^ 2) ≤
            ∏ i ∈ Finset.range n, Lambda i := by
          apply Finset.prod_le_prod₀
          · intro i hi
            exact sq_nonneg (lambda i)
          · intro i hi
            exact hLambdaLambda i
        have hsource : 23 * H n * K n * X n ^ 2 ≤
            92 * Hmax * rho0 ^ 2 * Kmax *
              ∏ i ∈ Finset.range n, Lambda i := by
          calc
            _ ≤ 23 * Hmax * Kmax *
                (2 * rho0 * ∏ i ∈ Finset.range n, lambda i) ^ 2 := by
                  have hHK : H n * K n ≤ Hmax * Kmax :=
                    mul_le_mul hHn hKn (hK n).1 hHmax
                  have hcoeff : 0 ≤ 23 * H n * K n := by positivity
                  have hupperSq : 0 ≤
                      (2 * rho0 * ∏ i ∈ Finset.range n, lambda i) ^ 2 := sq_nonneg _
                  calc
                    _ ≤ 23 * H n * K n *
                        (2 * rho0 * ∏ i ∈ Finset.range n, lambda i) ^ 2 :=
                          mul_le_mul_of_nonneg_left hXsq hcoeff
                    _ ≤ 23 * Hmax * Kmax *
                        (2 * rho0 * ∏ i ∈ Finset.range n, lambda i) ^ 2 := by
                          have hHK23 : 23 * H n * K n ≤
                              23 * Hmax * Kmax := by nlinarith [hHK]
                          exact mul_le_mul_of_nonneg_right hHK23 hupperSq
            _ = 92 * Hmax * rho0 ^ 2 * Kmax *
                ∏ i ∈ Finset.range n, lambda i ^ 2 := by
                  rw [mul_pow, hprodSq]
                  ring
            _ ≤ 92 * Hmax * rho0 ^ 2 * Kmax *
                ∏ i ∈ Finset.range n, Lambda i := by
                  gcongr
        have hprodLambda :
            (∏ i ∈ Finset.range n, Lambda i) * Lambda n =
              ∏ i ∈ Finset.range (n + 1), Lambda i := by
          simp [Finset.prod_range_succ, mul_comm]
        have hLambdaOne : 1 ≤ Lambda n := by
          have hk' : 0 ≤ K' n := hK' n
          have hr : 0 ≤ R n := hR n
          have hnonneg : 0 ≤ 2 * Hmax * (K' n + R n) := by positivity
          dsimp [Lambda]
          nlinarith [sq_nonneg (2 * Hmax * (K' n + R n))]
        have hsourceNext : 23 * H n * K n * X n ^ 2 ≤
            92 * Hmax * rho0 ^ 2 * Kmax *
              (∏ i ∈ Finset.range n, Lambda i) * Lambda n := by
          have hfactor : 0 ≤ 92 * Hmax * rho0 ^ 2 * Kmax *
              ∏ i ∈ Finset.range n, Lambda i := by positivity
          calc
            _ ≤ 92 * Hmax * rho0 ^ 2 * Kmax *
                ∏ i ∈ Finset.range n, Lambda i := hsource
            _ ≤ (92 * Hmax * rho0 ^ 2 * Kmax *
                ∏ i ∈ Finset.range n, Lambda i) * Lambda n :=
                  by
                    have h := mul_le_mul_of_nonneg_left hLambdaOne hfactor
                    nlinarith [h]
        have hSnonneg : 0 ≤ S n := by
          dsimp [S, P', Theta]
          exact add_nonneg (hseq n).2.1 (hseq n).2.2
        have hmain : (1 + 3 * H n * K' n) * S n ≤
            92 * Hmax * rho0 ^ 2 * (n : ℝ) * Kmax *
              (∏ i ∈ Finset.range n, Lambda i) * Lambda n := by
          calc
            _ ≤ Lambda n * S n :=
              mul_le_mul_of_nonneg_right hAn hSnonneg
            _ ≤ Lambda n *
                (92 * Hmax * rho0 ^ 2 * (n : ℝ) * Kmax *
                  ∏ i ∈ Finset.range n, Lambda i) :=
                    mul_le_mul_of_nonneg_left ih (hLambda n)
            _ = _ := by ring
        calc
          S (n + 1) ≤ (1 + 3 * H n * K' n) * S n +
              23 * H n * K n * X n ^ 2 := hSstep n
          _ ≤ 92 * Hmax * rho0 ^ 2 * (n : ℝ) * Kmax *
                (∏ i ∈ Finset.range n, Lambda i) * Lambda n +
              92 * Hmax * rho0 ^ 2 * Kmax *
                (∏ i ∈ Finset.range n, Lambda i) * Lambda n :=
              add_le_add hmain hsourceNext
          _ = 92 * Hmax * rho0 ^ 2 * ((n + 1 : ℕ) : ℝ) * Kmax *
                ∏ i ∈ Finset.range (n + 1), Lambda i := by
              rw [← hprodLambda]
              simp only [Nat.cast_add, Nat.cast_one]
              ring
  have hTheta : Theta L ≤ S L := by
    dsimp [Theta, S, P']
    have hnonneg := (hseq L).2.1
    linarith
  exact hTheta.trans (hSbound L)

/-- The decoder constant `C_L = 8 θ_L exp(2Δ)` inherits the explicit depth
bound for `θ_L`. -/
theorem layerRecurrenceC_explicit_bound
    (H K K' R O : ℕ → ℝ) (Hmax rho0 Kmax Delta : ℝ) (L : ℕ)
    (hHmax : 0 ≤ Hmax) (hKmax : 0 ≤ Kmax)
    (hH : ∀ n, 0 ≤ H n ∧ H n ≤ Hmax)
    (hK : ∀ n, 0 ≤ K n ∧ K n ≤ Kmax)
    (hK' : ∀ n, 0 ≤ K' n) (hR : ∀ n, 0 ≤ R n)
    (hrho0 : 0 ≤ rho0) (hO0 : O 0 = 2 * rho0)
    (hOstep : ∀ n, O (n + 1) = (1 + H n * R n) * O n) :
    8 * (layerRecurrenceSequence H K K' O L).2.2 * Real.exp (2 * Delta) ≤
      736 * Hmax * rho0 ^ 2 * (L : ℝ) * Kmax *
        (∏ n ∈ Finset.range L, (1 + 2 * Hmax * (K' n + R n)) ^ 2) *
        Real.exp (2 * Delta) := by
  have htheta := layerRecurrenceSequence_theta_explicit_bound H K K' R O
    Hmax rho0 Kmax L hHmax hKmax hH hK hK' hR hrho0 hO0 hOstep
  have hexp : 0 ≤ Real.exp (2 * Delta) := le_of_lt (Real.exp_pos _)
  calc
    _ ≤ 8 * (92 * Hmax * rho0 ^ 2 * (L : ℝ) * Kmax *
        ∏ n ∈ Finset.range L, (1 + 2 * Hmax * (K' n + R n)) ^ 2) *
        Real.exp (2 * Delta) :=
          mul_le_mul_of_nonneg_right (by nlinarith [htheta]) hexp
    _ = _ := by ring

/-- Abstract induction over layers: if the actual first and mixed differences
start at zero and satisfy the unnormalized one-layer estimates, then they are
bounded at every depth by the paper's recursively defined `p`, `p'`, and
`θ`. This theorem performs the index induction; architecture-specific work is
to discharge the one-layer estimates at each index. -/
theorem propagate_layer_induction
    (a : ℝ) (H K K' O P Q Q' : ℕ → ℝ)
    (ha : 0 ≤ a) (hsmall : a ≤ 1)
    (hH : ∀ n, 0 ≤ H n) (hK : ∀ n, 0 ≤ K n)
    (hK' : ∀ n, 0 ≤ K' n) (hO : ∀ n, 0 ≤ O n)
    (hPnonneg : ∀ n, 0 ≤ P n) (hQnonneg : ∀ n, 0 ≤ Q n)
    (hQ'nonneg : ∀ n, 0 ≤ Q' n)
    (hPzero : P 0 = 0) (hQzero : Q 0 = 0) (hQ'zero : Q' 0 = 0)
    (hPlayer : ∀ n, P (n + 1) ≤ P n + H n * K' n * (P n + a * O n))
    (hQ'layer : ∀ n, Q' (n + 1) ≤ Q' n + H n *
      (2 * K' n * Q' n + K' n * Q n +
        13 * K n * O n * (P n + a * O n)))
    (hQlayer : ∀ n, Q (n + 1) ≤ Q n + H n *
      (K' n * (Q n + a * Q' n) +
        10 * K n * (P n + a * O n) ^ 2)) :
    ∀ n,
      P n ≤ (layerRecurrenceSequence H K K' O n).1 * a ∧
      Q' n ≤ (layerRecurrenceSequence H K K' O n).2.1 * a ∧
      Q n ≤ (layerRecurrenceSequence H K K' O n).2.2 * a ^ 2 := by
  intro n
  induction n with
  | zero =>
      simp [layerRecurrenceSequence, hPzero, hQzero, hQ'zero]
  | succ n ih =>
      rcases ih with ⟨hPbound, hQ'bound, hQbound⟩
      have hrecNonneg := layerRecurrenceSequence_nonneg H K K' O
        hH hK hK' hO n
      rcases hrecNonneg with ⟨hp, hp', hθ⟩
      have hstep := propagate_layer_recurrences a (H n) (K n) (K' n)
        (P n) (O n) (Q n) (Q' n)
        (layerRecurrenceSequence H K K' O n).1
        (layerRecurrenceSequence H K K' O n).2.1
        (layerRecurrenceSequence H K K' O n).2.2
        (P (n + 1)) (Q (n + 1)) (Q' (n + 1))
        ha hsmall (hH n) (hK n) (hK' n)
        (hPnonneg n) (hO n) (hQnonneg n) (hQ'nonneg n)
        hp hp' hθ hPbound hQbound hQ'bound
        (hPlayer n) (hQlayer n) (hQ'layer n)
      simpa [layerRecurrenceSequence] using hstep

/-- Uniform bounds for the four-point directions on a pair of disjoint update
groups. The pointwise state-radius and small-weight assumptions are required
on the full interpolation surface, as the one-head estimates are applied there. -/
structure FourPointGroupEnvelopes {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (B : BilinearLogit (E := E)) (j : ι)
    (x00 x10 x01 x11 : ι → E) (S T : Finset ι)
    (ρ P O Q Q' abar : ℝ) : Prop where
  stateY : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ k,
    ‖FourPoint.fourPointY x01 x11 u k‖ ≤ ρ
  stateW : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ k,
    ‖FourPoint.fourPointW x00 x10 x01 x11 u t k‖ ≤ ρ
  weightY : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ k ∈ S ∪ T,
    weight B (FourPoint.fourPointY x01 x11 u j)
      (FourPoint.fourPointY x01 x11 u) k ≤ abar
  weightW : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
    ∀ k ∈ S ∪ T,
      weight B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
        (FourPoint.fourPointW x00 x10 x01 x11 u t) k ≤ abar
  rGroup : ∀ k ∈ S ∪ T,
    ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q'
  rOutside : ∀ k ∉ S ∪ T,
    ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q
  aGroup : ∀ k ∈ S, ‖FourPoint.fourPointA x00 x10 k‖ ≤ O
  aOutside : ∀ k ∉ S, ‖FourPoint.fourPointA x00 x10 k‖ ≤ P
  bGroup : ∀ k ∈ T, ‖FourPoint.fourPointB x00 x01 k‖ ≤ O
  bOutside : ∀ k ∉ T, ‖FourPoint.fourPointB x00 x01 k‖ ≤ P
  b'Group : ∀ k ∈ T, ‖FourPoint.fourPointB' x10 x11 k‖ ≤ O
  b'Outside : ∀ k ∉ T, ‖FourPoint.fourPointB' x10 x11 k‖ ≤ P

/-- Construct the envelope structure from cornerwise state bounds, small-weight
bounds along the required paths, and the directional induction estimates.
The interpolation-state bounds are derived here by convexity. -/
theorem fourPointGroupEnvelopes_of_corner_bounds
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (B : BilinearLogit (E := E)) (j : ι)
    (x00 x10 x01 x11 : ι → E) (S T : Finset ι)
    (ρ P O Q Q' abar β : ℝ) (hρ : 0 ≤ ρ) (hβ : 0 ≤ β)
    (hB : ‖B‖ ≤ β)
    (hAlpha : Real.exp (2 * β * ρ ^ 2) / (Fintype.card ι : ℝ) ≤ abar)
    (h00 : ∀ k, ‖x00 k‖ ≤ ρ) (h10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (h01 : ∀ k, ‖x01 k‖ ≤ ρ) (h11 : ∀ k, ‖x11 k‖ ≤ ρ)
    (hrGroup : ∀ k ∈ S ∪ T, ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q')
    (hrOutside : ∀ k ∉ S ∪ T, ‖FourPoint.fourPointR x00 x10 x01 x11 k‖ ≤ Q)
    (haGroup : ∀ k ∈ S, ‖FourPoint.fourPointA x00 x10 k‖ ≤ O)
    (haOutside : ∀ k ∉ S, ‖FourPoint.fourPointA x00 x10 k‖ ≤ P)
    (hbGroup : ∀ k ∈ T, ‖FourPoint.fourPointB x00 x01 k‖ ≤ O)
    (hbOutside : ∀ k ∉ T, ‖FourPoint.fourPointB x00 x01 k‖ ≤ P)
    (hb'Group : ∀ k ∈ T, ‖FourPoint.fourPointB' x10 x11 k‖ ≤ O)
    (hb'Outside : ∀ k ∉ T, ‖FourPoint.fourPointB' x10 x11 k‖ ≤ P) :
    FourPointGroupEnvelopes B j x00 x10 x01 x11 S T ρ P O Q Q' abar := by
  have hYState : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ k,
      ‖FourPoint.fourPointY x01 x11 u k‖ ≤ ρ := by
    intro u hu k
    simpa [FourPoint.fourPointY, FourPoint.upperPath] using
      norm_segment_mix_le (x01 k) (x11 k) u ρ hu hρ (h01 k) (h11 k)
  have hWState : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ k,
      ‖FourPoint.fourPointW x00 x10 x01 x11 u t k‖ ≤ ρ := by
    intro u hu t ht k
    have hz : ‖(1 - u) • x00 k + u • x10 k‖ ≤ ρ :=
      norm_segment_mix_le (x00 k) (x10 k) u ρ hu hρ (h00 k) (h10 k)
    have hy : ‖(1 - u) • x01 k + u • x11 k‖ ≤ ρ :=
      norm_segment_mix_le (x01 k) (x11 k) u ρ hu hρ (h01 k) (h11 k)
    simpa [FourPoint.fourPointW, FourPoint.betweenPaths,
      FourPoint.lowerPath, FourPoint.upperPath] using
      norm_segment_mix_le ((1 - u) • x00 k + u • x10 k)
        ((1 - u) • x01 k + u • x11 k) t ρ ht hρ hz hy
  have hWeightY : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ k ∈ S ∪ T,
      weight B (FourPoint.fourPointY x01 x11 u j)
        (FourPoint.fourPointY x01 x11 u) k ≤ abar := by
    intro u hu k hk
    calc
      weight B (FourPoint.fourPointY x01 x11 u j)
          (FourPoint.fourPointY x01 x11 u) k ≤
          Real.exp (2 * β * ρ ^ 2) / (Fintype.card ι : ℝ) :=
        weight_le_exp_two_mul_sq_div_card B _ _ k β ρ hβ hρ hB
          (hYState u hu j) (hYState u hu)
      _ ≤ abar := hAlpha
  have hWeightW : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      ∀ k ∈ S ∪ T,
      weight B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
        (FourPoint.fourPointW x00 x10 x01 x11 u t) k ≤ abar := by
    intro u hu t ht k hk
    calc
      weight B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
          (FourPoint.fourPointW x00 x10 x01 x11 u t) k ≤
          Real.exp (2 * β * ρ ^ 2) / (Fintype.card ι : ℝ) :=
        weight_le_exp_two_mul_sq_div_card B _ _ k β ρ hβ hρ hB
          (hWState u hu t ht j) (hWState u hu t ht)
      _ ≤ abar := hAlpha
  refine ⟨hYState, hWState, hWeightY, hWeightW, hrGroup, hrOutside,
    haGroup, haOutside, hbGroup, hbOutside, hb'Group, hb'Outside⟩

/-- A weighted norm sum is controlled by a uniform bound off a finite group
plus the small total weight and a larger bound on that group. -/
theorem weighted_norm_sum_le_group {E ι : Type*}
    [NormedAddCommGroup E] [Fintype ι]
    (α : ι → ℝ) (a : ι → E) (S : Finset ι)
    (P O abar : ℝ) (hP : 0 ≤ P) (habar : 0 ≤ abar)
    (hsum : ∑ k : ι, α k = 1)
    (hα : ∀ k, 0 ≤ α k)
    (hαS : ∀ k ∈ S, α k ≤ abar)
    (haS : ∀ k ∈ S, ‖a k‖ ≤ O)
    (haC : ∀ k ∉ S, ‖a k‖ ≤ P) :
    (∑ k : ι, α k * ‖a k‖) ≤ P + (S.card : ℝ) * abar * O := by
  classical
  let f : ι → ℝ := fun k => α k * ‖a k‖
  have hsplit : (∑ k : ι, f k) = (∑ k ∈ S, f k) + ∑ k ∈ Sᶜ, f k := by
    rw [← Finset.sum_add_sum_compl S f]
  have hsmall : (∑ k ∈ S, f k) ≤ (S.card : ℝ) * abar * O := by
    calc
      _ ≤ ∑ k ∈ S, abar * O := by
        apply Finset.sum_le_sum
        intro k hk
        dsimp [f]
        calc
          α k * ‖a k‖ ≤ abar * ‖a k‖ :=
            mul_le_mul_of_nonneg_right (hαS k hk) (norm_nonneg _)
          _ ≤ abar * O := mul_le_mul_of_nonneg_left (haS k hk) habar
      _ = _ := by simp [mul_assoc]
  have hcompl : (∑ k ∈ Sᶜ, f k) ≤ P := by
    have hcompWeight : (∑ k ∈ Sᶜ, α k) ≤ 1 := by
      have hsplitα : (∑ k : ι, α k) = (∑ k ∈ S, α k) + ∑ k ∈ Sᶜ, α k := by
        rw [← Finset.sum_add_sum_compl S α]
      have hSnonneg : 0 ≤ ∑ k ∈ S, α k :=
        Finset.sum_nonneg fun k hk => hα k
      rw [hsum] at hsplitα
      linarith
    calc
      _ ≤ ∑ k ∈ Sᶜ, α k * P := by
        apply Finset.sum_le_sum
        intro k hk
        dsimp [f]
        exact mul_le_mul_of_nonneg_left (haC k (Finset.mem_compl.mp hk)) (hα k)
      _ = P * (∑ k ∈ Sᶜ, α k) := by
        calc
          _ = (∑ k ∈ Sᶜ, α k) * P := by rw [← Finset.sum_mul]
          _ = _ := by ring
      _ ≤ P := by nlinarith [hP, hcompWeight]
  calc
    _ = ∑ k ∈ S, f k + ∑ k ∈ Sᶜ, f k := hsplit
    _ ≤ (S.card : ℝ) * abar * O + P := add_le_add hsmall hcompl
    _ = P + (S.card : ℝ) * abar * O := by ring

/-- The first-derivative remainder sum is controlled by the small weights on
the two update groups and the uniform bound on their complement. -/
theorem fourPoint_remainder_weighted_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (B : BilinearLogit (E := E)) (j : ι)
    (x00 x10 x01 x11 : ι → E) (S T : Finset ι)
    (ρ P O Q Q' abar : ℝ)
    (hdata : FourPointGroupEnvelopes B j x00 x10 x01 x11 S T ρ P O Q Q' abar)
    (hQ : 0 ≤ Q) (hbar : 0 ≤ abar)
    (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) :
    (∑ k : ι, weight B (FourPoint.fourPointY x01 x11 u j)
      (FourPoint.fourPointY x01 x11 u) k *
      ‖FourPoint.fourPointR x00 x10 x01 x11 k‖) ≤
        Q + ((S ∪ T).card : ℝ) * abar * Q' := by
  classical
  exact weighted_norm_sum_le_group
    (fun k => weight B (FourPoint.fourPointY x01 x11 u j)
      (FourPoint.fourPointY x01 x11 u) k)
    (FourPoint.fourPointR x00 x10 x01 x11) (S ∪ T) Q Q' abar hQ hbar
    (sum_weight_eq_one B (FourPoint.fourPointY x01 x11 u j)
      (FourPoint.fourPointY x01 x11 u))
    (fun k => le_of_lt (weight_pos B _ _ k))
    (fun k hk => hdata.weightY u hu k hk)
    (fun k hk => hdata.rGroup k hk)
    (fun k hk => hdata.rOutside k hk)

/-- The off-query weighted norm of the first state direction is bounded by the
group envelope. The bound also controls `head_sigma`, since that sum omits the
nonnegative query-position summand. -/
theorem fourPoint_sigma_A_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (B : BilinearLogit (E := E)) (j : ι)
    (x00 x10 x01 x11 : ι → E) (S T : Finset ι)
    (ρ P O Q Q' abar : ℝ)
    (hdata : FourPointGroupEnvelopes B j x00 x10 x01 x11 S T ρ P O Q Q' abar)
    (hP : 0 ≤ P) (hbar : 0 ≤ abar)
    (u t : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
      (FourPoint.fourPointW x00 x10 x01 x11 u t)
      (FourPoint.fourPointA x00 x10) j ≤
      P + (S.card : ℝ) * abar * O := by
  classical
  let q := FourPoint.fourPointW x00 x10 x01 x11 u t j
  let x := FourPoint.fourPointW x00 x10 x01 x11 u t
  let a := FourPoint.fourPointA x00 x10
  have hfull := weighted_norm_sum_le_group
    (fun k => weight B q x k) a S P O abar hP hbar
    (sum_weight_eq_one B q x)
    (fun k => le_of_lt (weight_pos B q x k))
    (fun k hk => hdata.weightW u hu t ht k (Finset.mem_union_left T hk))
    hdata.aGroup hdata.aOutside
  have hsplit := head_weighted_norm_sum_eq_sigma B q x a j
  have hquery : 0 ≤ weight B q x j * ‖a j‖ :=
    mul_nonneg (le_of_lt (weight_pos B q x j)) (norm_nonneg _)
  have hsig : head_sigma B q x a j ≤
      ∑ k : ι, weight B q x k * ‖a k‖ := by
    rw [hsplit]
    linarith
  exact hsig.trans hfull

/-- Bound `head_sigma` for the interpolated second state direction. Its large
coordinates lie in `T`, while the weights on `T` inherit the envelope on
`S ∪ T`. -/
theorem fourPoint_sigma_C_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (B : BilinearLogit (E := E)) (j : ι)
    (x00 x10 x01 x11 : ι → E) (S T : Finset ι)
    (ρ P O Q Q' abar : ℝ)
    (hdata : FourPointGroupEnvelopes B j x00 x10 x01 x11 S T ρ P O Q Q' abar)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (u t : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
      (FourPoint.fourPointW x00 x10 x01 x11 u t)
      (fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
        u • FourPoint.fourPointB' x10 x11 k) j ≤
      P + (T.card : ℝ) * abar * O := by
  classical
  let q := FourPoint.fourPointW x00 x10 x01 x11 u t j
  let x := FourPoint.fourPointW x00 x10 x01 x11 u t
  let c := fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
    u • FourPoint.fourPointB' x10 x11 k
  have hfull := weighted_norm_sum_le_group
    (fun k => weight B q x k) c T P O abar hP hbar
    (sum_weight_eq_one B q x)
    (fun k => le_of_lt (weight_pos B q x k))
    (fun k hk => hdata.weightW u hu t ht k (Finset.mem_union_right S hk))
    (fun k hk => norm_segment_mix_le (FourPoint.fourPointB x00 x01 k)
      (FourPoint.fourPointB' x10 x11 k) u O hu hO
      (hdata.bGroup k hk) (hdata.b'Group k hk))
    (fun k hk => norm_segment_mix_le (FourPoint.fourPointB x00 x01 k)
      (FourPoint.fourPointB' x10 x11 k) u P hu hP
      (hdata.bOutside k hk) (hdata.b'Outside k hk))
  have hsplit := head_weighted_norm_sum_eq_sigma B q x c j
  have hquery : 0 ≤ weight B q x j * ‖c j‖ :=
    mul_nonneg (le_of_lt (weight_pos B q x j)) (norm_nonneg _)
  have hsig : head_sigma B q x c j ≤
      ∑ k : ι, weight B q x k * ‖c k‖ := by
    rw [hsplit]
    linarith
  exact hsig.trans hfull

/-- A weighted product sum splits into the two disjoint update groups and
their complement. On either group one direction is small in weight and the
other direction uses its off-group bound. -/
theorem weighted_product_sum_le_two_groups {ι : Type*} [Fintype ι] [DecidableEq ι]
    (α a b : ι → ℝ) (S T : Finset ι) (P O abar : ℝ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (habar : 0 ≤ abar)
    (hsum : ∑ k : ι, α k = 1)
    (hα : ∀ k, 0 ≤ α k)
    (hαST : ∀ k ∈ S ∪ T, α k ≤ abar)
    (hS : ∀ k ∈ S, a k ≤ O)
    (hS' : ∀ k ∈ S, b k ≤ P)
    (hT : ∀ k ∈ T, a k ≤ P)
    (hT' : ∀ k ∈ T, b k ≤ O)
    (hC : ∀ k ∉ S ∪ T, a k ≤ P ∧ b k ≤ P)
    (ha : ∀ k, 0 ≤ a k) (hb : ∀ k, 0 ≤ b k)
    (hdisj : Disjoint S T) :
    (∑ k : ι, α k * a k * b k) ≤
      P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P := by
  classical
  let U := S ∪ T
  let f : ι → ℝ := fun k => α k * a k * b k
  have hsplit : (∑ k : ι, f k) = (∑ k ∈ S, f k) +
      (∑ k ∈ T, f k) + ∑ k ∈ Uᶜ, f k := by
    calc
      _ = (∑ k ∈ U, f k) + ∑ k ∈ Uᶜ, f k := by
        rw [← Finset.sum_add_sum_compl U f]
      _ = (∑ k ∈ S, f k) + (∑ k ∈ T, f k) + ∑ k ∈ Uᶜ, f k := by
        simp [U, Finset.sum_union hdisj]
  have hSsum : (∑ k ∈ S, f k) ≤ (S.card : ℝ) * abar * O * P := by
    calc
      _ ≤ ∑ k ∈ S, abar * O * P := by
        apply Finset.sum_le_sum
        intro k hk
        dsimp [f]
        have hαk := hαST k (Finset.mem_union_left T hk)
        calc
          α k * a k * b k ≤ abar * a k * b k := by
            calc
              _ = α k * (a k * b k) := by ring
              _ ≤ abar * (a k * b k) :=
                mul_le_mul_of_nonneg_right hαk (mul_nonneg (ha k) (hb k))
              _ = _ := by ring
          _ ≤ abar * O * b k := by
            apply mul_le_mul_of_nonneg_right _ (hb k)
            exact mul_le_mul_of_nonneg_left (hS k hk) habar
          _ ≤ abar * O * P :=
            mul_le_mul_of_nonneg_left (hS' k hk) (mul_nonneg habar hO)
      _ = _ := by simp [mul_assoc]
  have hTsum : (∑ k ∈ T, f k) ≤ (T.card : ℝ) * abar * O * P := by
    calc
      _ ≤ ∑ k ∈ T, abar * O * P := by
        apply Finset.sum_le_sum
        intro k hk
        dsimp [f]
        have hαk := hαST k (Finset.mem_union_right S hk)
        calc
          α k * a k * b k ≤ abar * a k * b k := by
            calc
              _ = α k * (a k * b k) := by ring
              _ ≤ abar * (a k * b k) :=
                mul_le_mul_of_nonneg_right hαk (mul_nonneg (ha k) (hb k))
              _ = _ := by ring
          _ ≤ abar * P * b k := by
            apply mul_le_mul_of_nonneg_right _ (hb k)
            exact mul_le_mul_of_nonneg_left (hT k hk) habar
          _ ≤ abar * P * O :=
            mul_le_mul_of_nonneg_left (hT' k hk) (mul_nonneg habar hP)
          _ = abar * O * P := by ring
      _ = _ := by simp [mul_assoc]
  have hcompWeight : (∑ k ∈ Uᶜ, α k) ≤ 1 := by
    have hsplitα : (∑ k : ι, α k) =
        (∑ k ∈ U, α k) + ∑ k ∈ Uᶜ, α k := by
      rw [← Finset.sum_add_sum_compl U α]
    have hUnonneg : 0 ≤ ∑ k ∈ U, α k := Finset.sum_nonneg fun k hk => hα k
    rw [hsum] at hsplitα
    linarith
  have hCsum : (∑ k ∈ Uᶜ, f k) ≤ P ^ 2 := by
    calc
      _ ≤ ∑ k ∈ Uᶜ, α k * P ^ 2 := by
        apply Finset.sum_le_sum
        intro k hk
        dsimp [f]
        rcases hC k (Finset.mem_compl.mp hk) with ⟨haP, hbP⟩
        have hprod : a k * b k ≤ P * P := by
          exact mul_le_mul (haP) (hbP) (hb k) hP
        calc
          α k * a k * b k ≤ α k * (a k * b k) := le_of_eq (by ring)
          _ ≤ α k * (P * P) := mul_le_mul_of_nonneg_left hprod (hα k)
          _ = α k * P ^ 2 := by ring
      _ = P ^ 2 * (∑ k ∈ Uᶜ, α k) := by
        calc
          _ = (∑ k ∈ Uᶜ, α k) * P ^ 2 := by rw [← Finset.sum_mul]
          _ = _ := by ring
      _ ≤ P ^ 2 := by nlinarith [sq_nonneg P, hcompWeight]
  dsimp [f] at hsplit hSsum hTsum hCsum
  calc
    _ = (∑ k ∈ S, α k * a k * b k) +
        (∑ k ∈ T, α k * a k * b k) +
        ∑ k ∈ Uᶜ, α k * a k * b k := hsplit
    _ ≤ (S.card : ℝ) * abar * O * P +
        (T.card : ℝ) * abar * O * P + P ^ 2 := by
      exact add_le_add (add_le_add hSsum hTsum) hCsum
    _ = P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P := by ring

/-- The off-diagonal part of the weighted product sum obeys the same
two-group estimate; omitting one nonnegative diagonal summand can only reduce
the sum. -/
theorem weighted_offdiag_product_sum_le_two_groups {ι : Type*}
    [Fintype ι] [DecidableEq ι]
    (α a b : ι → ℝ) (j : ι) (S T : Finset ι) (P O abar : ℝ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (habar : 0 ≤ abar)
    (hsum : ∑ k : ι, α k = 1)
    (hα : ∀ k, 0 ≤ α k)
    (hαST : ∀ k ∈ S ∪ T, α k ≤ abar)
    (hS : ∀ k ∈ S, a k ≤ O)
    (hS' : ∀ k ∈ S, b k ≤ P)
    (hT : ∀ k ∈ T, a k ≤ P)
    (hT' : ∀ k ∈ T, b k ≤ O)
    (hC : ∀ k ∉ S ∪ T, a k ≤ P ∧ b k ≤ P)
    (ha : ∀ k, 0 ≤ a k) (hb : ∀ k, 0 ≤ b k)
    (hdisj : Disjoint S T) :
    (∑ k : ι, if k = j then 0 else α k * a k * b k) ≤
      P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P := by
  calc
    _ ≤ ∑ k : ι, α k * a k * b k := by
      apply Finset.sum_le_sum
      intro k hk
      by_cases hkj : k = j
      · subst k
        rw [ite_eq_left (by rfl)]
        exact mul_nonneg (mul_nonneg (hα j) (ha j)) (hb j)
      · rw [ite_eq_right hkj]
    _ ≤ P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P :=
      weighted_product_sum_le_two_groups α a b S T P O abar hP hO habar
        hsum hα hαST hS hS' hT hT' hC ha hb hdisj

/-- Bound the off-diagonal Hessian product term by splitting positions into
the two disjoint update groups and their complement. -/
theorem fourPoint_cab_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (B : BilinearLogit (E := E)) (j : ι)
    (x00 x10 x01 x11 : ι → E) (S T : Finset ι)
    (ρ P O Q Q' abar : ℝ)
    (hdata : FourPointGroupEnvelopes B j x00 x10 x01 x11 S T ρ P O Q Q' abar)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hdisj : Disjoint S T)
    (u t : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    (∑ k : ι, if k = j then 0 else
      weight B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
        (FourPoint.fourPointW x00 x10 x01 x11 u t) k *
        ‖FourPoint.fourPointA x00 x10 k‖ *
        ‖((1 - u) • FourPoint.fourPointB x00 x01 +
          u • FourPoint.fourPointB' x10 x11) k‖) ≤
      P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P := by
  classical
  let q := FourPoint.fourPointW x00 x10 x01 x11 u t j
  let x := FourPoint.fourPointW x00 x10 x01 x11 u t
  let a := FourPoint.fourPointA x00 x10
  let c := fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
    u • FourPoint.fourPointB' x10 x11 k
  have huIcc : u ∈ Set.Icc (0 : ℝ) 1 := hu
  have huc : 1 - u ∈ Set.Icc (0 : ℝ) 1 := by constructor <;> linarith [hu.1, hu.2]
  have hmixT : ∀ k ∈ T, ‖c k‖ ≤ O := by
    intro k hk
    exact norm_segment_mix_le (FourPoint.fourPointB x00 x01 k)
      (FourPoint.fourPointB' x10 x11 k) u O hu hO
      (hdata.bGroup k hk) (hdata.b'Group k hk)
  have hmixOut : ∀ k ∉ T, ‖c k‖ ≤ P := by
    intro k hk
    exact norm_segment_mix_le (FourPoint.fourPointB x00 x01 k)
      (FourPoint.fourPointB' x10 x11 k) u P hu hP
      (hdata.bOutside k hk) (hdata.b'Outside k hk)
  have haS : ∀ k ∈ S, ‖a k‖ ≤ O := hdata.aGroup
  have hbS : ∀ k ∈ S, ‖c k‖ ≤ P := by
    intro k hk
    apply hmixOut k
    intro hkt
    exact (Finset.disjoint_left.mp hdisj) hk hkt
  have haT : ∀ k ∈ T, ‖a k‖ ≤ P := by
    intro k hkt
    apply hdata.aOutside k
    intro hks
    exact (Finset.disjoint_left.mp hdisj) hks hkt
  have hbT : ∀ k ∈ T, ‖c k‖ ≤ O := hmixT
  have houtside : ∀ k ∉ S ∪ T, ‖a k‖ ≤ P ∧ ‖c k‖ ≤ P := by
    intro k hk
    have hks : k ∉ S := fun hs => hk (Finset.mem_union_left T hs)
    have hkt : k ∉ T := fun ht => hk (Finset.mem_union_right S ht)
    exact ⟨hdata.aOutside k hks, hmixOut k hkt⟩
  exact weighted_offdiag_product_sum_le_two_groups
    (fun k => weight B q x k) (fun k => ‖a k‖) (fun k => ‖c k‖)
    j S T P O abar hP hO hbar (sum_weight_eq_one B q x)
    (fun k => le_of_lt (weight_pos B q x k))
    (fun k hk => hdata.weightW u hu t ht k hk)
    haS hbS haT hbT houtside
    (fun k => norm_nonneg (a k)) (fun k => norm_nonneg (c k)) hdisj

/-- Assemble the four-point integral estimate for one head from the group
envelopes. The distinguished position uses the large local bound exactly when
it belongs to the corresponding update group. -/
theorem head_fourPoint_group_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (B : BilinearLogit (E := E)) (V : E →L[ℝ] E) (j : ι)
    (x00 x10 x01 x11 : ι → E) (S T : Finset ι)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (_hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hdisj : Disjoint S T)
    (hdata : FourPointGroupEnvelopes B j x00 x10 x01 x11 S T ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff (head_state_output B V j) x00 x10 x01 x11‖ ≤
      (2 * R * β * ρ ^ 2 * (if j ∈ S ∪ T then Q' else Q) +
        R * (1 + 2 * β * ρ ^ 2) *
          (Q + ((S ∪ T).card : ℝ) * abar * Q')) +
      (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
        (4 * (if j ∈ S then O else P) * (if j ∈ T then O else P) +
          2 * (if j ∈ S then O else P) * (P + (T.card : ℝ) * abar * O) +
          2 * (if j ∈ T then O else P) * (P + (S.card : ℝ) * abar * O) +
          (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
          (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O)) := by
  classical
  let rj := if j ∈ S ∪ T then Q' else Q
  let rw := Q + ((S ∪ T).card : ℝ) * abar * Q'
  let aj := if j ∈ S then O else P
  let bj := if j ∈ T then O else P
  let sa := P + (S.card : ℝ) * abar * O
  let sb := P + (T.card : ℝ) * abar * O
  let cab := P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P
  have hrj : ‖FourPoint.fourPointR x00 x10 x01 x11 j‖ ≤ rj := by
    by_cases hj : j ∈ S ∪ T
    · simpa [rj, hj] using hdata.rGroup j hj
    · simpa [rj, hj] using hdata.rOutside j hj
  have haj : ‖FourPoint.fourPointA x00 x10 j‖ ≤ aj := by
    by_cases hj : j ∈ S
    · simpa [aj, hj] using hdata.aGroup j hj
    · simpa [aj, hj] using hdata.aOutside j hj
  have hbj : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      ‖((1 - u) • FourPoint.fourPointB x00 x01 +
        u • FourPoint.fourPointB' x10 x11) j‖ ≤ bj := by
    intro u hu
    by_cases hj : j ∈ T
    · simpa [bj, hj] using norm_segment_mix_le
        (FourPoint.fourPointB x00 x01 j) (FourPoint.fourPointB' x10 x11 j)
        u O hu hO (hdata.bGroup j hj) (hdata.b'Group j hj)
    · simpa [bj, hj] using norm_segment_mix_le
        (FourPoint.fourPointB x00 x01 j) (FourPoint.fourPointB' x10 x11 j)
        u P hu hP (hdata.bOutside j hj) (hdata.b'Outside j hj)
  have hja : 0 ≤ aj := by dsimp [aj]; split <;> assumption
  have hjb : 0 ≤ bj := by dsimp [bj]; split <;> assumption
  have hsa : 0 ≤ sa := by dsimp [sa]; positivity
  have hrw : ∀ u ∈ Set.Icc (0 : ℝ) 1,
      (∑ k : ι, weight B (FourPoint.fourPointY x01 x11 u j)
        (FourPoint.fourPointY x01 x11 u) k *
        ‖FourPoint.fourPointR x00 x10 x01 x11 k‖) ≤ rw := by
    intro u hu
    simpa [rw] using fourPoint_remainder_weighted_bound B j x00 x10 x01 x11
      S T ρ P O Q Q' abar hdata hQ hbar u hu
  have hsaBound : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
        (FourPoint.fourPointW x00 x10 x01 x11 u t)
        (FourPoint.fourPointA x00 x10) j ≤ sa := by
    intro u hu t ht
    simpa [sa] using fourPoint_sigma_A_bound B j x00 x10 x01 x11
      S T ρ P O Q Q' abar hdata hP hbar u t hu ht
  have hsbBound : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      head_sigma B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
        (FourPoint.fourPointW x00 x10 x01 x11 u t)
        (fun k => (1 - u) • FourPoint.fourPointB x00 x01 k +
          u • FourPoint.fourPointB' x10 x11 k) j ≤ sb := by
    intro u hu t ht
    simpa [sb] using fourPoint_sigma_C_bound B j x00 x10 x01 x11
      S T ρ P O Q Q' abar hdata hP hO hbar u t hu ht
  have hcab : ∀ u ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      (∑ k : ι, if k = j then 0 else
        weight B (FourPoint.fourPointW x00 x10 x01 x11 u t j)
          (FourPoint.fourPointW x00 x10 x01 x11 u t) k *
          ‖FourPoint.fourPointA x00 x10 k‖ *
          ‖(fun m => (1 - u) • FourPoint.fourPointB x00 x01 m +
            u • FourPoint.fourPointB' x10 x11 m) k‖) ≤ cab := by
    intro u hu t ht
    simpa [cab] using fourPoint_cab_bound B j x00 x10 x01 x11
      S T ρ P O Q Q' abar hdata hP hO hbar hdisj u t hu ht
  simpa [rj, rw, aj, bj, sa, sb, cab] using
    head_state_output_fourPoint_norm_le B V j x00 x10 x01 x11
      R β ρ hR hβ hρ hV hB rj rw aj bj sa sb cab hja hjb hsa
      hdata.stateY hdata.stateW hrj hrw haj hbj hsaBound hsbBound hcab



omit [NormedSpace ℝ Y] in
/-- Mixed differences distribute over a residual map plus a finite sum of head
maps. This is the exact algebraic form of the layer decomposition used before
applying the one-head integral estimate. -/
theorem mixedDiff_residual_sum_eq (heads : Finset κ)
    (R : X → Y) (F : κ → X → Y)
    (x00 x10 x01 x11 : X) :
    FourPoint.mixedDiff (fun x => R x + ∑ h ∈ heads, F h x)
        x00 x10 x01 x11 =
      FourPoint.mixedDiff R x00 x10 x01 x11 +
        ∑ h ∈ heads, FourPoint.mixedDiff (F h) x00 x10 x01 x11 := by
  simp only [FourPoint.mixedDiff]
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib]
  abel

omit [NormedSpace ℝ Y] in
/-- The norm of a layer mixed difference is bounded by the residual mixed
difference plus the sum of the head mixed-difference norms. -/
theorem mixedDiff_residual_sum_norm_le (heads : Finset κ)
    (R : X → Y) (F : κ → X → Y)
    (x00 x10 x01 x11 : X) :
    ‖FourPoint.mixedDiff (fun x => R x + ∑ h ∈ heads, F h x)
        x00 x10 x01 x11‖ ≤
      ‖FourPoint.mixedDiff R x00 x10 x01 x11‖ +
        ∑ h ∈ heads, ‖FourPoint.mixedDiff (F h) x00 x10 x01 x11‖ := by
  rw [mixedDiff_residual_sum_eq]
  calc
    _ ≤ ‖FourPoint.mixedDiff R x00 x10 x01 x11‖ +
        ‖∑ h ∈ heads, FourPoint.mixedDiff (F h) x00 x10 x01 x11‖ := norm_add_le _ _
    _ ≤ _ := add_le_add (le_rfl)
      (norm_sum_le heads (fun h => FourPoint.mixedDiff (F h) x00 x10 x01 x11))

omit [NormedSpace ℝ Y] in
/-- Bound a residual layer plus finitely many heads from a residual estimate
and per-head mixed-difference bounds. -/
theorem layer_mixedDiff_bound_of_head_bounds (heads : Finset κ)
    (R : X → Y) (F : κ → X → Y)
    (x00 x10 x01 x11 : X) (D : ℝ) (C : κ → ℝ)
    (hR : ‖FourPoint.mixedDiff R x00 x10 x01 x11‖ ≤ D)
    (hF : ∀ h ∈ heads,
      ‖FourPoint.mixedDiff (F h) x00 x10 x01 x11‖ ≤ C h) :
    ‖FourPoint.mixedDiff (fun x => R x + ∑ h ∈ heads, F h x)
      x00 x10 x01 x11‖ ≤ D + ∑ h ∈ heads, C h := by
  calc
    _ ≤ ‖FourPoint.mixedDiff R x00 x10 x01 x11‖ +
        ∑ h ∈ heads, ‖FourPoint.mixedDiff (F h) x00 x10 x01 x11‖ :=
      mixedDiff_residual_sum_norm_le heads R F x00 x10 x01 x11
    _ ≤ D + ∑ h ∈ heads, C h := by
      apply add_le_add hR
      exact Finset.sum_le_sum fun h hh => hF h hh

omit [NormedSpace ℝ Y] in
/-- Uniform specialization: a layer with `H` heads adds at most `H` times the
common one-head bound to the residual mixed difference. -/
theorem layer_mixedDiff_bound_uniform (heads : Finset κ)
    (R : X → Y) (F : κ → X → Y)
    (x00 x10 x01 x11 : X) (D C : ℝ)
    (hR : ‖FourPoint.mixedDiff R x00 x10 x01 x11‖ ≤ D)
    (hF : ∀ h ∈ heads,
      ‖FourPoint.mixedDiff (F h) x00 x10 x01 x11‖ ≤ C) :
    ‖FourPoint.mixedDiff (fun x => R x + ∑ h ∈ heads, F h x)
      x00 x10 x01 x11‖ ≤ D + (heads.card : ℝ) * C := by
  calc
    _ ≤ D + ∑ h ∈ heads, C :=
      layer_mixedDiff_bound_of_head_bounds heads R F x00 x10 x01 x11
        D (fun _ => C) hR (fun h hh => hF h hh)
    _ = D + (heads.card : ℝ) * C := by simp

/-- Apply the grouped one-head estimate to every head of a residual layer.
The residual contributes exactly its input mixed difference; each head is
bounded uniformly from the same group envelope. -/
theorem attention_layer_group_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {ι κ : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (heads : Finset κ) (B : κ → BilinearLogit (E := E))
    (V : κ → E →L[ℝ] E) (j : ι)
    (x00 x10 x01 x11 : ι → E) (S T : Finset ι)
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hV : ∀ h ∈ heads, ‖V h‖ ≤ R)
    (hB : ∀ h ∈ heads, ‖B h‖ ≤ β) (hdisj : Disjoint S T)
    (hdata : ∀ h ∈ heads,
      FourPointGroupEnvelopes (B h) j x00 x10 x01 x11 S T ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff
      (fun x : ι → E => x j + ∑ h ∈ heads, head_state_output (B h) (V h) j x)
      x00 x10 x01 x11‖ ≤
      ‖FourPoint.mixedDiff (fun x : ι → E => x j) x00 x10 x01 x11‖ +
      (heads.card : ℝ) *
        ((2 * R * β * ρ ^ 2 * (if j ∈ S ∪ T then Q' else Q) +
          R * (1 + 2 * β * ρ ^ 2) *
            (Q + ((S ∪ T).card : ℝ) * abar * Q')) +
         (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (4 * (if j ∈ S then O else P) * (if j ∈ T then O else P) +
            2 * (if j ∈ S then O else P) * (P + (T.card : ℝ) * abar * O) +
            2 * (if j ∈ T then O else P) * (P + (S.card : ℝ) * abar * O) +
            (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
            (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O))) := by
  classical
  let Chead :=
    (2 * R * β * ρ ^ 2 * (if j ∈ S ∪ T then Q' else Q) +
      R * (1 + 2 * β * ρ ^ 2) * (Q + ((S ∪ T).card : ℝ) * abar * Q')) +
    (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
      (4 * (if j ∈ S then O else P) * (if j ∈ T then O else P) +
        2 * (if j ∈ S then O else P) * (P + (T.card : ℝ) * abar * O) +
        2 * (if j ∈ T then O else P) * (P + (S.card : ℝ) * abar * O) +
        (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
        (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O))
  have hHeads : ∀ h ∈ heads,
      ‖FourPoint.mixedDiff (head_state_output (B h) (V h) j)
        x00 x10 x01 x11‖ ≤ Chead := by
    intro h hh
    simpa [Chead] using head_fourPoint_group_bound (B h) (V h) j
      x00 x10 x01 x11 S T R β ρ P O Q Q' abar hR hβ hρ hP hO hQ hQ'
      hbar (hV h hh) (hB h hh) hdisj (hdata h hh)
  simpa [Chead] using layer_mixedDiff_bound_uniform heads
    (fun x : ι → E => x j)
    (fun h => fun x => head_state_output (B h) (V h) j x)
    x00 x10 x01 x11
    ‖FourPoint.mixedDiff (fun x : ι → E => x j) x00 x10 x01 x11‖ Chead
    le_rfl hHeads


end AttentionHead

end
