/-
Copyright (c) 2026 Tatiana Zobnina. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tatiana Zobnina
-/
module

public import Math.AttentionHead.PointerChasing

/-!
# Encoder-side pointer chasing

This module models the encoder as full, unmasked self-attention and records
the corresponding pointer-chasing margin/minimum statement and quantitative
encoder propagation estimate. The unmasked layer induction is separate from
the decoder's causal argument and has no late-position hypotheses.
-/

public section

noncomputable section

namespace AttentionHead

/-- Parameters for one full-attention residual encoder layer. -/
structure EncoderLayerConfig (E : Type*)
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (κ : Type*) [DecidableEq κ] where
  heads : Finset κ
  logits : κ → BilinearLogit (E := E)
  values : κ → E →L[ℝ] E

/-- One unmasked residual encoder layer. Every query attends to all positions. -/
def encoderLayerMap {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (L : EncoderLayerConfig E κ) (x : Fin N → E) : Fin N → E :=
  fun j => x j + ∑ h ∈ L.heads,
    head_state_output (L.logits h) (L.values h) j x

/-- Run a depth-varying stack of full-attention encoder layers. -/
def encoderNetworkState {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (x : Fin N → E) : ℕ → Fin N → E
  | 0 => x
  | n + 1 => encoderLayerMap (layers n) (encoderNetworkState layers x n)

-- The softmax bound requires a local `Nonempty (Fin N)` instance; the witness
-- is used only to discharge that mathematical nonemptiness obligation.
set_option linter.style.haveILetI false in
/-- Full attention has `N` visible keys at every query. The uniform-logit
weight estimate therefore has no decoder factor of two. -/
theorem encoderWeight_le_exp_div_length {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} (hN : 0 < N) (B : BilinearLogit (E := E))
    (q : E) (x : Fin N → E) (k : Fin N) (β ρ : ℝ)
    (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hB : ‖B‖ ≤ β)
    (hq : ‖q‖ ≤ ρ) (hx : ∀ j, ‖x j‖ ≤ ρ) :
    weight B q x k ≤ Real.exp (2 * β * ρ ^ 2) / (N : ℝ) := by
  letI : Nonempty (Fin N) := ⟨⟨0, by omega⟩⟩
  have h := weight_le_exp_two_mul_sq_div_card B q x k β ρ
    hβ hρ hB hq hx
  simpa using h

/-- The encoder small-parameter condition follows from the same length
assumption, with `abar = exp(Δ)/N` and the two update groups. -/
theorem encoder_alpha_small_of_length {N : ℕ} (hN : 0 < N)
    (Delta : ℝ) (hLength : 4 * Real.exp Delta ≤ (N : ℝ)) :
    (2 : ℝ) * (Real.exp Delta / (N : ℝ)) ≤ 1 := by
  have hNpos : 0 < (N : ℝ) := by exact_mod_cast hN
  have hexp : 0 ≤ Real.exp Delta := le_of_lt (Real.exp_pos _)
  have hratio : Real.exp Delta / (N : ℝ) ≤ 1 / 4 := by
    rw [div_le_iff₀ hNpos]
    nlinarith [hLength]
  nlinarith [hratio]

@[simp] theorem encoderNetworkState_zero {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ) (x : Fin N → E) :
    encoderNetworkState layers x 0 = x := by
  simp [encoderNetworkState]

@[simp] theorem encoderNetworkState_succ {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {N : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ) (x : Fin N → E) (n : ℕ) :
    encoderNetworkState layers x (n + 1) =
      encoderLayerMap (layers n) (encoderNetworkState layers x n) := by
  simp [encoderNetworkState]

/-- One full-attention encoder layer has the same radius growth as a masked
layer: each head output is a convex softmax average of value vectors. -/
theorem encoderLayerMap_norm_le {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} [Nonempty (Fin N)] {κ : Type*} [DecidableEq κ]
    (L : EncoderLayerConfig E κ) (x : Fin N → E)
    (R ρ : ℝ) (hR : 0 ≤ R) (hρ : 0 ≤ ρ)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hx : ∀ k, ‖x k‖ ≤ ρ) (j : Fin N) :
    ‖encoderLayerMap L x j‖ ≤ ρ + (L.heads.card : ℝ) * (R * ρ) := by
  have hHeads : ∀ h ∈ L.heads,
      ‖head_state_output (L.logits h) (L.values h) j x‖ ≤ R * ρ := by
    intro h hh
    rw [head_state_output_eq_output]
    exact output_norm_le (L.logits h) (L.values h) (x j) x R ρ hR hρ
      (hV h hh) hx
  calc
    ‖encoderLayerMap L x j‖ ≤ ‖x j‖ +
        ‖∑ h ∈ L.heads,
          head_state_output (L.logits h) (L.values h) j x‖ := norm_add_le _ _
    _ ≤ ρ + ∑ h ∈ L.heads,
          ‖head_state_output (L.logits h) (L.values h) j x‖ := by
      exact add_le_add (hx j) (norm_sum_le _ _)
    _ ≤ ρ + (L.heads.card : ℝ) * (R * ρ) := by
      apply add_le_add le_rfl
      calc
        _ ≤ ∑ h ∈ L.heads, R * ρ := Finset.sum_le_sum fun h hh => hHeads h hh
        _ = (L.heads.card : ℝ) * (R * ρ) := by simp

/-- Propagate the radius recurrence through the full encoder stack. -/
theorem encoderNetworkState_radius_bound {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} [Nonempty (Fin N)] {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ) (x : Fin N → E)
    (radius R : ℕ → ℝ) (hR : ∀ n, 0 ≤ R n)
    (hV : ∀ n h, h ∈ (layers n).heads → ‖(layers n).values h‖ ≤ R n)
    (hradius : ∀ n, radius (n + 1) = radius n +
      ((layers n).heads.card : ℝ) * (R n * radius n))
    (hrho : ∀ n, 0 ≤ radius n) (hx : ∀ k, ‖x k‖ ≤ radius 0) :
    ∀ n k, ‖encoderNetworkState layers x n k‖ ≤ radius n := by
  intro n
  induction n with
  | zero =>
      intro k
      simpa [encoderNetworkState] using hx k
  | succ n ih =>
      intro k
      rw [encoderNetworkState_succ]
      calc
        ‖encoderLayerMap (layers n) (encoderNetworkState layers x n) k‖ ≤
            radius n + ((layers n).heads.card : ℝ) * (R n * radius n) :=
          encoderLayerMap_norm_le (layers n) (encoderNetworkState layers x n)
            (R n) (radius n) (hR n) (hrho n) (hV n) ih k
        _ = radius (n + 1) := (hradius n).symm

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Full-attention encoder first-difference layer step. Unlike the decoder
version, every query uses all `N` keys, so the input weight hypothesis is
`exp(2βρ²)/N ≤ abar`, with no late-position premise. -/
theorem encoderLayer_first_difference_group_bound {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} (hN : 0 < N) {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : EncoderLayerConfig E κ) (x0 x1 : Fin N → E)
    (S : Finset (Fin N)) (μ : ℕ) (R β ρ P O abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hbar : 0 ≤ abar)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (hAlpha : Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ)
    (hx0 : ∀ k, ‖x0 k‖ ≤ ρ) (hx1 : ∀ k, ‖x1 k‖ ≤ ρ)
    (hgroup : ∀ k ∈ S, ‖x1 k - x0 k‖ ≤ O)
    (houtside : ∀ k ∉ S, ‖x1 k - x0 k‖ ≤ P) :
    ∀ j ∉ S,
      ‖encoderLayerMap L x1 j - encoderLayerMap L x0 j‖ ≤
        P + (L.heads.card : ℝ) *
          (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O)) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  letI : Nonempty (Fin N) := ⟨⟨0, by omega⟩⟩
  intro j hj
  have hHeads : ∀ h ∈ L.heads,
      ‖head_state_output (L.logits h) (L.values h) j x1 -
        head_state_output (L.logits h) (L.values h) j x0‖ ≤
          2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O) := by
    intro h hh
    apply head_state_output_first_difference_group_bound
      (L.logits h) (L.values h) j x0 x1 S μ R β ρ P O abar
      hR hβ hρ hP hO hbar (hV h hh) (hB h hh) hSsize hj hx0 hx1
      hgroup houtside
    intro u hu k hk
    have hpath (m : Fin N) :
        ‖FourPoint.lowerPath x0 x1 u m‖ ≤ ρ := by
      simpa [FourPoint.lowerPath] using
        norm_segment_mix_le (x0 m) (x1 m) u ρ hu hρ (hx0 m) (hx1 m)
    exact (encoderWeight_le_exp_div_length hN (L.logits h)
      (FourPoint.lowerPath x0 x1 u j)
      (FourPoint.lowerPath x0 x1 u) k β ρ hβ hρ (hB h hh)
      (hpath j) hpath).trans hAlpha
  have hsplit : encoderLayerMap L x1 j - encoderLayerMap L x0 j =
      (x1 j - x0 j) + ∑ h ∈ L.heads,
        (head_state_output (L.logits h) (L.values h) j x1 -
          head_state_output (L.logits h) (L.values h) j x0) := by
    simp only [encoderLayerMap, Finset.sum_sub_distrib]
    abel
  rw [hsplit]
  calc
    _ ≤ ‖x1 j - x0 j‖ +
        ‖∑ h ∈ L.heads,
          (head_state_output (L.logits h) (L.values h) j x1 -
            head_state_output (L.logits h) (L.values h) j x0)‖ := norm_add_le _ _
    _ ≤ P + ∑ h ∈ L.heads,
          ‖head_state_output (L.logits h) (L.values h) j x1 -
            head_state_output (L.logits h) (L.values h) j x0‖ := by
      exact add_le_add (houtside j hj) (norm_sum_le _ _)
    _ ≤ P + (L.heads.card : ℝ) *
          (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O)) := by
      apply add_le_add le_rfl
      calc
        _ ≤ ∑ h ∈ L.heads,
            2 * R * (1 + 2 * β * ρ ^ 2) *
              (P + (μ : ℝ) * abar * O) :=
          Finset.sum_le_sum fun h hh => hHeads h hh
        _ = _ := by simp

/-- The explicit per-head mixed-difference polynomial from the unmasked
group-envelope estimate. Keeping it named makes the positional split
(`j ∈ S ∪ T` versus `j ∉ S ∪ T`) visible at encoder call sites. -/
def encoderOneLayerMixedHeadBound {N : ℕ} (j : Fin N) (S T : Finset (Fin N))
    (R β ρ P O Q Q' abar : ℝ) : ℝ :=
  (2 * R * β * ρ ^ 2 * (if j ∈ S ∪ T then Q' else Q) +
    R * (1 + 2 * β * ρ ^ 2) *
      (Q + ((S ∪ T).card : ℝ) * abar * Q')) +
  (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
    (4 * (if j ∈ S then O else P) * (if j ∈ T then O else P) +
      2 * (if j ∈ S then O else P) * (P + (T.card : ℝ) * abar * O) +
      2 * (if j ∈ T then O else P) * (P + (S.card : ℝ) * abar * O) +
      (P ^ 2 + ((S.card : ℝ) + T.card) * abar * O * P) +
      (P + (S.card : ℝ) * abar * O) * (P + (T.card : ℝ) * abar * O))

/-- Compact the raw unmasked per-head polynomial outside both edited groups.
This is the `Q`-position case of the published recurrence. -/
theorem encoderOneLayerMixedHeadBound_le_outside {N : ℕ}
    (j : Fin N) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hQ' : 0 ≤ Q') (hbar : 0 ≤ abar)
    (hjS : j ∉ S) (hjT : j ∉ T) :
    encoderOneLayerMixedHeadBound j S T R β ρ P O Q Q' abar ≤
      2 * R * (1 + 2 * β * ρ ^ 2) * (Q + (μ : ℝ) * abar * Q') +
        10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (P + (μ : ℝ) * abar * O) ^ 2 := by
  have hgrad := two_group_gradient_polynomial_le_outside S T μ R β ρ Q Q' abar
    hS hT hR hβ hρ hQ hQ' hbar
  have hhess := two_group_hessian_polynomial_le S T μ P O abar
    hS hT hP hO hbar
  have hcoef : 0 ≤ 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2) := by positivity
  have hjU : j ∉ S ∪ T := by simp [hjS, hjT]
  have hcompact := add_le_add hgrad
    (mul_le_mul_of_nonneg_left hhess hcoef)
  rw [encoderOneLayerMixedHeadBound]
  simp only [ite_eq_right hjS, ite_eq_right hjT, ite_eq_right hjU]
  nlinarith [hcompact]

/-- Compact the raw unmasked per-head polynomial when the query lies in the
first edited group. -/
theorem encoderOneLayerMixedHeadBound_le_groupS {N : ℕ}
    (j : Fin N) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hQ' : 0 ≤ Q') (hbar : 0 ≤ abar)
    (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hST : Disjoint S T) (hjS : j ∈ S) :
    encoderOneLayerMixedHeadBound j S T R β ρ P O Q Q' abar ≤
      4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q +
        13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          O * (P + (μ : ℝ) * abar * O) := by
  have hgrad := two_group_gradient_polynomial_le_group S T μ R β ρ Q Q' abar
    hS hT hR hβ hρ hQ hQ' hbar hsmall
  have hhess := two_group_hessian_polynomial_le_group S T μ P O abar
    hS hT hP hO hbar hPO hsmall
  have hcoef : 0 ≤ 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2) := by positivity
  have hjT : j ∉ T := (Finset.disjoint_left.mp hST) hjS
  have hcompact := add_le_add hgrad
    (mul_le_mul_of_nonneg_left hhess hcoef)
  rw [encoderOneLayerMixedHeadBound]
  simp only [ite_eq_left hjS, ite_eq_right hjT,
    ite_eq_left (Finset.mem_union_left T hjS)]
  nlinarith [hcompact]

/-- Symmetric compact form when the query lies in the second edited group. -/
theorem encoderOneLayerMixedHeadBound_le_groupT {N : ℕ}
    (j : Fin N) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ P O Q Q' abar : ℝ)
    (hS : S.card ≤ μ) (hT : T.card ≤ μ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hQ' : 0 ≤ Q') (hbar : 0 ≤ abar)
    (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hST : Disjoint S T) (hjT : j ∈ T) :
    encoderOneLayerMixedHeadBound j S T R β ρ P O Q Q' abar ≤
      4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q +
        13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          O * (P + (μ : ℝ) * abar * O) := by
  have hgrad := two_group_gradient_polynomial_le_group T S μ R β ρ Q Q' abar
    hT hS hR hβ hρ hQ hQ' hbar hsmall
  rw [Finset.union_comm T S] at hgrad
  have hhess := two_group_hessian_polynomial_le_group T S μ P O abar
    hT hS hP hO hbar hPO hsmall
  have hcoef : 0 ≤ 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2) := by positivity
  have hjS : j ∉ S := by
    intro h
    exact (Finset.disjoint_left.mp hST) h hjT
  have hcompact := add_le_add hgrad
    (mul_le_mul_of_nonneg_left hhess hcoef)
  rw [encoderOneLayerMixedHeadBound]
  simp only [ite_eq_left hjT, ite_eq_right hjS,
    ite_eq_left (Finset.mem_union_right S hjT)]
  nlinarith [hcompact]

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Unmasked one-layer mixed-difference step, directly from the generic
full-softmax group-envelope estimate in `LayerBounds.lean`. -/
theorem encoderLayer_mixed_difference_bound {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} [Nonempty (Fin N)] {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : EncoderLayerConfig E κ) (j : Fin N)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N))
    (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (hST : Disjoint S T)
    (hdata : ∀ h ∈ L.heads,
      FourPointGroupEnvelopes (L.logits h) j x00 x10 x01 x11
        S T ρ P O Q Q' abar) :
    ‖FourPoint.mixedDiff (fun x => encoderLayerMap L x j)
        x00 x10 x01 x11‖ ≤
      ‖FourPoint.mixedDiff (fun x => x j) x00 x10 x01 x11‖ +
        (L.heads.card : ℝ) *
          encoderOneLayerMixedHeadBound j S T R β ρ P O Q Q' abar := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  simpa [encoderLayerMap, encoderOneLayerMixedHeadBound] using
    attention_layer_group_bound L.heads L.logits L.values j
      x00 x10 x01 x11 S T R β ρ P O Q Q' abar
      hR hβ hρ hP hO hQ hQ' hbar hV hB hST hdata

/-- Build every head's unmasked four-point envelopes from the actual finite
scalar envelopes `P,Q,Q'` and radius bounds on the four corner states. -/
theorem encoderFourPoint_group_envelopes {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} [Nonempty (Fin N)] {κ : Type*} [DecidableEq κ]
    (L : EncoderLayerConfig E κ) (x00 x10 x01 x11 : Fin N → E)
    (j : Fin N) (S T : Finset (Fin N)) (ρ O abar β : ℝ)
    (hρ : 0 ≤ ρ) (hO : 2 * ρ ≤ O) (hβ : 0 ≤ β)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (hAlpha : Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (h00 : ∀ k, ‖x00 k‖ ≤ ρ) (h10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (h01 : ∀ k, ‖x01 k‖ ≤ ρ) (h11 : ∀ k, ‖x11 k‖ ≤ ρ) :
    ∀ h ∈ L.heads,
      FourPointGroupEnvelopes (L.logits h) j
        x00 x10 x01 x11 S T ρ
        (causalFourPointP S T x00 x10 x01 x11) O
        (causalFourPointQ S T x00 x10 x01 x11)
        (causalFourPointQ' S T x00 x10 x01 x11) abar := by
  classical
  intro h hh
  have hpos := causalFourPointScalars_bound_positions S T x00 x10 x01 x11
  rcases hpos with ⟨hAout, hA'out, hBout, hB'out, hRout, hRgroup⟩
  have hdirs := causalFourPoint_directions_le_two_radius ρ
    x00 x10 x01 x11 h00 h10 h01 h11
  rcases hdirs with ⟨hA, hA', hBdir, hB'dir⟩
  exact fourPointGroupEnvelopes_of_corner_bounds (L.logits h) j
    x00 x10 x01 x11 S T ρ
    (causalFourPointP S T x00 x10 x01 x11) O
    (causalFourPointQ S T x00 x10 x01 x11)
    (causalFourPointQ' S T x00 x10 x01 x11) abar β hρ hβ (hB h hh)
    (by simpa using hAlpha)
    h00 h10 h01 h11
    (fun k hk => hRgroup k hk) (fun k hk => hRout k hk)
    (fun k hk => (hA k).trans hO) (fun k hk => hAout k hk)
    (fun k hk => (hBdir k).trans hO) (fun k hk => hBout k hk)
    (fun k hk => (hB'dir k).trans hO) (fun k hk => hB'out k hk)

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Compact unmasked mixed-difference transition for one encoder layer. The
`Q` estimate applies outside the changed groups; `Q'` applies on their union.
The per-head envelopes are derived internally from the corner radii and the
current finite `P,Q,Q'` scalars. -/
theorem encoderLayer_mixed_difference_compact {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} (hN : 0 < N) {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : EncoderLayerConfig E κ) (x00 x10 x01 x11 : Fin N → E)
    (S T : Finset (Fin N)) (μ : ℕ) (R β ρ P O Q Q' abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q) (hQ' : 0 ≤ Q')
    (hbar : 0 ≤ abar) (hOeq : O = 2 * ρ)
    (hPdef : P = causalFourPointP S T x00 x10 x01 x11)
    (hQdef : Q = causalFourPointQ S T x00 x10 x01 x11)
    (hQ'def : Q' = causalFourPointQ' S T x00 x10 x01 x11)
    (hPO : P ≤ O) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (hAlpha : Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hST : Disjoint S T)
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ) :
    (∀ j ∉ S ∪ T,
      ‖FourPoint.mixedDiff (fun x => encoderLayerMap L x j)
        x00 x10 x01 x11‖ ≤
        Q + (L.heads.card : ℝ) *
          ((2 * R * (1 + 2 * β * ρ ^ 2)) *
              (Q + (μ : ℝ) * abar * Q') +
            10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
              (P + (μ : ℝ) * abar * O) ^ 2)) ∧
    (∀ j ∈ S ∪ T,
      ‖FourPoint.mixedDiff (fun x => encoderLayerMap L x j)
        x00 x10 x01 x11‖ ≤
        Q' + (L.heads.card : ℝ) *
          (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
            2 * R * (1 + 2 * β * ρ ^ 2) * Q +
            13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
              O * (P + (μ : ℝ) * abar * O))) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  letI : Nonempty (Fin N) := ⟨⟨0, by omega⟩⟩
  have hpos := causalFourPointScalars_bound_positions S T x00 x10 x01 x11
  have hheadCard : 0 ≤ (L.heads.card : ℝ) := by positivity
  have hOρ : 2 * ρ ≤ O := by rw [hOeq]
  have houtside : ∀ j ∉ S ∪ T,
      ‖FourPoint.mixedDiff (fun x => encoderLayerMap L x j)
        x00 x10 x01 x11‖ ≤
        Q + (L.heads.card : ℝ) *
          ((2 * R * (1 + 2 * β * ρ ^ 2)) *
              (Q + (μ : ℝ) * abar * Q') +
            10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
              (P + (μ : ℝ) * abar * O) ^ 2) := by
    intro j hj
    have hjS : j ∉ S := fun hs => hj (Finset.mem_union_left T hs)
    have hjT : j ∉ T := fun ht => hj (Finset.mem_union_right S ht)
    have hdataActual := encoderFourPoint_group_envelopes L
      x00 x10 x01 x11 j S T ρ O abar β hρ hOρ hβ hB (by
        simpa using hAlpha) (hx00) (hx10) (hx01) (hx11)
    have hdata : ∀ h ∈ L.heads,
        FourPointGroupEnvelopes (L.logits h) j x00 x10 x01 x11
          S T ρ P O Q Q' abar := by
      intro h hh
      simpa [hPdef, hQdef, hQ'def] using hdataActual h hh
    have hraw := encoderLayer_mixed_difference_bound L j
      x00 x10 x01 x11 S T R β ρ P O Q Q' abar
      hR hβ hρ hP hO hQ hQ' hbar hV hB hST hdata
    have hpoly := encoderOneLayerMixedHeadBound_le_outside
      j S T μ R β ρ P O Q Q' abar hSsize hTsize hR hβ hρ hP hO hQ hQ'
      hbar hjS hjT
    have hbase : ‖FourPoint.mixedDiff (fun x => x j) x00 x10 x01 x11‖ ≤ Q := by
      have hEq : FourPoint.mixedDiff (fun x : Fin N → E => x j)
          x00 x10 x01 x11 = FourPoint.fourPointR x00 x10 x01 x11 j := by
        simp [FourPoint.mixedDiff, FourPoint.fourPointR,
          FourPoint.upperIncrement]
        abel
      rw [hEq]
      simpa [hQdef] using hpos.2.2.2.2.1 j hj
    have hterm := mul_le_mul_of_nonneg_left hpoly hheadCard
    have hcombined := add_le_add hbase hterm
    nlinarith [hraw, hcombined]
  have hgroup : ∀ j ∈ S ∪ T,
      ‖FourPoint.mixedDiff (fun x => encoderLayerMap L x j)
        x00 x10 x01 x11‖ ≤
        Q' + (L.heads.card : ℝ) *
          (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
            2 * R * (1 + 2 * β * ρ ^ 2) * Q +
            13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
              O * (P + (μ : ℝ) * abar * O)) := by
    intro j hj
    have hdataActual := encoderFourPoint_group_envelopes L
      x00 x10 x01 x11 j S T ρ O abar β hρ hOρ hβ hB (by
        simpa using hAlpha) hx00 hx10 hx01 hx11
    have hdata : ∀ h ∈ L.heads,
        FourPointGroupEnvelopes (L.logits h) j x00 x10 x01 x11
          S T ρ P O Q Q' abar := by
      intro h hh
      simpa [hPdef, hQdef, hQ'def] using hdataActual h hh
    have hraw := encoderLayer_mixed_difference_bound L j
      x00 x10 x01 x11 S T R β ρ P O Q Q' abar
      hR hβ hρ hP hO hQ hQ' hbar hV hB hST hdata
    have hpoly : encoderOneLayerMixedHeadBound j S T R β ρ P O Q Q' abar ≤
        4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
          2 * R * (1 + 2 * β * ρ ^ 2) * Q +
          13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            O * (P + (μ : ℝ) * abar * O) := by
      rcases Finset.mem_union.mp hj with hjS | hjT
      · exact encoderOneLayerMixedHeadBound_le_groupS j S T μ R β ρ P O Q Q'
          abar hSsize hTsize hR hβ hρ hP hO hQ hQ' hbar hPO hsmall hST hjS
      · exact encoderOneLayerMixedHeadBound_le_groupT j S T μ R β ρ P O Q Q'
          abar hSsize hTsize hR hβ hρ hP hO hQ hQ' hbar hPO hsmall hST hjT
    have hEq : FourPoint.mixedDiff (fun x : Fin N → E => x j)
        x00 x10 x01 x11 = FourPoint.fourPointR x00 x10 x01 x11 j := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR,
        FourPoint.upperIncrement]
      abel
    have hbase : ‖FourPoint.mixedDiff (fun x => x j)
        x00 x10 x01 x11‖ ≤ Q' := by
      rw [hEq]
      simpa [hQ'def] using hpos.2.2.2.2.2 j hj
    have hterm := mul_le_mul_of_nonneg_left hpoly hheadCard
    have hcombined := add_le_add hbase hterm
    nlinarith [hraw, hcombined]
  exact ⟨houtside, hgroup⟩

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Full unmasked one-layer recurrence for the actual finite encoder
envelopes `P,Q,Q'`. This is the scalar step of Lemma 7.2, with no causal
early-agreement or late-position assumptions. -/
theorem encoderLayer_fourPoint_envelope_step {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} (hN : 0 < N) {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : EncoderLayerConfig E κ) (x00 x10 x01 x11 : Fin N → E)
    (S T : Finset (Fin N)) (μ : ℕ) (R β ρ abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hbar : 0 ≤ abar)
    (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (hAlpha : Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hST : Disjoint S T)
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ) :
    let P := causalFourPointP S T x00 x10 x01 x11
    let Q := causalFourPointQ S T x00 x10 x01 x11
    let Q' := causalFourPointQ' S T x00 x10 x01 x11
    causalFourPointP S T (encoderLayerMap L x00) (encoderLayerMap L x10)
        (encoderLayerMap L x01) (encoderLayerMap L x11) ≤
      P + (L.heads.card : ℝ) *
        (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * (2 * ρ))) ∧
    causalFourPointQ S T (encoderLayerMap L x00) (encoderLayerMap L x10)
        (encoderLayerMap L x01) (encoderLayerMap L x11) ≤
      Q + (L.heads.card : ℝ) *
        ((2 * R * (1 + 2 * β * ρ ^ 2)) * (Q + (μ : ℝ) * abar * Q') +
          10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            (P + (μ : ℝ) * abar * (2 * ρ)) ^ 2) ∧
    causalFourPointQ' S T (encoderLayerMap L x00) (encoderLayerMap L x10)
        (encoderLayerMap L x01) (encoderLayerMap L x11) ≤
      Q' + (L.heads.card : ℝ) *
        (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
          2 * R * (1 + 2 * β * ρ ^ 2) * Q +
          13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
            (2 * ρ) * (P + (μ : ℝ) * abar * (2 * ρ))) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  dsimp
  let P := causalFourPointP S T x00 x10 x01 x11
  let Q := causalFourPointQ S T x00 x10 x01 x11
  let Q' := causalFourPointQ' S T x00 x10 x01 x11
  let O := 2 * ρ
  have hscalar := causalFourPointScalars_nonneg S T x00 x10 x01 x11
  have hP : 0 ≤ P := hscalar.1
  have hQ : 0 ≤ Q := hscalar.2.1
  have hQ' : 0 ≤ Q' := hscalar.2.2
  have hO : 0 ≤ O := by dsimp [O]; positivity
  have hPO : P ≤ O := by
    dsimp [P, O]
    exact causalFourPointP_le_two_radius hN ρ S T x00 x10 x01 x11
      hx00 hx10 hx01 hx11
  have hdirs := causalFourPoint_directions_le_two_radius ρ
    x00 x10 x01 x11 hx00 hx10 hx01 hx11
  have hpos := causalFourPointScalars_bound_positions S T x00 x10 x01 x11
  let Pnext := P + (L.heads.card : ℝ) *
    (2 * R * (1 + 2 * β * ρ ^ 2) * (P + (μ : ℝ) * abar * O))
  have hPnext : 0 ≤ Pnext := by dsimp [Pnext]; positivity
  have hPstep₁ : ∀ j ∉ S,
      ‖encoderLayerMap L x10 j - encoderLayerMap L x00 j‖ ≤ Pnext := by
    intro j hj
    have hgroup : ∀ k ∈ S, ‖x10 k - x00 k‖ ≤ O := by
      intro k hk
      simpa [O, FourPoint.fourPointA] using hdirs.1 k
    have hout : ∀ k ∉ S, ‖x10 k - x00 k‖ ≤ P := by
      intro k hk
      simpa [FourPoint.fourPointA] using hpos.1 k hk
    have h := encoderLayer_first_difference_group_bound hN L x00 x10 S μ
      R β ρ P O abar hR hβ hρ hP hO hbar hV hB hAlpha hSsize
      hx00 hx10 hgroup hout j hj
    simpa [Pnext] using h
  have hPstep₂ : ∀ j ∉ S,
      ‖encoderLayerMap L x11 j - encoderLayerMap L x01 j‖ ≤ Pnext := by
    intro j hj
    have hgroup : ∀ k ∈ S, ‖x11 k - x01 k‖ ≤ O := by
      intro k hk
      simpa [O, FourPoint.fourPointA] using hdirs.2.1 k
    have hout : ∀ k ∉ S, ‖x11 k - x01 k‖ ≤ P := by
      intro k hk
      simpa [FourPoint.fourPointA] using hpos.2.1 k hk
    have h := encoderLayer_first_difference_group_bound hN L x01 x11 S μ
      R β ρ P O abar hR hβ hρ hP hO hbar hV hB hAlpha hSsize
      hx01 hx11 hgroup hout j hj
    simpa [Pnext] using h
  have hPstep₃ : ∀ j ∉ T,
      ‖encoderLayerMap L x01 j - encoderLayerMap L x00 j‖ ≤ Pnext := by
    intro j hj
    have hgroup : ∀ k ∈ T, ‖x01 k - x00 k‖ ≤ O := by
      intro k hk
      simpa [O, FourPoint.fourPointB] using hdirs.2.2.1 k
    have hout : ∀ k ∉ T, ‖x01 k - x00 k‖ ≤ P := by
      intro k hk
      simpa [P, FourPoint.fourPointB] using hpos.2.2.1 k hk
    have h := encoderLayer_first_difference_group_bound hN L x00 x01 T μ
      R β ρ P O abar hR hβ hρ hP hO hbar hV hB hAlpha hTsize
      hx00 hx01 hgroup hout j hj
    simpa [Pnext] using h
  have hPstep₄ : ∀ j ∉ T,
      ‖encoderLayerMap L x11 j - encoderLayerMap L x10 j‖ ≤ Pnext := by
    intro j hj
    have hgroup : ∀ k ∈ T, ‖x11 k - x10 k‖ ≤ O := by
      intro k hk
      simpa [O, FourPoint.fourPointB'] using hdirs.2.2.2 k
    have hout : ∀ k ∉ T, ‖x11 k - x10 k‖ ≤ P := by
      intro k hk
      simpa [P, FourPoint.fourPointB'] using hpos.2.2.2.1 k hk
    have h := encoderLayer_first_difference_group_bound hN L x10 x11 T μ
      R β ρ P O abar hR hβ hρ hP hO hbar hV hB hAlpha hTsize
      hx10 hx11 hgroup hout j hj
    simpa [Pnext] using h
  have hmixed := encoderLayer_mixed_difference_compact hN L
    x00 x10 x01 x11 S T μ R β ρ P O Q Q' abar
    hR hβ hρ hP hO hQ hQ' hbar rfl rfl rfl rfl hPO hsmall hV hB hAlpha
    hSsize hTsize
    hST hx00 hx10 hx01 hx11
  have hQnext : 0 ≤ Q + (L.heads.card : ℝ) *
      (2 * R * (1 + 2 * β * ρ ^ 2) * (Q + (μ : ℝ) * abar * Q') +
        10 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) *
          (P + (μ : ℝ) * abar * O) ^ 2) := by positivity
  have hQ'next : 0 ≤ Q' + (L.heads.card : ℝ) *
      (4 * R * (1 + 2 * β * ρ ^ 2) * Q' +
        2 * R * (1 + 2 * β * ρ ^ 2) * Q +
        13 * (4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)) * O *
          (P + (μ : ℝ) * abar * O)) := by positivity
  refine ⟨?_, ?_, ?_⟩
  · unfold causalFourPointP
    apply max_le
    · apply max_le
      · exact causalPositionEnvelope_le _ _ Pnext hPnext (by
          intro j hj
          simpa [FourPoint.fourPointA] using hPstep₁ j hj)
      · exact causalPositionEnvelope_le _ _ Pnext hPnext (by
          intro j hj
          simpa [FourPoint.fourPointA] using hPstep₂ j hj)
    · apply max_le
      · exact causalPositionEnvelope_le _ _ Pnext hPnext (by
          intro j hj
          simpa [FourPoint.fourPointB] using hPstep₃ j hj)
      · exact causalPositionEnvelope_le _ _ Pnext hPnext (by
          intro j hj
          simpa [FourPoint.fourPointB'] using hPstep₄ j hj)
  · unfold causalFourPointQ
    apply causalPositionEnvelope_le _ _ _ hQnext
    intro j hj
    have hEq : FourPoint.mixedDiff (fun x : Fin N → E => encoderLayerMap L x j)
        x00 x10 x01 x11 = FourPoint.fourPointR
          (encoderLayerMap L x00) (encoderLayerMap L x10)
          (encoderLayerMap L x01) (encoderLayerMap L x11) j := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR, FourPoint.upperIncrement]
      abel
    rw [← hEq]
    simpa [Q, Q', P] using hmixed.1 j hj
  · unfold causalFourPointQ'
    apply causalPositionEnvelope_le _ _ _ hQ'next
    intro j hj
    have hEq : FourPoint.mixedDiff (fun x : Fin N → E => encoderLayerMap L x j)
        x00 x10 x01 x11 = FourPoint.fourPointR
          (encoderLayerMap L x00) (encoderLayerMap L x10)
          (encoderLayerMap L x01) (encoderLayerMap L x11) j := by
      simp [FourPoint.mixedDiff, FourPoint.fourPointR, FourPoint.upperIncrement]
      abel
    rw [← hEq]
    simpa [Q, Q', P] using hmixed.2 j hj

/-- Actual scalar four-point envelopes along the encoder trajectories. -/
noncomputable def encoderNetworkFourPointP {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointP S T
    (encoderNetworkState layers x00 n)
    (encoderNetworkState layers x10 n)
    (encoderNetworkState layers x01 n)
    (encoderNetworkState layers x11 n)

noncomputable def encoderNetworkFourPointQ {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointQ S T
    (encoderNetworkState layers x00 n)
    (encoderNetworkState layers x10 n)
    (encoderNetworkState layers x01 n)
    (encoderNetworkState layers x11 n)

noncomputable def encoderNetworkFourPointQ' {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E) (n : ℕ) : ℝ :=
  causalFourPointQ' S T
    (encoderNetworkState layers x00 n)
    (encoderNetworkState layers x10 n)
    (encoderNetworkState layers x01 n)
    (encoderNetworkState layers x11 n)

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Full depth-wise propagation for the actual four trajectories of an
unmasked encoder. The one-layer scalar step supplies Lemma 7.2's recurrences;
there are no causal late-position or early-agreement premises. -/
theorem encoderNetwork_fourPoint_propagation
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {N : ℕ} (hN : 0 < N) {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (μ : ℕ) (abar : ℝ) (R β ρ : ℕ → ℝ)
    (hbar : 0 ≤ abar) (hsmall : (μ : ℝ) * abar ≤ 1)
    (hR : ∀ n, 0 ≤ R n) (hβ : ∀ n, 0 ≤ β n) (hρ : ∀ n, 0 ≤ ρ n)
    (hV : ∀ n h, h ∈ (layers n).heads → ‖(layers n).values h‖ ≤ R n)
    (hB : ∀ n h, h ∈ (layers n).heads → ‖(layers n).logits h‖ ≤ β n)
    (hAlpha : ∀ n, Real.exp (2 * β n * ρ n ^ 2) / (N : ℝ) ≤ abar)
    (hRadiusStep : ∀ n, ρ (n + 1) = ρ n +
      ((layers n).heads.card : ℝ) * (R n * ρ n))
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0)
    (h10Initial : ∀ k ∉ S, x10 k = x00 k)
    (h01Initial : ∀ k ∉ T, x01 k = x00 k)
    (h11SInitial : ∀ k ∉ S, x11 k = x01 k)
    (h11TInitial : ∀ k ∉ T, x11 k = x10 k)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hST : Disjoint S T) :
    ∀ n,
      encoderNetworkFourPointP layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).1 * ((μ : ℝ) * abar) ∧
      encoderNetworkFourPointQ' layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).2.1 * ((μ : ℝ) * abar) ∧
      encoderNetworkFourPointQ layers S T x00 x10 x01 x11 n ≤
        (layerRecurrenceSequence
          (fun n => ((layers n).heads.card : ℝ))
          (fun n => 4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2))
          (fun n => 2 * ρ n) n).2.2 * ((μ : ℝ) * abar) ^ 2 := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  letI : Nonempty (Fin N) := ⟨⟨0, by omega⟩⟩
  have hzeros := causalFourPoint_initial_scalars_zero S T hST
    x00 x10 x01 x11 h10Initial h01Initial h11SInitial h11TInitial
  have hPzero : encoderNetworkFourPointP layers S T x00 x10 x01 x11 0 = 0 := by
    simpa [encoderNetworkFourPointP, encoderNetworkState_zero,
      causalFourPointP] using hzeros.1
  have hQzero : encoderNetworkFourPointQ layers S T x00 x10 x01 x11 0 = 0 := by
    simpa [encoderNetworkFourPointQ, encoderNetworkState_zero,
      causalFourPointQ] using hzeros.2.1
  have hQ'zero : encoderNetworkFourPointQ' layers S T x00 x10 x01 x11 0 = 0 := by
    simpa [encoderNetworkFourPointQ', encoderNetworkState_zero,
      causalFourPointQ'] using hzeros.2.2
  have hradius00 := encoderNetworkState_radius_bound
    layers x00 ρ R hR hV hRadiusStep hρ hx00
  have hradius10 := encoderNetworkState_radius_bound
    layers x10 ρ R hR hV hRadiusStep hρ hx10
  have hradius01 := encoderNetworkState_radius_bound
    layers x01 ρ R hR hV hRadiusStep hρ hx01
  have hradius11 := encoderNetworkState_radius_bound
    layers x11 ρ R hR hV hRadiusStep hρ hx11
  have hPstep : ∀ n,
      encoderNetworkFourPointP layers S T x00 x10 x01 x11 (n + 1) ≤
        encoderNetworkFourPointP layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            (2 * R n * (1 + 2 * β n * ρ n ^ 2) *
              (encoderNetworkFourPointP layers S T x00 x10 x01 x11 n +
                (μ : ℝ) * abar * (2 * ρ n))) := by
    intro n
    have hstep := encoderLayer_fourPoint_envelope_step hN (layers n)
      (encoderNetworkState layers x00 n) (encoderNetworkState layers x10 n)
      (encoderNetworkState layers x01 n) (encoderNetworkState layers x11 n)
      S T μ (R n) (β n) (ρ n) abar (hR n) (hβ n) (hρ n) hbar hsmall
      (hV n) (hB n) (hAlpha n) hSsize hTsize hST
      (hradius00 n) (hradius10 n) (hradius01 n) (hradius11 n)
    simpa [encoderNetworkFourPointP, encoderNetworkState_succ] using hstep.1
  have hQstep : ∀ n,
      encoderNetworkFourPointQ layers S T x00 x10 x01 x11 (n + 1) ≤
        encoderNetworkFourPointQ layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            ((2 * R n * (1 + 2 * β n * ρ n ^ 2)) *
                (encoderNetworkFourPointQ layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar *
                    encoderNetworkFourPointQ' layers S T x00 x10 x01 x11 n) +
              10 * (4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)) *
                (encoderNetworkFourPointP layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar * (2 * ρ n)) ^ 2) := by
    intro n
    have hstep := encoderLayer_fourPoint_envelope_step hN (layers n)
      (encoderNetworkState layers x00 n) (encoderNetworkState layers x10 n)
      (encoderNetworkState layers x01 n) (encoderNetworkState layers x11 n)
      S T μ (R n) (β n) (ρ n) abar (hR n) (hβ n) (hρ n) hbar hsmall
      (hV n) (hB n) (hAlpha n) hSsize hTsize hST
      (hradius00 n) (hradius10 n) (hradius01 n) (hradius11 n)
    simpa [encoderNetworkFourPointQ, encoderNetworkFourPointQ',
      encoderNetworkFourPointP, encoderNetworkState_succ] using hstep.2.1
  have hQ'step : ∀ n,
      encoderNetworkFourPointQ' layers S T x00 x10 x01 x11 (n + 1) ≤
        encoderNetworkFourPointQ' layers S T x00 x10 x01 x11 n +
          ((layers n).heads.card : ℝ) *
            (4 * R n * (1 + 2 * β n * ρ n ^ 2) *
                encoderNetworkFourPointQ' layers S T x00 x10 x01 x11 n +
              2 * R n * (1 + 2 * β n * ρ n ^ 2) *
                encoderNetworkFourPointQ layers S T x00 x10 x01 x11 n +
              13 * (4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)) *
                (2 * ρ n) *
                (encoderNetworkFourPointP layers S T x00 x10 x01 x11 n +
                  (μ : ℝ) * abar * (2 * ρ n))) := by
    intro n
    have hstep := encoderLayer_fourPoint_envelope_step hN (layers n)
      (encoderNetworkState layers x00 n) (encoderNetworkState layers x10 n)
      (encoderNetworkState layers x01 n) (encoderNetworkState layers x11 n)
      S T μ (R n) (β n) (ρ n) abar (hR n) (hβ n) (hρ n) hbar hsmall
      (hV n) (hB n) (hAlpha n) hSsize hTsize hST
      (hradius00 n) (hradius10 n) (hradius01 n) (hradius11 n)
    simpa [encoderNetworkFourPointQ, encoderNetworkFourPointQ',
      encoderNetworkFourPointP, encoderNetworkState_succ] using hstep.2.2
  let H : ℕ → ℝ := fun n => ((layers n).heads.card : ℝ)
  let K : ℕ → ℝ := fun n =>
    4 * R n * β n * ρ n * (1 + 2 * β n * ρ n ^ 2)
  let K' : ℕ → ℝ := fun n => 2 * R n * (1 + 2 * β n * ρ n ^ 2)
  let O : ℕ → ℝ := fun n => 2 * ρ n
  let P : ℕ → ℝ := encoderNetworkFourPointP layers S T x00 x10 x01 x11
  let Q : ℕ → ℝ := encoderNetworkFourPointQ layers S T x00 x10 x01 x11
  let Q' : ℕ → ℝ := encoderNetworkFourPointQ' layers S T x00 x10 x01 x11
  have hH : ∀ n, 0 ≤ H n := by intro n; dsimp [H]; positivity
  have hK : ∀ n, 0 ≤ K n := by
    intro n
    have := hR n
    have := hβ n
    have := hρ n
    dsimp [K]
    positivity
  have hK' : ∀ n, 0 ≤ K' n := by intro n; have := hR n; have := hβ n; dsimp [K']; positivity
  have hO : ∀ n, 0 ≤ O n := by intro n; have := hρ n; dsimp [O]; positivity
  have hscalars : ∀ n, 0 ≤ P n ∧ 0 ≤ Q n ∧ 0 ≤ Q' n := by
    intro n
    exact causalFourPointScalars_nonneg S T
      (encoderNetworkState layers x00 n) (encoderNetworkState layers x10 n)
      (encoderNetworkState layers x01 n) (encoderNetworkState layers x11 n)
  have hPlayer : ∀ n, P (n + 1) ≤ P n + H n * K' n *
      (P n + (μ : ℝ) * abar * O n) := by
    intro n
    simpa [P, H, K', O, mul_assoc] using hPstep n
  have hQlayer : ∀ n, Q (n + 1) ≤ Q n + H n *
      (K' n * (Q n + (μ : ℝ) * abar * Q' n) +
        10 * K n * (P n + (μ : ℝ) * abar * O n) ^ 2) := by
    intro n
    simpa [P, Q, Q', H, K, K', O, mul_assoc] using hQstep n
  have hQ'layer : ∀ n, Q' (n + 1) ≤ Q' n + H n *
      (2 * K' n * Q' n + K' n * Q n +
        13 * K n * O n * (P n + (μ : ℝ) * abar * O n)) := by
    intro n
    convert hQ'step n using 1; ring
  have hresult := propagate_layer_induction ((μ : ℝ) * abar) H K K' O P Q Q'
    (by positivity) hsmall hH hK hK' hO
    (fun n => (hscalars n).1) (fun n => (hscalars n).2.1)
    (fun n => (hscalars n).2.2) hPzero hQzero hQ'zero
    hPlayer hQ'layer hQlayer
  simpa [P, Q, Q', H, K, K', O] using hresult

/-- At an encoder answer position outside the edited groups, the final mixed
state difference is bounded by the propagated `Q` envelope. -/
theorem encoderNetwork_answer_mixedDiff_bound {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] {N : ℕ}
    {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (S T : Finset (Fin N)) (x00 x10 x01 x11 : Fin N → E)
    (star : Fin N) (L : ℕ) (hstar : star ∉ S ∪ T) :
    ‖FourPoint.mixedDiff
      (fun x => encoderNetworkState layers x L star)
      x00 x10 x01 x11‖ ≤
      encoderNetworkFourPointQ layers S T x00 x10 x01 x11 L := by
  have hpos := causalFourPointScalars_bound_positions S T
    (encoderNetworkState layers x00 L) (encoderNetworkState layers x10 L)
    (encoderNetworkState layers x01 L) (encoderNetworkState layers x11 L)
  have hEq : FourPoint.mixedDiff
      (fun x => encoderNetworkState layers x L star)
      x00 x10 x01 x11 = FourPoint.fourPointR
        (encoderNetworkState layers x00 L) (encoderNetworkState layers x10 L)
        (encoderNetworkState layers x01 L) (encoderNetworkState layers x11 L) star := by
    simp [FourPoint.mixedDiff, FourPoint.fourPointR, FourPoint.upperIncrement]
    abel
  rw [hEq]
  exact hpos.2.2.2.2.1 star hstar

/-- Uniform positive-margin correctness for the full-attention encoder on
the two-hop pointer-chasing task. -/
def PCEncoderMarginCorrect [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ) : Prop :=
  0 < gamma ∧
  ∀ (π : Fin n → Fin n) (s c : Fin n), c ≠ π (π s) →
    gamma ≤ readout (π (π s))
        (encoderNetworkState layers (pcInputState embed π s) L (Fin.last n)) -
      readout c (encoderNetworkState layers (pcInputState embed π s) L (Fin.last n))

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- End-to-end encoder half of Theorem 7 for two-hop pointer chasing. The
unmasked induction gives the four-times smaller constant than the decoder. -/
theorem pcEncoder_margin_bound [NormedAddCommGroup E] [NormedSpace ℝ E]
    [CompleteSpace E] {n : ℕ} (hn : 5 ≤ n)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (hρ : ∀ ℓ, 0 ≤ ρ ℓ)
    (hV : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).logits h‖ ≤ β ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) = ρ ℓ +
      ((layers ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCEncoderMarginCorrect layers embed readout L gamma) :
    gamma ≤ 2 *
      (layerRecurrenceSequence
        (fun ℓ => ((layers ℓ).heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  rcases pcChooseLatePositions hn with
    ⟨s, t₁, t₂, hst₁, hst₂, ht₁t₂, _, _, _⟩
  let π : Fin n → Fin n := fun j => j
  let x00 := pcInputState embed (pcBase π s t₁ t₂ t₁ t₂) s
  let x10 := pcInputState embed (pcSwitchS π s t₁ t₂ t₁ t₂) s
  let x01 := pcInputState embed (pcSwitchT π s t₁ t₂ t₁ t₂) s
  let x11 := pcInputState embed (pcSwitchST π s t₁ t₂ t₁ t₂) s
  let S := pcSGroup s
  let T := pcTGroup t₁ t₂
  have hLocal := pcInputSquare_full_locality embed π s t₁ t₂ t₁ t₂
  have hAnswer := pcAnswer_fourCorners π s t₁ t₂ t₁ t₂
    hst₁ hst₂ ht₁t₂
  have hwitness : ∃ w : E →L[ℝ] ℝ, ‖w‖ ≤ 2 ∧
      gamma ≤ w (encoderNetworkState layers x00 L (Fin.last n)) ∧
      w (encoderNetworkState layers x10 L (Fin.last n)) ≤ -gamma ∧
      w (encoderNetworkState layers x01 L (Fin.last n)) ≤ -gamma ∧
      gamma ≤ w (encoderNetworkState layers x11 L (Fin.last n)) := by
    apply pcReadout_fourCornerMargins readout t₁ t₂
      (encoderNetworkState layers x00 L (Fin.last n))
      (encoderNetworkState layers x10 L (Fin.last n))
      (encoderNetworkState layers x01 L (Fin.last n))
      (encoderNetworkState layers x11 L (Fin.last n)) gamma hReadout
    · have h := hSolve.2 (pcBase π s t₁ t₂ t₁ t₂) s t₂ (by
        simpa [hAnswer.1] using ht₁t₂.symm)
      simpa [x00, hAnswer.1] using h
    · have h := hSolve.2 (pcSwitchS π s t₁ t₂ t₁ t₂) s t₁ (by
        simpa [hAnswer.2.2.1] using ht₁t₂)
      simpa [x10, hAnswer.2.2.1] using h
    · have h := hSolve.2 (pcSwitchT π s t₁ t₂ t₁ t₂) s t₁ (by
        simpa [hAnswer.2.1] using ht₁t₂)
      simpa [x01, hAnswer.2.1] using h
    · have h := hSolve.2 (pcSwitchST π s t₁ t₂ t₁ t₂) s t₂ (by
        simpa [hAnswer.2.2.2] using ht₁t₂.symm)
      simpa [x11, hAnswer.2.2.2] using h
  rcases hwitness with ⟨w, hw, h00, h10, h01, h11⟩
  have hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀ k
  have hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀ k
  have hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀ k
  have hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀ k
  let abar : ℝ := Real.exp Delta / ((n + 1 : ℕ) : ℝ)
  have hN : 0 < n + 1 := by omega
  have hbar : 0 ≤ abar := by dsimp [abar]; positivity
  have hsmall : (2 : ℝ) * abar ≤ 1 := by
    simpa [abar] using encoder_alpha_small_of_length hN Delta hLength
  have hAlpha : ∀ ℓ, Real.exp (2 * β ℓ * ρ ℓ ^ 2) /
      (((n + 1 : ℕ) : ℝ)) ≤ abar := by
    intro ℓ
    have hExp := Real.exp_le_exp.mpr (hDelta ℓ)
    have hDen : 0 < (((n + 1 : ℕ) : ℝ)) := by exact_mod_cast hN
    dsimp [abar]
    exact div_le_div_of_nonneg_right hExp (le_of_lt hDen)
  have hprop := encoderNetwork_fourPoint_propagation hN layers S T
    x00 x10 x01 x11 2 abar R β ρ hbar hsmall hR hβ hρ hV hB hAlpha
    hRadiusStep hx00 hx10 hx01 hx11
    (by simpa [x10, x00, S] using hLocal.1)
    (by simpa [x01, x00, T] using hLocal.2.1)
    (by simpa [x11, x01, S] using hLocal.2.2.1)
    (by simpa [x11, x10, T] using hLocal.2.2.2)
    (by simp [S]) (by rw [pcTGroup_card t₁ t₂ ht₁t₂])
    (pcGroups_disjoint s t₁ t₂ hst₁ hst₂)
  have hQueryAux := pcQuery_notin_groups s t₁ t₂
  have hQuery : Fin.last n ∉ S ∪ T := by
    intro hk
    rcases Finset.mem_union.mp hk with hkS | hkT
    · exact hQueryAux.1 (by simpa [S] using hkS)
    · exact hQueryAux.2 (by simpa [T] using hkT)
  have hmix := encoderNetwork_answer_mixedDiff_bound layers S T
    x00 x10 x01 x11 (Fin.last n) L hQuery
  let theta := (layerRecurrenceSequence
    (fun ℓ => ((layers ℓ).heads.card : ℝ))
    (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
    (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
    (fun ℓ => 2 * ρ ℓ) L).2.2
  have hQbound : encoderNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      theta * ((2 : ℝ) * abar) ^ 2 := by
    simpa [theta] using (hprop L).2.2
  have hmargin := fourPoint_margin_le_half_mixedNorm
    (fun x => encoderNetworkState layers x L (Fin.last n))
    x00 x10 x01 x11 w gamma hw h00 h10 h01 h11
  have hfinal : gamma ≤ (1 / 2 : ℝ) *
      (theta * ((2 : ℝ) * abar) ^ 2) := by
    have hmixed' := le_trans hmix hQbound
    exact le_trans hmargin
      (mul_le_mul_of_nonneg_left hmixed' (by norm_num))
  dsimp [theta] at hfinal ⊢
  calc
    gamma ≤ (1 / 2 : ℝ) *
        ((layerRecurrenceSequence
          (fun ℓ => ((layers ℓ).heads.card : ℝ))
          (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * ρ ℓ) L).2.2 *
          (2 * abar) ^ 2) := hfinal
    _ = 2 *
        (layerRecurrenceSequence
          (fun ℓ => ((layers ℓ).heads.card : ℝ))
          (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * ρ ℓ) L).2.2 *
        Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
      dsimp [abar]
      rw [show (2 : ℝ) * Delta = Delta + Delta by ring, Real.exp_add]
      field_simp

/-- Mixed state difference for a four-corner pointer-chasing input square in
the encoder network. -/
def pcEncoderFourCornerMixedDiff [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ) (embed : PCToken n → E)
    (L : ℕ) (q : PCFourCornerSpec n) : E :=
  FourPoint.mixedDiff
    (fun x => encoderNetworkState layers x L (Fin.last n))
    (pcInputState embed (pcBase q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s)
    (pcInputState embed (pcSwitchS q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s)
    (pcInputState embed (pcSwitchT q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s)
    (pcInputState embed (pcSwitchST q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s)

/-- Encoder margin correctness implies the four-point lower bound and its
finite minimum version. The quantitative network estimate is given by
`pcEncoder_margin_bound` below. -/
theorem pcEncoderMargin_le_half_mixedDiff
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ) (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCEncoderMarginCorrect layers embed readout L gamma)
    (q : PCFourCornerSpec n) (hq : pcFourCornerValid q) :
    gamma ≤ (1 / 2 : ℝ) * ‖pcEncoderFourCornerMixedDiff layers embed L q‖ := by
  have hq' : q.s ≠ q.t₁ ∧ q.s ≠ q.t₂ ∧
      q.t₁ ≠ q.t₂ ∧ q.c₁ ≠ q.c₃ := by
    simpa [pcFourCornerValid] using hq
  rcases hq' with ⟨hs₁, hs₂, ht, hc⟩
  have hAnswer := pcAnswer_fourCorners q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃
    hs₁ hs₂ ht
  let x00 := pcInputState embed (pcBase q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x10 := pcInputState embed (pcSwitchS q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x01 := pcInputState embed (pcSwitchT q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x11 := pcInputState embed (pcSwitchST q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  have hmargin : ∃ w : E →L[ℝ] ℝ, ‖w‖ ≤ 2 ∧
      gamma ≤ w (encoderNetworkState layers x00 L (Fin.last n)) ∧
      w (encoderNetworkState layers x10 L (Fin.last n)) ≤ -gamma ∧
      w (encoderNetworkState layers x01 L (Fin.last n)) ≤ -gamma ∧
      gamma ≤ w (encoderNetworkState layers x11 L (Fin.last n)) := by
    apply pcReadout_fourCornerMargins readout q.c₁ q.c₃
      (encoderNetworkState layers x00 L (Fin.last n))
      (encoderNetworkState layers x10 L (Fin.last n))
      (encoderNetworkState layers x01 L (Fin.last n))
      (encoderNetworkState layers x11 L (Fin.last n)) gamma hReadout
    · have h := hSolve.2 (pcBase q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃)
        q.s q.c₃ (by simpa [hAnswer.1] using hc.symm)
      simpa [x00, hAnswer.1] using h
    · have h := hSolve.2 (pcSwitchS q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃)
        q.s q.c₁ (by simpa [hAnswer.2.2.1] using hc)
      simpa [x10, hAnswer.2.2.1] using h
    · have h := hSolve.2 (pcSwitchT q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃)
        q.s q.c₁ (by simpa [hAnswer.2.1] using hc)
      simpa [x01, hAnswer.2.1] using h
    · have h := hSolve.2 (pcSwitchST q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃)
        q.s q.c₃ (by simpa [hAnswer.2.2.2] using hc.symm)
      simpa [x11, hAnswer.2.2.2] using h
  rcases hmargin with ⟨w, hw, h00, h10, h01, h11⟩
  have h := fourPoint_margin_le_half_mixedNorm
    (fun x => encoderNetworkState layers x L (Fin.last n))
    x00 x10 x01 x11 w gamma hw h00 h10 h01 h11
  simpa [pcEncoderFourCornerMixedDiff, x00, x10, x01, x11] using h

theorem pcEncoder_margin_le_half_min
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ) (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCEncoderMarginCorrect layers embed readout L gamma)
    (hSpecs : (pcFourCornerSpecs n).Nonempty) :
    gamma ≤ (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf' hSpecs
      (fun q => ‖pcEncoderFourCornerMixedDiff layers embed L q‖) := by
  classical
  have hAll : ∀ q ∈ pcFourCornerSpecs n,
      2 * gamma ≤ ‖pcEncoderFourCornerMixedDiff layers embed L q‖ := by
    intro q hq
    have hvalid : pcFourCornerValid q := by
      exact (mem_pcFourCornerSpecs q).mp hq
    have h := pcEncoderMargin_le_half_mixedDiff layers embed readout L gamma
      hReadout hSolve q hvalid
    nlinarith [h]
  have hinf := Finset.le_inf' hSpecs
    (fun q => ‖pcEncoderFourCornerMixedDiff layers embed L q‖) hAll
  nlinarith [hinf]

/-- Size-specialized encoder minimum theorem; the finite family is
nonempty for the same `n ≥ 5` combinatorial reason as in the decoder. -/
theorem pcEncoder_margin_le_half_min_of_size
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} (hn : 5 ≤ n) {κ : Type*} [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma : ℝ) (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCEncoderMarginCorrect layers embed readout L gamma) :
    gamma ≤ (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
      (pcFourCornerSpecs_nonempty hn)
      (fun q => ‖pcEncoderFourCornerMixedDiff layers embed L q‖) := by
  exact pcEncoder_margin_le_half_min layers embed readout L gamma hReadout
    hSolve (pcFourCornerSpecs_nonempty hn)

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Quantitative upper bound on the finite minimum in the encoder branch.
It uses the unmasked propagation estimate and does not assume that the model
solves `PC_n`. -/
theorem pcEncoder_half_min_upper_bound_of_size
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {n : ℕ} (hn : 5 ≤ n) {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (embed : PCToken n → E) (L : ℕ) (Delta : ℝ)
    (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (hρ : ∀ ℓ, 0 ≤ ρ ℓ)
    (hV : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).logits h‖ ≤ β ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) = ρ ℓ +
      ((layers ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0) :
    (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
      (pcFourCornerSpecs_nonempty hn)
      (fun q => ‖pcEncoderFourCornerMixedDiff layers embed L q‖) ≤
      2 * (layerRecurrenceSequence
        (fun ℓ => ((layers ℓ).heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  rcases pcChooseLatePositions hn with
    ⟨s, t₁, t₂, hst₁, hst₂, ht₁t₂, _, _, _⟩
  let q : PCFourCornerSpec n := ⟨fun j => j, s, t₁, t₂, t₁, t₂⟩
  have hq : q ∈ pcFourCornerSpecs n := by
    apply (mem_pcFourCornerSpecs q).2
    exact ⟨hst₁, hst₂, ht₁t₂, ht₁t₂⟩
  let x00 := pcInputState embed (pcBase q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x10 := pcInputState embed (pcSwitchS q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x01 := pcInputState embed (pcSwitchT q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let x11 := pcInputState embed (pcSwitchST q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃) q.s
  let S := pcSGroup q.s
  let T := pcTGroup q.t₁ q.t₂
  have hLocal := pcInputSquare_full_locality embed q.pointer q.s q.t₁ q.t₂ q.c₁ q.c₃
  have hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ q.s (ρ 0) hEmbed hρ₀ k
  have hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ q.s (ρ 0) hEmbed hρ₀ k
  have hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ q.s (ρ 0) hEmbed hρ₀ k
  have hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0 := by
    intro k; exact pcInputState_radius_bound embed _ q.s (ρ 0) hEmbed hρ₀ k
  have hQueryAux := pcQuery_notin_groups q.s q.t₁ q.t₂
  have hQuery : Fin.last n ∉ S ∪ T := by
    intro hk
    rcases Finset.mem_union.mp hk with hkS | hkT
    · exact hQueryAux.1 (by simpa [S] using hkS)
    · exact hQueryAux.2 (by simpa [T] using hkT)
  let abar : ℝ := Real.exp Delta / ((n + 1 : ℕ) : ℝ)
  have hN : 0 < n + 1 := by omega
  have hbar : 0 ≤ abar := by dsimp [abar]; positivity
  have hsmall : (2 : ℝ) * abar ≤ 1 := by
    simpa [abar] using encoder_alpha_small_of_length hN Delta hLength
  have hAlpha : ∀ ℓ, Real.exp (2 * β ℓ * ρ ℓ ^ 2) /
      (((n + 1 : ℕ) : ℝ)) ≤ abar := by
    intro ℓ
    have hExp := Real.exp_le_exp.mpr (hDelta ℓ)
    have hDen : 0 < (((n + 1 : ℕ) : ℝ)) := by exact_mod_cast hN
    dsimp [abar]
    exact div_le_div_of_nonneg_right hExp (le_of_lt hDen)
  have hprop := encoderNetwork_fourPoint_propagation hN layers S T
    x00 x10 x01 x11 2 abar R β ρ hbar hsmall hR hβ hρ hV hB hAlpha
    hRadiusStep hx00 hx10 hx01 hx11
    (by simpa [x10, x00, S] using hLocal.1)
    (by simpa [x01, x00, T] using hLocal.2.1)
    (by simpa [x11, x01, S] using hLocal.2.2.1)
    (by simpa [x11, x10, T] using hLocal.2.2.2)
    (by simp [S]) (by rw [pcTGroup_card q.t₁ q.t₂ ht₁t₂])
    (pcGroups_disjoint q.s q.t₁ q.t₂ hst₁ hst₂)
  let theta := (layerRecurrenceSequence
    (fun ℓ => ((layers ℓ).heads.card : ℝ))
    (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
    (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
    (fun ℓ => 2 * ρ ℓ) L).2.2
  have hQ : encoderNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      theta * ((2 : ℝ) * abar) ^ 2 := by
    simpa [theta] using (hprop L).2.2
  have hMix := encoderNetwork_answer_mixedDiff_bound layers S T
    x00 x10 x01 x11 (Fin.last n) L hQuery
  have hSelected : ‖pcEncoderFourCornerMixedDiff layers embed L q‖ ≤
      4 * theta * Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
    have hEq : pcEncoderFourCornerMixedDiff layers embed L q =
        FourPoint.mixedDiff
          (fun x => encoderNetworkState layers x L (Fin.last n))
          x00 x10 x01 x11 := by
      simp [pcEncoderFourCornerMixedDiff, x00, x10, x01, x11]
    rw [hEq]
    calc
      _ ≤ theta * ((2 : ℝ) * abar) ^ 2 := le_trans hMix hQ
      _ = 4 * theta * Real.exp (2 * Delta) /
          (((n + 1 : ℕ) : ℝ) ^ 2) := by
        dsimp [abar]
        have hNne : (((n + 1 : ℕ) : ℝ)) ≠ 0 := by positivity
        rw [show (2 : ℝ) * Delta = Delta + Delta by ring, Real.exp_add]
        field_simp [hNne]
        ring
  have hinf := Finset.inf'_le
    (f := fun q => ‖pcEncoderFourCornerMixedDiff layers embed L q‖) hq
  calc
    (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
        (pcFourCornerSpecs_nonempty hn)
        (fun q => ‖pcEncoderFourCornerMixedDiff layers embed L q‖) ≤
      (1 / 2 : ℝ) * ‖pcEncoderFourCornerMixedDiff layers embed L q‖ :=
        mul_le_mul_of_nonneg_left hinf (by norm_num)
    _ ≤ (1 / 2 : ℝ) *
        (4 * theta * Real.exp (2 * Delta) /
          (((n + 1 : ℕ) : ℝ) ^ 2)) :=
        mul_le_mul_of_nonneg_left hSelected (by norm_num)
    _ = 2 * (layerRecurrenceSequence
        (fun ℓ => ((layers ℓ).heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
        dsimp [theta]
        ring

-- The proof needs a local Fintype derived from the proposition `Finite κ`.
set_option linter.style.haveILetI false in
/-- Full finite-minimum chain from Theorem 7 for the encoder branch. -/
theorem pcEncoder_theorem7_chain
    [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
    {n : ℕ} (hn : 5 ≤ n) {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → EncoderLayerConfig E κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (hρ : ∀ ℓ, 0 ≤ ρ ℓ)
    (hV : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (layers ℓ).heads → ‖(layers ℓ).logits h‖ ≤ β ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) = ρ ℓ +
      ((layers ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : PCEncoderMarginCorrect layers embed readout L gamma) :
    gamma ≤ (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
        (pcFourCornerSpecs_nonempty hn)
        (fun q => ‖pcEncoderFourCornerMixedDiff layers embed L q‖) ∧
      (1 / 2 : ℝ) * (pcFourCornerSpecs n).inf'
        (pcFourCornerSpecs_nonempty hn)
        (fun q => ‖pcEncoderFourCornerMixedDiff layers embed L q‖) ≤
        2 * (layerRecurrenceSequence
          (fun ℓ => ((layers ℓ).heads.card : ℝ))
          (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
          (fun ℓ => 2 * ρ ℓ) L).2.2 *
        Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  classical
  letI : Fintype κ := Fintype.ofFinite κ
  exact ⟨pcEncoder_margin_le_half_min_of_size hn layers embed readout L gamma
      hReadout hSolve,
    pcEncoder_half_min_upper_bound_of_size hn layers embed L Delta R β ρ
      hLength hDelta hR hβ hρ hV hB hRadiusStep hEmbed hρ₀⟩

end AttentionHead

end
