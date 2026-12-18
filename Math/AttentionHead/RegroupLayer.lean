module

import all Math.AttentionHead.MaskedSoftmax
import all Math.AttentionHead.RegroupScalar
public import Math.AttentionHead.RegroupMasked

/-! # Regrouped mixed differences of one causal residual attention layer -/

public section
noncomputable section
namespace AttentionHead.Regroup

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Same inputs as causalMaskedLayer_fourPoint_envelope_step. No normalization
by the group mass is needed, even for empty groups. -/
theorem layer_step
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : CausalMaskedLayerConfig E N κ)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hbar : 0 ≤ abar)
    (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ L.heads, ‖L.values h‖ ≤ R)
    (hB : ∀ h ∈ L.heads, ‖L.logits h‖ ≤ β)
    (hAlpha : 2 * Real.exp (2 * β * ρ ^ 2) / (N : ℝ) ≤ abar)
    (hSsize : S.card ≤ μ) (hTsize : T.card ≤ μ)
    (hSlate : ∀ k ∈ S, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hTlate : ∀ k ∈ T, (N : ℝ) / 2 ≤ (k.val : ℝ) + 1)
    (hST : Disjoint S T)
    (hx00 : ∀ k, ‖x00 k‖ ≤ ρ) (hx10 : ∀ k, ‖x10 k‖ ≤ ρ)
    (hx01 : ∀ k, ‖x01 k‖ ≤ ρ) (hx11 : ∀ k, ‖x11 k‖ ≤ ρ)
    (hEarly : ∀ j : Fin N, (j.val : ℝ) + 1 < (N : ℝ) / 2 →
      (∀ k ≤ j, x10 k = x00 k) ∧
      (∀ k ≤ j, x01 k = x00 k) ∧
      (∀ k ≤ j, x11 k = x00 k)) :
    let P := causalFourPointP S T x00 x10 x01 x11
    let Q := causalFourPointQ S T x00 x10 x01 x11
    let Q' := causalFourPointQ' S T x00 x10 x01 x11
    let O := 2 * ρ
    let a := (μ : ℝ) * abar
    let K := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
    let K' := 2 * R * (1 + 2 * β * ρ ^ 2)
    let M := P + a * O
    let D := P ^ 2 + 2 * a * O * P
    causalFourPointP S T
        (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
        (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) ≤
      P + (L.heads.card : ℝ) *
        (2 * R * (1 + 2 * β * ρ ^ 2) *
          (P + (μ : ℝ) * abar * O)) ∧
    causalFourPointQ S T
        (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
        (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) ≤
      Q + (L.heads.card : ℝ) * (K' * (Q + a * Q') +
        outside K K (K / 2) (K / 2) P M D) ∧
    causalFourPointQ' S T
        (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
        (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) ≤
      Q' + (L.heads.card : ℝ) * (2 * K' * Q' + K' * Q +
        inside K K (K / 2) (K / 2) P M D O) := by
  intro P Q Q' O a K K' M D
  have original := causalMaskedLayer_fourPoint_envelope_step hN L x00 x10 x01 x11 S T μ
    R β ρ abar hR hβ hρ hbar hsmall hV hB hAlpha hSsize hTsize hSlate hTlate hST
    hx00 hx10 hx01 hx11 hEarly
  refine ⟨original.1, ?_⟩
  have hscalar := causalFourPointScalars_nonneg S T x00 x10 x01 x11
  rcases hscalar with ⟨hP, hQ, hQ'⟩
  have hO : 0 ≤ O := by dsimp [O]; positivity
  have hPO : P ≤ O := by
    dsimp [P, O]
    exact causalFourPointP_le_two_radius hN ρ S T x00 x10 x01 x11
      hx00 hx10 hx01 hx11
  have hdirs := causalFourPoint_directions_le_two_radius ρ
    x00 x10 x01 x11 hx00 hx10 hx01 hx11
  rcases hdirs with ⟨hAall, _hA'all, hBall, hB'all⟩
  have hpos := causalFourPointScalars_bound_positions S T x00 x10 x01 x11
  rcases hpos with ⟨hAout, _hA'out, hBout, hB'out, hRout, hRgroup⟩
  let co := K' * (Q + a * Q') + outside K K (K / 2) (K / 2) P M D
  let ci := 2 * K' * Q' + K' * Q + inside K K (K / 2) (K / 2) P M D O
  have ha : 0 ≤ a := by positivity [a]
  have hK : 0 ≤ K := by positivity [K]
  have hK' : 0 ≤ K' := by positivity [K']
  have hM : 0 ≤ M := by positivity [M]
  have hD : 0 ≤ D := by positivity [D]
  have hco : 0 ≤ co := by unfold co outside; positivity
  have hci : 0 ≤ ci := by unfold ci inside; positivity
  have late (j : Fin N) (hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1) :
      ‖FourPoint.mixedDiff (fun x => causalMaskedLayerMap L x j) x00 x10 x01 x11‖ ≤
        (if j ∈ S ∪ T then Q' else Q) +
          (L.heads.card : ℝ) * (if j ∈ S ∪ T then ci else co) := by
    have hdata := causalMaskedLayer_fourPointEnvelopes_of_bounds hN j hmid L
      x00 x10 x01 x11 S T ρ P O Q Q' abar β hρ hβ hAlpha hST hB
      hx00 hx10 hx01 hx11 hRgroup hRout (fun k _ => hAall k) hAout
      (fun k _ => hBall k) hBout (fun k _ => hB'all k) hB'out
    let v := causalVisiblePrefix j
    let jv : {k // k ∈ v} := ⟨j, self_mem_causalVisiblePrefix j⟩
    let U := restrictGroupToVisible v S
    let W := restrictGroupToVisible v T
    have hu : U.card ≤ μ := (restrictGroupToVisible_card_le v S).trans hSsize
    have hw : W.card ≤ μ := (restrictGroupToVisible_card_le v T).trans hTsize
    have hj : jv ∈ U ∪ W ↔ j ∈ S ∪ T := by
      simp only [U, W, Finset.mem_union, mem_restrictGroupToVisible, jv]
    refine layer_mixedDiff_bound_uniform L.heads (fun x : Fin N → E => x j)
      (fun h => maskedHeadStateOutput (L.logits h) (L.values h) j v)
      x00 x10 x01 x11 _ _ ?_ ?_
    · have heq : FourPoint.mixedDiff (fun x : Fin N → E => x j) x00 x10 x01 x11 =
          FourPoint.fourPointR x00 x10 x01 x11 j := by
        simp [FourPoint.mixedDiff, FourPoint.fourPointR, FourPoint.upperIncrement]
        abel
      rw [heq]
      split
      · exact hRgroup j ‹_›
      · exact hRout j ‹_›
    intro h hh
    have hb := mixed_raw (L.logits h) (L.values h) j v jv.property x00 x10 x01 x11 U W
      R β ρ P O Q Q' abar a hR hβ hρ hP hO hQ hbar (hV h hh) (hB h hh)
      (restrictGroupToVisible_disjoint v S T hST) ha hPO
      (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hu) hbar)
      (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hw) hbar) (hdata h hh)
    have heq : maskedHeadStateOutput (L.logits h) (L.values h) j v =
        maskedHeadStateOutput_restricted v (L.logits h) (L.values h) j jv.property :=
      funext (maskedHeadStateOutput_eq_restricted v _ _ j jv.property)
    rw [heq]
    refine hb.trans ?_
    dsimp only [jv] at hj
    by_cases hm : j ∈ S ∪ T
    · simp only [ite_eq_left hm, ite_eq_left (hj.mpr hm)]
      have hg := two_group_gradient_polynomial_le_group U W μ R β ρ Q Q' abar
        hu hw hR hβ hρ hQ hQ' hbar hsmall
      unfold ci
      refine add_le_add (hg.trans ?_) le_rfl
      unfold K'
      exact le_of_eq (by ring)
    · simp only [ite_eq_right hm, ite_eq_right (mt hj.mp hm)]
      exact add_le_add (two_group_gradient_polynomial_le_outside U W μ R β ρ Q Q' abar
        hu hw hR hβ hρ hQ hQ' hbar) le_rfl
  have eqR (j : Fin N) : FourPoint.fourPointR
      (causalMaskedLayerMap L x00) (causalMaskedLayerMap L x10)
      (causalMaskedLayerMap L x01) (causalMaskedLayerMap L x11) j =
      FourPoint.mixedDiff (fun x => causalMaskedLayerMap L x j) x00 x10 x01 x11 := by
    simp [FourPoint.mixedDiff, FourPoint.fourPointR, FourPoint.upperIncrement]
    abel
  constructor
  · unfold causalFourPointQ
    apply causalPositionEnvelope_le _ _ (Q + (L.heads.card : ℝ) * co) (by positivity)
    intro j hj
    rw [eqR]
    by_cases hmid : (N : ℝ) / 2 ≤ (j.val : ℝ) + 1
    · simpa only [ite_eq_right hj] using late j hmid
    · obtain ⟨h10, h01, h11⟩ := hEarly j (lt_of_not_ge hmid)
      rw [causalMaskedLayerMap_fourPoint_eq_zero_of_prefix_eq
        L j x00 x10 x01 x11 h10 h01 h11, norm_zero]
      positivity
  · unfold causalFourPointQ'
    apply causalPositionEnvelope_le _ _ (Q' + (L.heads.card : ℝ) * ci) (by positivity)
    intro j hj
    rw [eqR]
    have hmid := (Finset.mem_union.mp hj).elim (hSlate j) (hTlate j)
    simpa only [ite_eq_left hj] using late j hmid

end AttentionHead.Regroup
