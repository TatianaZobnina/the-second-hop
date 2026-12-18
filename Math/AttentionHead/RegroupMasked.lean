module

import all Math.AttentionHead.MaskedSoftmax
import all Math.AttentionHead.RegroupScalar
public import Math.AttentionHead.RegroupHessian
public import Math.AttentionHead.RegroupScalar
public import Math.AttentionHead.MaskedSoftmax

/-! # Two-group bounds for the masked four-point Hessian integrand -/

public section
noncomputable section
namespace AttentionHead.Regroup

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {ι : Type*}

theorem masked_raw [Fintype ι]
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (S T : Finset {k // k ∈ visible})
    (R β ρ P O Q Q' abar a : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O)
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hdisj : Disjoint S T)
    (ha : 0 ≤ a) (hPO : P ≤ O)
    (hS : (S.card : ℝ) * abar ≤ a) (hT : (T.card : ℝ) * abar ≤ a)
    (hdata : FourPointGroupEnvelopes B ⟨j, hj⟩
      (restrictToVisible visible x00) (restrictToVisible visible x10)
      (restrictToVisible visible x01) (restrictToVisible visible x11)
      S T ρ P O Q Q' abar)
    (u t : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    let K := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
    let jv : {k // k ∈ visible} := ⟨j, hj⟩
    let H := ‖maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u t‖
    (jv ∉ S ∪ T → H ≤ outside K K (K / 2) (K / 2) P (P + a * O) (P ^ 2 + 2 * a * O * P)) ∧
    (jv ∈ S ∪ T → H ≤ inside K K (K / 2) (K / 2) P (P + a * O) (P ^ 2 + 2 * a * O * P) O) := by
  intro K jv H
  let x00v := restrictToVisible visible x00
  let x10v := restrictToVisible visible x10
  let x01v := restrictToVisible visible x01
  let x11v := restrictToVisible visible x11
  let wv := FourPoint.fourPointW x00v x10v x01v x11v u t
  let av := FourPoint.fourPointA x00v x10v
  let cv := fun k => (1 - u) • FourPoint.fourPointB x00v x01v k +
    u • FourPoint.fourPointB' x10v x11v k
  have hAcomm := restrict_fourPointA visible x00 x10
  have hWcomm := restrict_fourPointW visible x00 x10 x01 x11 u t
  have hCcomm :
      restrictToVisible visible
          ((1 - u) • FourPoint.fourPointB x00 x01 +
            u • FourPoint.fourPointB' x10 x11) = cv := by
    ext k
    rw [map_add, map_smul, map_smul, restrict_fourPointB,
      restrict_fourPointB']
    rfl
  let α := weight B (wv jv) wv
  have hw (k) : 0 ≤ α k := (weight_pos B (wv jv) wv k).le
  have hs : ∑ k, α k = 1 := sum_weight_eq_one B (wv jv) wv
  have hcT (k) (hk : k ∈ T) : ‖cv k‖ ≤ O := norm_segment_mix_le
    (FourPoint.fourPointB x00v x01v k) (FourPoint.fourPointB' x10v x11v k) u O hu hO
    (hdata.bGroup k hk) (hdata.b'Group k hk)
  have hcOut (k) (hk : k ∉ T) : ‖cv k‖ ≤ P := norm_segment_mix_le
    (FourPoint.fourPointB x00v x01v k) (FourPoint.fourPointB' x10v x11v k) u P hu hP
    (hdata.bOutside k hk) (hdata.b'Outside k hk)
  have hmA : (∑ k, α k * ‖av k‖) ≤ P + a * O :=
    (weighted_norm_sum_le_group α av S P O abar hP hbar hs hw
      (fun k hk => hdata.weightW u hu t ht k (Finset.mem_union_left T hk))
      hdata.aGroup hdata.aOutside).trans (by gcongr)
  have hmC : (∑ k, α k * ‖cv k‖) ≤ P + a * O :=
    (weighted_norm_sum_le_group α cv T P O abar hP hbar hs hw
      (fun k hk => hdata.weightW u hu t ht k (Finset.mem_union_right S hk))
      hcT hcOut).trans (by gcongr)
  have hd : (∑ k, α k * ‖av k‖ * ‖cv k‖) ≤ P ^ 2 + 2 * a * O * P := by
    refine (weighted_product_sum_le_two_groups α (fun k => ‖av k‖) (fun k => ‖cv k‖)
      S T P O abar hP hO hbar hs hw (hdata.weightW u hu t ht) hdata.aGroup
      (fun k hk => hcOut k (Finset.disjoint_left.mp hdisj hk))
      (fun k hk => hdata.aOutside k (Finset.disjoint_left.mp hdisj.symm hk)) hcT
      (fun k hk => ⟨hdata.aOutside k (fun h => hk (Finset.mem_union_left T h)),
        hcOut k (fun h => hk (Finset.mem_union_right S h))⟩)
      (fun _ => norm_nonneg _) (fun _ => norm_nonneg _) hdisj).trans ?_
    have hc : ((S.card : ℝ) + T.card) * abar ≤ 2 * a := by rw [add_mul]; linarith
    gcongr
  have hK : 0 ≤ K := by positivity [K]
  have hhalf : 0 ≤ K / 2 := by positivity
  have bound (A C : ℝ) (hA : ‖av jv‖ ≤ A) (hC : ‖cv jv‖ ≤ C) :
      H ≤ K * A * C + K * A * (P + a * O) + K * C * (P + a * O) +
        K / 2 * (P ^ 2 + 2 * a * O * P) + K / 2 * (P + a * O) * (P + a * O) := by
    have hA0 := (norm_nonneg _).trans hA
    have hC0 := (norm_nonneg _).trans hC
    have hm0 (v : {k // k ∈ visible} → E) : 0 ≤ ∑ k, α k * ‖v k‖ :=
      Finset.sum_nonneg fun k _ => mul_nonneg (hw k) (norm_nonneg _)
    have hma := hm0 av
    have hmc := hm0 cv
    unfold H
    rw [maskedFourPointHessianIntegrand, hWcomm, hAcomm, hCcomm]
    refine (hessian B V wv av cv jv R β ρ hR hβ hρ hV hB (hdata.stateW u hu t ht)).trans ?_
    gcongr
  constructor
  · intro hn
    refine (bound P P (hdata.aOutside jv (fun h => hn (Finset.mem_union_left T h)))
      (hcOut jv (fun h => hn (Finset.mem_union_right S h)))).trans ?_
    unfold outside
    exact le_of_eq (by ring)
  · intro hy
    unfold inside
    rcases Finset.mem_union.mp hy with hjS | hjT
    · refine (bound O P (hdata.aGroup jv hjS)
        (hcOut jv (Finset.disjoint_left.mp hdisj hjS))).trans ?_
      apply sub_nonneg.mp
      convert mul_nonneg (mul_nonneg hK (sub_nonneg.mpr hPO))
        (show 0 ≤ P + a * O by positivity) using 1
      ring
    · refine (bound P O (hdata.aOutside jv (Finset.disjoint_left.mp hdisj.symm hjT))
        (hcT jv hjT)).trans ?_
      apply sub_nonneg.mp
      convert mul_nonneg (mul_nonneg hK (sub_nonneg.mpr hPO))
        (show 0 ≤ P + a * O by positivity) using 1
      ring

theorem masked_scaled [Fintype ι]
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (S T : Finset {k // k ∈ visible})
    (R β ρ P O Q Q' abar a p : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O)
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hdisj : Disjoint S T)
    (ha : 0 ≤ a) (ha1 : a ≤ 1) (hp : 0 ≤ p) (hPO : P ≤ O) (hPp : P ≤ a * p)
    (hS : (S.card : ℝ) * abar ≤ a) (hT : (T.card : ℝ) * abar ≤ a)
    (hdata : FourPointGroupEnvelopes B ⟨j, hj⟩
      (restrictToVisible visible x00) (restrictToVisible visible x10)
      (restrictToVisible visible x01) (restrictToVisible visible x11)
      S T ρ P O Q Q' abar)
    (u t : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) 1) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    let K := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
    let jv : {k // k ∈ visible} := ⟨j, hj⟩
    let H := ‖maskedFourPointHessianIntegrand B V j visible hj x00 x10 x01 x11 u t‖
    (jv ∉ S ∪ T → H ≤ a ^ 2 * (K * (4 * p ^ 2 + 4 * p * O + O ^ 2 / 2))) ∧
    (jv ∈ S ∪ T → H ≤ a * (K * (9 / 2 * O * p + 4 * O ^ 2))) := by
  intro K jv H
  have hr := masked_raw B V j visible hj x00 x10 x01 x11 S T R β ρ P O Q Q' abar a
    hR hβ hρ hP hO hbar hV hB hdisj ha hPO hS hT hdata u t hu ht
  have hK : 0 ≤ K := by positivity [K]
  have hhalf : 0 ≤ K / 2 := by positivity
  obtain ⟨ho, hi⟩ := scale (D := P ^ 2 + 2 * a * O * P) (E := P + a * O)
    ha ha1 hP hp hO hPO hPp (by positivity) le_rfl le_rfl hK hK hhalf hhalf
  constructor
  · intro hn
    refine (hr.1 hn).trans (ho.trans ?_)
    unfold outside
    exact le_of_eq (by ring)
  · intro hy
    exact (hr.2 hy).trans (hi.trans (le_of_eq (by ring)))

theorem mixed_raw [Finite ι]
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (S T : Finset {k // k ∈ visible})
    (R β ρ P O Q Q' abar a : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hdisj : Disjoint S T)
    (ha : 0 ≤ a) (hPO : P ≤ O)
    (hS : (S.card : ℝ) * abar ≤ a) (hT : (T.card : ℝ) * abar ≤ a)
    (hdata : FourPointGroupEnvelopes B ⟨j, hj⟩
      (restrictToVisible visible x00) (restrictToVisible visible x10)
      (restrictToVisible visible x01) (restrictToVisible visible x11)
      S T ρ P O Q Q' abar) :
    let K := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
    let jv : {k // k ∈ visible} := ⟨j, hj⟩
    ‖FourPoint.mixedDiff (maskedHeadStateOutput_restricted visible B V j hj)
      x00 x10 x01 x11‖ ≤
      (2 * R * β * ρ ^ 2 * (if jv ∈ S ∪ T then Q' else Q) +
        R * (1 + 2 * β * ρ ^ 2) * (Q + ((S ∪ T).card : ℝ) * abar * Q')) +
      (if jv ∈ S ∪ T then inside K K (K / 2) (K / 2) P (P + a * O) (P ^ 2 + 2 * a * O * P) O
       else outside K K (K / 2) (K / 2) P (P + a * O) (P ^ 2 + 2 * a * O * P)) := by
  intro K jv
  let : Fintype ι := Fintype.ofFinite ι
  apply masked_head_state_output_restricted_fourPoint_norm_le
  · intro u hu
    exact maskedFourPointGradientIntegrand_group_bound B V j visible hj x00 x10 x01 x11
      S T R β ρ P O Q Q' abar hR hβ hρ hQ hbar hV hB hdata u hu
  · intro u hu t ht
    have h := masked_raw B V j visible hj x00 x10 x01 x11 S T R β ρ P O Q Q' abar a
      hR hβ hρ hP hO hbar hV hB hdisj ha hPO hS hT hdata u t hu ht
    split
    · exact h.2 ‹jv ∈ S ∪ T›
    · exact h.1 ‹jv ∉ S ∪ T›

/-- The linear transport term is unchanged. The two branches bound the integrated
Hessian contribution inside and outside the union of edited positions. -/
theorem mixed_bound [Finite ι]
    [CompleteSpace E] (B : BilinearLogit (E := E))
    (V : E →L[ℝ] E) (j : ι) (visible : Finset ι)
    (hj : j ∈ visible) [Nonempty {k // k ∈ visible}]
    (x00 x10 x01 x11 : ι → E) [DecidableEq {k // k ∈ visible}]
    (S T : Finset {k // k ∈ visible})
    (R β ρ P O Q Q' abar a p : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ)
    (hP : 0 ≤ P) (hO : 0 ≤ O) (hQ : 0 ≤ Q)
    (hbar : 0 ≤ abar) (hV : ‖V‖ ≤ R) (hB : ‖B‖ ≤ β)
    (hdisj : Disjoint S T)
    (ha : 0 ≤ a) (ha1 : a ≤ 1) (hp : 0 ≤ p) (hPO : P ≤ O) (hPp : P ≤ a * p)
    (hS : (S.card : ℝ) * abar ≤ a) (hT : (T.card : ℝ) * abar ≤ a)
    (hdata : FourPointGroupEnvelopes B ⟨j, hj⟩
      (restrictToVisible visible x00) (restrictToVisible visible x10)
      (restrictToVisible visible x01) (restrictToVisible visible x11)
      S T ρ P O Q Q' abar) :
    let K := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
    let jv : {k // k ∈ visible} := ⟨j, hj⟩
    ‖FourPoint.mixedDiff (maskedHeadStateOutput_restricted visible B V j hj)
      x00 x10 x01 x11‖ ≤
      (2 * R * β * ρ ^ 2 * (if jv ∈ S ∪ T then Q' else Q) +
        R * (1 + 2 * β * ρ ^ 2) * (Q + ((S ∪ T).card : ℝ) * abar * Q')) +
      (if jv ∈ S ∪ T then a * (K * (9 / 2 * O * p + 4 * O ^ 2))
       else a ^ 2 * (K * (4 * p ^ 2 + 4 * p * O + O ^ 2 / 2))) := by
  intro K jv
  let : Fintype ι := Fintype.ofFinite ι
  apply masked_head_state_output_restricted_fourPoint_norm_le
  · intro u hu
    exact maskedFourPointGradientIntegrand_group_bound B V j visible hj x00 x10 x01 x11
      S T R β ρ P O Q Q' abar hR hβ hρ hQ hbar hV hB hdata u hu
  · intro u hu t ht
    have h := masked_scaled B V j visible hj x00 x10 x01 x11 S T R β ρ P O Q Q' abar a p
      hR hβ hρ hP hO hbar hV hB hdisj ha ha1 hp hPO hPp hS hT hdata u t hu ht
    split
    · exact h.2 ‹jv ∈ S ∪ T›
    · exact h.1 ‹jv ∉ S ∪ T›

end AttentionHead.Regroup
