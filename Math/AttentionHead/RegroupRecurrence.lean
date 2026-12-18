module

import all Math.AttentionHead.RegroupScalar
import all Math.AttentionHead.MLPResidual
public import Math.AttentionHead.RegroupLayer
public import Math.AttentionHead.MLPResidual

/-! # Normalized regrouped recurrence for attention followed by a smooth MLP -/

public section
noncomputable section
namespace AttentionHead.Regroup

/-- K' is the paper coefficient, twice the half-coefficient of the raw recurrence.
The order of coordinates is p, p', θ. -/
@[expose] def step (H K K' O m c r : ℝ) (s : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  let (p, p', θ) := s
  let u := p + H * (K' * (p + O))
  let v := p' + H * (2 * K' * p' + K' * θ + K * (9 / 2 * O * p + 4 * O ^ 2))
  let w := θ + H * (K' * (θ + p') + K * (4 * p ^ 2 + 4 * p * O + O ^ 2 / 2))
  ((1 + m) * u, (1 + m) * v + 2 * c * r * u, (1 + m) * w + c * u ^ 2)

@[expose] def recurrence (H K K' O m c r : ℕ → ℝ) : ℕ → ℝ × ℝ × ℝ
  | 0 => (0, 0, 0)
  | n + 1 => step (H n) (K n) (K' n) (O n) (m n) (c n) (r n)
      (recurrence H K K' O m c r n)

/-- Induction invariant. Q is the outside mixed difference, Q' the inside one. -/
@[expose] def Covers (a : ℝ) (s : ℝ × ℝ × ℝ) (P Q Q' : ℝ) : Prop :=
  0 ≤ s.1 ∧ 0 ≤ s.2.1 ∧ 0 ≤ s.2.2 ∧
  P ≤ a * s.1 ∧ Q ≤ a ^ 2 * s.2.2 ∧ Q' ≤ a * s.2.1

theorem covers_zero (a : ℝ) : Covers a (0, 0, 0) 0 0 0 := by simp [Covers]

/-- Normalize actual envelopes before comparing with the next coefficients.
Only the actual P must be bounded by O. The majorant a*p can exceed O. -/
theorem advance {a H K K' O m c r P Q Q' X Y Z : ℝ} {s : ℝ × ℝ × ℝ}
    (ha : 0 ≤ a) (ha1 : a ≤ 1) (hH : 0 ≤ H) (hK : 0 ≤ K) (hL : 0 ≤ K')
    (hO : 0 ≤ O) (hm : 0 ≤ m) (hc : 0 ≤ c) (hr : 0 ≤ r)
    (hP : 0 ≤ P) (hPO : P ≤ O) (hs : Covers a s P Q Q')
    (hb :
      let M := P + a * O
      let D := P ^ 2 + 2 * a * O * P
      let A := P + H * (K' * M)
      X ≤ (1 + m) * A ∧
      Y ≤ (1 + m) * (Q + H * (K' * (Q + a * Q') +
        outside K K (K / 2) (K / 2) P M D)) + c * A ^ 2 ∧
      Z ≤ (1 + m) * (Q' + H * (2 * K' * Q' + K' * Q +
        inside K K (K / 2) (K / 2) P M D O)) + c * (2 * r) * A) :
    Covers a (step H K K' O m c r s) X Y Z := by
  obtain ⟨p, p', θ⟩ := s
  simp only [Covers, step] at hs ⊢
  obtain ⟨hp, hp', ht, h1, h2, h3⟩ := hs
  obtain ⟨hx, hy, hz⟩ := hb
  have hh : 0 ≤ K / 2 := by positivity
  obtain ⟨ho, hi⟩ := scale (D := P ^ 2 + 2 * a * O * P) (E := P + a * O)
    ha ha1 hP hp hO hPO h1 (by positivity) le_rfl le_rfl hK hK hh hh
  let u := p + H * (K' * (p + O))
  have hu : P + H * (K' * (P + a * O)) ≤ a * u := by
    calc
      _ ≤ a * p + H * (K' * (a * p + a * O)) := by gcongr
      _ = _ := by unfold u; ring
  have hθ : Q ≤ a * θ := h2.trans (by
    rw [sq, mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_of_le_one_left ht ha1) ha)
  refine ⟨by positivity, by positivity, by positivity, hx.trans ?_, hy.trans ?_, hz.trans ?_⟩
  · exact (mul_le_mul_of_nonneg_left hu (by positivity : 0 ≤ 1 + m)).trans (by
      unfold u; exact le_of_eq (by ring))
  · calc
      _ ≤ (1 + m) * (a ^ 2 * θ + H * (K' * (a ^ 2 * θ + a * (a * p')) +
          a ^ 2 * outside K K (K / 2) (K / 2) p (p + O) (p ^ 2 + 2 * O * p))) +
          c * (a * u) ^ 2 := by gcongr
      _ = _ := by unfold outside u; ring
  · calc
      _ ≤ (1 + m) * (a * p' + H * (2 * K' * (a * p') + K' * (a * θ) +
          a * (K * O * p + 2 * K * O * (p + O) + K / 2 * O * (p + 2 * O) +
            2 * (K / 2) * O * (p + O)))) + c * (2 * r) * (a * u) := by gcongr
      _ = _ := by unfold u; ring

/-- At the same nonnegative input, the normalized step preserves the first
coordinate and improves both mixed bounds (weakly, including zero budgets). -/
theorem step_compare (H K K' O m c r : ℕ → ℝ) (n : ℕ) (s : ℝ × ℝ × ℝ)
    (hH : 0 ≤ H n) (hK : 0 ≤ K n) (hO : 0 ≤ O n) (hm : 0 ≤ m n) (hp : 0 ≤ s.1) :
    let t := step (H n) (K n) (K' n) (O n) (m n) (c n) (r n) s
    let old := smoothMLPPaperStep H K K' O m c r n s
    t.1 = old.1 ∧ t.2.1 ≤ old.2.1 ∧ t.2.2 ≤ old.2.2 := by
  obtain ⟨ho, hi⟩ := compare hK hp hO
  unfold outside at ho
  have h := mul_nonneg (show 0 ≤ 1 + m n by positivity) hH
  obtain ⟨p, q, θ⟩ := s
  simp only [step, smoothMLPPaperStep] at *
  refine ⟨by ring, ?_, ?_⟩
  · apply sub_nonneg.mp
    convert mul_nonneg h (sub_nonneg.mpr hi) using 1
    ring
  · apply sub_nonneg.mp
    convert mul_nonneg h (sub_nonneg.mpr ho) using 1
    ring

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Every admissible attention-plus-MLP layer preserves the normalized invariant.
The network inputs are those of causalSmoothMLPLayer_fourPoint_envelope_step. -/
theorem normalized_layer
    [CompleteSpace E] {N : ℕ} (hN : 0 < N)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (L : CausalSmoothMLPLayer E N κ)
    (x00 x10 x01 x11 : Fin N → E) (S T : Finset (Fin N)) (μ : ℕ)
    (R β ρ abar : ℝ)
    (hR : 0 ≤ R) (hβ : 0 ≤ β) (hρ : 0 ≤ ρ) (hbar : 0 ≤ abar)
    (hsmall : (μ : ℝ) * abar ≤ 1)
    (hV : ∀ h ∈ L.attention.heads, ‖L.attention.values h‖ ≤ R)
    (hB : ∀ h ∈ L.attention.heads, ‖L.attention.logits h‖ ≤ β)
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
      (∀ k ≤ j, x11 k = x00 k))
    (hMLPradius : ρ + (L.attention.heads.card : ℝ) * (R * ρ) ≤
      L.mlp.radius) :
    let P := causalFourPointP S T x00 x10 x01 x11
    let Q := causalFourPointQ S T x00 x10 x01 x11
    let Q' := causalFourPointQ' S T x00 x10 x01 x11
    let O := 2 * ρ
    let a := (μ : ℝ) * abar
    let H := (L.attention.heads.card : ℝ)
    let K := 4 * R * β * ρ * (1 + 2 * β * ρ ^ 2)
    let K' := 2 * R * (1 + 2 * β * ρ ^ 2)
    let r := ρ + H * (R * ρ)
    ∀ s, Covers a s P Q Q' →
      Covers a (step H K K' O L.mlp.lipschitz L.mlp.curvature r s)
        (causalFourPointP S T (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
          (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11))
        (causalFourPointQ S T (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
          (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11))
        (causalFourPointQ' S T (causalSmoothMLPLayerMap L x00) (causalSmoothMLPLayerMap L x10)
          (causalSmoothMLPLayerMap L x01) (causalSmoothMLPLayerMap L x11)) := by
  intro P Q Q' O a H K K' r s hs
  have att := layer_step hN L.attention x00 x10 x01 x11 S T μ R β ρ abar
    hR hβ hρ hbar hsmall hV hB hAlpha hSsize hTsize hSlate hTlate hST
    hx00 hx10 hx01 hx11 hEarly
  have hr : 0 ≤ r := by positivity [r, H]
  have radius (x : Fin N → E) (hx : ∀ k, ‖x k‖ ≤ ρ) :
      ∀ j, ‖causalMaskedLayerMap L.attention x j‖ ≤ r :=
    causalMaskedLayerMap_norm_le L.attention x R ρ hR hρ hV hx
  have hP : 0 ≤ P := (causalFourPointScalars_nonneg S T x00 x10 x01 x11).1
  have hPO : P ≤ O := causalFourPointP_le_two_radius hN ρ S T x00 x10 x01 x11
    hx00 hx10 hx01 hx11
  refine advance (by positivity [a]) hsmall (by positivity [H]) (by positivity [K])
    (by positivity [K']) (by positivity [O]) L.mlp.lipschitz_nonneg
    L.mlp.curvature_nonneg hr hP hPO hs ?_
  exact causalSmoothMLPLayer_fourPoint_envelope_compose L x00 x10 x01 x11 S T hST
    _ _ _ r hr hMLPradius att.1 att.2.1 att.2.2
    (radius x00 hx00) (radius x10 hx10) (radius x01 hx01) (radius x11 hx11)

end AttentionHead.Regroup
