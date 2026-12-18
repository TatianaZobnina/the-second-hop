module

import all Math.AttentionHead.MLPResidual
import all Math.AttentionHead.MLPFiniteDepth
import all Math.AttentionHead.SwiGLU
public import Math.AttentionHead.RegroupDepth
public import Math.AttentionHead.SwiGLU
public import Math.AttentionHead.MLPFiniteDepth

/-! # Regrouped decoder margin bounds from the late four-input square -/

public section
noncomputable section
namespace AttentionHead.Regroup

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

set_option maxHeartbeats 1000000 in
-- Elaborating the four input states and their dependent layer bounds exceeds the default budget.
theorem smooth_margin
    [CompleteSpace E] {n : ℕ} (hn : 5 ≤ n)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (layers : ℕ → CausalSmoothMLPLayer E (n + 1) κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (hρ : ∀ ℓ, 0 ≤ ρ ℓ)
    (hV : ∀ ℓ h, h ∈ (layers ℓ).attention.heads →
      ‖(layers ℓ).attention.values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (layers ℓ).attention.heads →
      ‖(layers ℓ).attention.logits h‖ ≤ β ℓ)
    (hMLPradius : ∀ ℓ, ρ ℓ +
      ((layers ℓ).attention.heads.card : ℝ) * (R ℓ * ρ ℓ) ≤
        (layers ℓ).mlp.radius)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) =
      (1 + (layers ℓ).mlp.lipschitz) *
        (ρ ℓ + ((layers ℓ).attention.heads.card : ℝ) * (R ℓ * ρ ℓ)))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : SmoothMLPPCMarginCorrect layers embed readout L gamma) :
    gamma ≤ 8 *
      (recurrence
        (fun ℓ => ((layers ℓ).attention.heads.card : ℝ))
        (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
        (fun ℓ => 2 * ρ ℓ)
        (fun ℓ => (layers ℓ).mlp.lipschitz)
        (fun ℓ => (layers ℓ).mlp.curvature)
        (fun ℓ => ρ ℓ + ((layers ℓ).attention.heads.card : ℝ) * (R ℓ * ρ ℓ))
        L).2.2 * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) := by
  classical
  let abar : ℝ := 2 * Real.exp Delta / ((n + 1 : ℕ) : ℝ)
  rcases pcChooseLatePositions hn with
    ⟨s, t₁, t₂, hst₁, hst₂, ht₁t₂, hsLate, ht₁Late, ht₂Late⟩
  let π : Fin n → Fin n := fun j => j
  let x00 := pcInputState embed (pcBase π s t₁ t₂ t₁ t₂) s
  let x10 := pcInputState embed (pcSwitchS π s t₁ t₂ t₁ t₂) s
  let x01 := pcInputState embed (pcSwitchT π s t₁ t₂ t₁ t₂) s
  let x11 := pcInputState embed (pcSwitchST π s t₁ t₂ t₁ t₂) s
  let S := pcSGroup s
  let T := pcTGroup t₁ t₂
  let H : ℕ → ℝ := fun ℓ => ((layers ℓ).attention.heads.card : ℝ)
  let K : ℕ → ℝ := fun ℓ =>
    4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2)
  let Khalf : ℕ → ℝ := fun ℓ => R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2)
  let O : ℕ → ℝ := fun ℓ => 2 * ρ ℓ
  let m : ℕ → ℝ := fun ℓ => (layers ℓ).mlp.lipschitz
  let c : ℕ → ℝ := fun ℓ => (layers ℓ).mlp.curvature
  let Omlp : ℕ → ℝ := fun ℓ => ρ ℓ + H ℓ * (R ℓ * ρ ℓ)
  let theta : ℝ := (recurrence H K (fun ℓ => 2 * Khalf ℓ)
    O m c Omlp L).2.2
  have hN : 0 < n + 1 := by omega
  have hNpos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by exact_mod_cast hN
  have hsmall : (2 : ℝ) * abar ≤ 1 := by
    dsimp [abar]
    have h := twoHop_alpha_small_of_length hN Delta hLength
    nlinarith
  have hAlpha : ∀ ℓ, 2 * Real.exp (2 * β ℓ * ρ ℓ ^ 2) /
      ((n + 1 : ℕ) : ℝ) ≤ abar := by
    intro ℓ
    have hexp : Real.exp (2 * β ℓ * ρ ℓ ^ 2) ≤ Real.exp Delta :=
      Real.exp_le_exp.mpr (hDelta ℓ)
    dsimp [abar]
    exact div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left hexp (by norm_num)) hNpos.le
  have hLocal := pcInputSquare_full_locality embed π s t₁ t₂ t₁ t₂
  have hx00 : ∀ k, ‖x00 k‖ ≤ ρ 0 :=
    pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀
  have hx10 : ∀ k, ‖x10 k‖ ≤ ρ 0 :=
    pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀
  have hx01 : ∀ k, ‖x01 k‖ ≤ ρ 0 :=
    pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀
  have hx11 : ∀ k, ‖x11 k‖ ≤ ρ 0 :=
    pcInputState_radius_bound embed _ s (ρ 0) hEmbed hρ₀
  have hLate := pcGroups_late s t₁ t₂ hsLate ht₁Late ht₂Late
  have hQuery := pcQuery_notin_groups s t₁ t₂
  obtain ⟨w, hw, hw00, hw10, hw01, hw11⟩ :=
    pcSmoothMLP_fourCorner_margin_witness layers embed readout L gamma hReadout
      hSolve π s t₁ t₂ hst₁ hst₂ ht₁t₂
  have hMajor := network_majorized
    hN layers S T x00 x10 x01 x11 2 abar R β ρ
    (by dsimp [abar]; positivity) hsmall hR hβ hρ hV hB hAlpha hMLPradius
    hRadiusStep hx00 hx10 hx01 hx11
    (by simpa [x10, x00, S] using hLocal.1)
    (by simpa [x01, x00, T] using hLocal.2.1)
    (by simpa [x11, x01, S] using hLocal.2.2.1)
    (by simpa [x11, x10, T] using hLocal.2.2.2)
    (by simp [S])
    (by rw [pcTGroup_card t₁ t₂ ht₁t₂])
    (fun k hk => by simpa using hLate.1 k hk)
    (fun k hk => by simpa using hLate.2 k hk)
    (pcGroups_disjoint s t₁ t₂ hst₁ hst₂)
  have hQ : causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      (2 * abar) ^ 2 * theta := by
    have h := (hMajor L).2.1
    change causalSmoothMLPNetworkFourPointQ layers S T x00 x10 x01 x11 L ≤
      (2 * abar) ^ 2 *
        (recurrence H K (fun ℓ => 2 * Khalf ℓ)
          O m c Omlp L).2.2
    simpa only [Nat.cast_ofNat, H, K, Khalf, O, m, c, Omlp] using h
  have hThetaNonneg : 0 ≤ theta := by
    refine (recurrence_compare H K (fun ℓ => 2 * Khalf ℓ) O m c Omlp L ?_).2.2.1
    intro i _
    have hi := hR i
    have bi := hβ i
    have ri := hρ i
    refine ⟨?_, ?_, ?_, ?_, (layers i).mlp.lipschitz_nonneg,
      (layers i).mlp.curvature_nonneg, ?_⟩ <;>
      dsimp [H, K, Khalf, O, Omlp] <;> positivity
  have hMargin := causalSmoothMLPNetwork_margin_le_explicit_bound
    hN layers S T x00 x10 x01 x11 L (Fin.last n) abar Delta theta gamma
    (by simpa [S, T] using And.intro hQuery.1 hQuery.2)
    (by positivity) hThetaNonneg (by exact le_rfl) hQ w hw
    (by simpa [x00] using hw00)
    (by simpa [x10] using hw10)
    (by simpa [x01] using hw01)
    (by simpa [x11] using hw11)
  simpa [theta, H, K, Khalf, O, m, c, Omlp, mul_assoc, mul_left_comm,
    mul_comm] using hMargin

open FiniteCausalSmoothMLPData in
theorem smooth_margin_finite
    [CompleteSpace E] {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (D : FiniteCausalSmoothMLPData (E := E) (n + 1) L κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (gamma Delta : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1)
    (hρ₀ : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.SmoothMLPPCFiniteMarginCorrect embed readout gamma) :
    gamma ≤ 8 *
      (recurrence
        (fun ℓ => ((D.layersNat ℓ).attention.heads.card : ℝ))
        (fun ℓ => 4 * D.RNat ℓ * D.betaNat ℓ * D.rhoNat ℓ *
          (1 + 2 * D.betaNat ℓ * D.rhoNat ℓ ^ 2))
        (fun ℓ => 2 * D.RNat ℓ *
          (1 + 2 * D.betaNat ℓ * D.rhoNat ℓ ^ 2))
        (fun ℓ => 2 * D.rhoNat ℓ)
        (fun ℓ => (D.layersNat ℓ).mlp.lipschitz)
        (fun ℓ => (D.layersNat ℓ).mlp.curvature)
        (fun ℓ => D.rhoNat ℓ +
          ((D.layersNat ℓ).attention.heads.card : ℝ) *
            (D.RNat ℓ * D.rhoNat ℓ)) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  apply smooth_margin hn D.layersNat embed readout L gamma Delta
    D.RNat D.betaNat D.rhoNat hLength (D.deltaNat_bound hL Delta hDelta)
    D.RNat_nonneg D.betaNat_nonneg D.rhoNat_nonneg
  · exact D.layersNat_value_bound
  · exact D.layersNat_logit_bound
  · exact D.layersNat_mlp_radius
  · exact D.rhoNat_step
  · exact hEmbed
  · simpa [rhoNat, extendFiniteRadius] using hρ₀
  · exact hReadout
  · exact hSolve

/-- The regrouped coefficient with the same local SwiGLU derivative bounds. -/
@[expose] def theta {d m : ℕ}
    (H K Kpaper O Omlp : ℕ → ℝ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (ρ : ℕ → ℝ) (L : ℕ) : ℝ :=
  (recurrence H K Kpaper O
    (fun n => (21 : ℝ) / 10 * ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ * ρ n)
    (fun n => ‖W₁ n‖ * ‖W₂ n‖ * ‖W₃ n‖ *
      ((11 : ℝ) / 5 + (1 : ℝ) / 2 * ‖W₁ n‖ * ρ n)) Omlp L).2.2

theorem swiglu_margin
    {d m n : ℕ} (hn : 5 ≤ n) {κ : Type*} [Finite κ] [DecidableEq κ]
    (attention : ℕ → CausalMaskedLayerConfig (EuclideanSpace ℝ (Fin d)) (n + 1) κ)
    (W₁ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (W₂ : ℕ → EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin d))
    (W₃ : ℕ → EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin m))
    (embed : PCToken n → EuclideanSpace ℝ (Fin d))
    (readout : Fin n → EuclideanSpace ℝ (Fin d) →L[ℝ] ℝ)
    (L : ℕ) (gamma Delta : ℝ) (R β ρ r : ℕ → ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ ℓ, 2 * β ℓ * ρ ℓ ^ 2 ≤ Delta)
    (hR : ∀ ℓ, 0 ≤ R ℓ) (hβ : ∀ ℓ, 0 ≤ β ℓ)
    (hρ : ∀ ℓ, 0 ≤ ρ ℓ) (hr : ∀ ℓ, 0 ≤ r ℓ)
    (hV : ∀ ℓ h, h ∈ (attention ℓ).heads →
      ‖(attention ℓ).values h‖ ≤ R ℓ)
    (hB : ∀ ℓ h, h ∈ (attention ℓ).heads →
      ‖(attention ℓ).logits h‖ ≤ β ℓ)
    (hLocalRadius : ∀ ℓ, ρ ℓ +
      ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ) ≤ r ℓ)
    (hRadiusStep : ∀ ℓ, ρ (ℓ + 1) =
      (1 + (21 : ℝ) / 10 * ‖W₁ ℓ‖ * ‖W₂ ℓ‖ * ‖W₃ ℓ‖ * r ℓ) *
        (ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ)))
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ ρ 0)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : SmoothMLPPCMarginCorrect
      (causalSwiGLUNetworkLayers attention W₁ W₂ W₃ r hr)
      embed readout L gamma) :
    gamma ≤ 8 * theta
      (fun ℓ => ((attention ℓ).heads.card : ℝ))
      (fun ℓ => 4 * R ℓ * β ℓ * ρ ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * R ℓ * (1 + 2 * β ℓ * ρ ℓ ^ 2))
      (fun ℓ => 2 * ρ ℓ)
      (fun ℓ => ρ ℓ + ((attention ℓ).heads.card : ℝ) * (R ℓ * ρ ℓ))
      W₁ W₂ W₃ r L * Real.exp (2 * Delta) /
      (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let layers := causalSwiGLUNetworkLayers attention W₁ W₂ W₃ r hr
  have hBound := smooth_margin hn layers embed readout L gamma Delta
    R β ρ hLength hDelta hR hβ hρ hV hB hLocalRadius hRadiusStep hEmbed hρ₀
    hReadout hSolve
  simpa [layers, theta,
    causalSwiGLUNetworkLayers, swigluSmoothResidualMLP] using hBound

end AttentionHead.Regroup
