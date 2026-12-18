module

import all Math.AttentionHead.FiniteDepth
import all Math.AttentionHead.PointerChasing
import all Math.AttentionHead.MLPResidual
import all Math.AttentionHead.MLPFiniteDepth
public import Math.AttentionHead.RegroupMargin

/-! # Attention-only specialization of the regrouped finite decoder theorem -/
public section
noncomputable section
namespace AttentionHead.Regroup

open FiniteCausalDecoderData
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

def attentionRecurrence (H K K' O : ℕ → ℝ) :=
  recurrence H K K' O (fun _ => 0) (fun _ => 0) (fun _ => 0)

theorem attention_margin
    [CompleteSpace E]
    {n L : ℕ} (hn : 5 ≤ n) (hL : 0 < L)
    {κ : Type*} [Finite κ] [DecidableEq κ]
    (D : FiniteCausalDecoderData (E := E) (n + 1) L κ)
    (embed : PCToken n → E) (readout : Fin n → E →L[ℝ] ℝ)
    (gamma Delta : ℝ)
    (hLength : 4 * Real.exp Delta ≤ ((n + 1 : ℕ) : ℝ))
    (hDelta : ∀ i : Fin L,
      2 * D.beta i * (D.rho i.castSucc) ^ 2 ≤ Delta)
    (hEmbed : ∀ tok, ‖embed tok‖ ≤ 1) (hρ₀ : 1 ≤ D.rho ⟨0, by omega⟩)
    (hReadout : ∀ c, ‖readout c‖ ≤ 1)
    (hSolve : D.PCFiniteMarginCorrect embed readout gamma) :
    gamma ≤ 8 *
      (attentionRecurrence
        (fun ℓ => ((D.layersNat ℓ).heads.card : ℝ))
        (fun ℓ => 4 * D.RNat ℓ * D.betaNat ℓ * D.rhoNat ℓ *
          (1 + 2 * D.betaNat ℓ * D.rhoNat ℓ ^ 2))
        (fun ℓ => 2 * D.RNat ℓ *
          (1 + 2 * D.betaNat ℓ * D.rhoNat ℓ ^ 2))
        (fun ℓ => 2 * D.rhoNat ℓ) L).2.2 *
      Real.exp (2 * Delta) / (((n + 1 : ℕ) : ℝ) ^ 2) := by
  let layers : ℕ → CausalSmoothMLPLayer E (n + 1) κ := fun i =>
    ⟨D.layersNat i, emptySmoothResidualMLP (D.rhoNat (i + 1)) (D.rhoNat_nonneg _)⟩
  have heq (x : Fin (n + 1) → E) (i : ℕ) :
      causalSmoothMLPNetworkState layers x i = causalMaskedNetworkState D.layersNat x i := by
    induction i with
    | zero => simp
    | succ i ih =>
      rw [causalSmoothMLPNetworkState_succ, ih, causalMaskedNetworkState_succ]
      funext j
      change causalMaskedLayerMap (D.layersNat i) (causalMaskedNetworkState D.layersNat x i) j +
        0 = _
      exact add_zero _
  have hs : SmoothMLPPCMarginCorrect layers embed readout L gamma := by
    simpa only [SmoothMLPPCMarginCorrect, heq, PCFiniteMarginCorrect, PCMarginCorrect] using hSolve
  have hm := smooth_margin hn layers embed readout L gamma Delta D.RNat D.betaNat D.rhoNat
    hLength (D.deltaNat_bound hL Delta hDelta) D.RNat_nonneg D.betaNat_nonneg D.rhoNat_nonneg
    D.layersNat_value_bound D.layersNat_logit_bound
    (fun i => (D.rhoNat_step i).ge)
    (fun i => by simpa [layers, emptySmoothResidualMLP] using D.rhoNat_step i)
    hEmbed (by simpa [rhoNat, extendFiniteRadius] using hρ₀) hReadout hs
  have zeroR (H K K' O r : ℕ → ℝ) (i : ℕ) :
      recurrence H K K' O (fun _ => 0) (fun _ => 0) r i = attentionRecurrence H K K' O i := by
    unfold attentionRecurrence
    induction i with
    | zero => rfl
    | succ i ih => rw [recurrence, recurrence, ih]; simp [step]
  simpa only [layers, emptySmoothResidualMLP, zeroR] using hm

end AttentionHead.Regroup
